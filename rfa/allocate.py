"""Document adapter for the existing research CVaR allocator."""

from __future__ import annotations

import math

import numpy as np
from pydantic import ValidationError

from data_loader.providers.schema import Eligibility, InstrumentProfile
from reflexive.research.allocator import cvar_allocate
from reflexive.research.target_mix import target_bounds
from rfa.trade_case import tail_loss
from rfa_core import native as _native

# The final risk check has no tolerance, and the solver works to about 1e-7. Asking it for
# this little less keeps a plan that sits on a limit from landing a hair over it.
_SOLVER_MARGIN = 1e-7


def _typed_number(
    value: object, *, minimum: float | None = None, maximum: float | None = None
) -> float | None:
    """Interpret only finite JSON numbers, never text, bool or huge ints."""
    if type(value) not in (int, float):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError, TypeError):
        return None
    if (
        not math.isfinite(number)
        or (minimum is not None and number < minimum)
        or (maximum is not None and number > maximum)
    ):
        return None
    return number


def _typed_vector(
    value: object, n: int, *, minimum: float | None = None, maximum: float | None = None
) -> np.ndarray | None:
    if type(value) is not list or len(value) != n:
        return None
    parsed = [_typed_number(v, minimum=minimum, maximum=maximum) for v in value]
    if any(v is None for v in parsed):
        return None
    return np.asarray(parsed, dtype=float)


def _hard_bounds(
    policy: dict, assets: list, w_prev: np.ndarray, w_max: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | str:
    """Turn policy hard limits into LP bounds, or return a reason code.

    The optimizer must see every hard limit. Changing weights after the LP
    has solved would leave the stored CVaR, costs and turnover describing a
    different portfolio, so rfa-constrain only verifies these limits.
    """
    if math.fsum(w_max) < 1.0 - 1e-8:
        # Unfunded allocator caps alone are the LP core's own input error.
        return np.zeros(len(assets), dtype=float), w_max
    limits = policy.get("constraints", {})
    if limits is None:
        limits = {}
    if type(limits) is not dict:
        return "invalid_hard_weight_policy"
    floors = limits.get("min_weights") or {}
    caps = limits.get("max_weights") or {}
    fixed = limits.get("unsellable_tickers") or []
    raw_cash_floor = limits.get("cash_floor", 0.0)
    cash_floor = 0.0 if raw_cash_floor is None else _typed_number(
        raw_cash_floor, minimum=0.0, maximum=1.0
    )
    if (
        type(floors) is not dict
        or type(caps) is not dict
        or type(fixed) is not list
        or cash_floor is None
        or any(type(a) is not str for a in [*floors, *caps, *fixed])
        or any(
            _typed_number(v, minimum=0.0, maximum=1.0) is None
            for v in [*floors.values(), *caps.values()]
        )
    ):
        return "invalid_hard_weight_policy"
    # A positive floor on an asset outside the universe, or a cash floor with
    # no CASH sleeve, cannot vanish by omission.
    if any(floors[a] > 0 for a in floors if a not in assets) or (
        cash_floor > 0 and "CASH" not in assets
    ):
        return "required_asset_missing_from_universe"
    if any(a not in assets for a in caps) or any(a not in assets for a in fixed):
        return "hard_weight_asset_outside_universe"
    w_min = np.asarray(
        [
            max(float(floors.get(a, 0.0)), cash_floor if a == "CASH" else 0.0)
            for a in assets
        ],
        dtype=float,
    )
    upper = np.minimum(w_max, [float(caps.get(a, 1.0)) for a in assets])
    for i, asset in enumerate(assets):
        if asset in fixed:
            w_min[i] = max(w_min[i], w_prev[i])
            upper[i] = min(upper[i], w_prev[i])
    if (
        (w_min > upper + 1e-10).any()
        or math.fsum(w_min) > 1.0 + 1e-10
        or math.fsum(upper) < 1.0 - 1e-10
    ):
        return "hard_weight_bounds_infeasible"
    return w_min, upper


def _research_only(instruments: object, assets: list) -> list[int] | str:
    """Positions of the assets that are research-only, or a reason code.

    Without profiles nothing changes. With them, every asset but CASH needs a valid profile
    for itself; a missing or malformed one stops the proposal instead of being guessed.
    """
    if instruments is None:
        return []
    if type(instruments) is not dict:
        return "invalid_instrument_profiles"
    frozen = []
    for i, asset in enumerate(assets):
        if asset == "CASH":
            continue
        raw = instruments.get(asset)
        if raw is None:
            return "missing_instrument_profile"
        try:
            profile = InstrumentProfile.model_validate(raw)
        except ValidationError:
            return "invalid_instrument_profiles"
        if profile.instrument_id != asset:
            return "invalid_instrument_profiles"
        if profile.eligibility is Eligibility.RESEARCH:
            frozen.append(i)
    return frozen


def apply(doc: dict) -> dict:
    out = dict(doc)
    book = doc.get("book") or {}
    policy = doc.get("policy") or {}
    strategic = doc.get("strategic") or {}
    if type(strategic) is not dict:
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "invalid_asset_inventory",
        }
        return out
    scenarios = doc.get("scenarios")
    if scenarios is None:
        out["proposal"] = {"status": "not_ready", "reason_code": "missing_scenarios"}
        return out
    if type(scenarios) is not dict:
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "invalid_scenario_returns",
        }
        return out
    selected = strategic.get("assets")
    assets = (
        scenarios.get("assets")
        if selected is None or (type(selected) is list and not selected)
        else selected
    )
    returns = scenarios.get("returns")
    if assets is None or (type(assets) is list and not assets) or returns is None:
        out["proposal"] = {"status": "not_ready", "reason_code": "missing_scenarios"}
        return out
    if (
        type(assets) is not list
        or not 1 <= len(assets) <= 1000
        or any(type(a) is not str or not a or a != a.strip() for a in assets)
        or len(set(assets)) != len(assets)
    ):
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "invalid_asset_inventory",
        }
        return out
    # An LP scenario matrix without exact column identities may silently
    # attribute one instrument's loss to another. Never infer column order.
    panel_assets = scenarios.get("assets")
    if (
        type(panel_assets) is not list
        or any(type(a) is not str for a in panel_assets)
        or panel_assets != assets
    ):
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "scenario_asset_mismatch",
        }
        return out
    # Reject coercive JSON numbers, ragged panels and unbounded histories
    # before allocating a NumPy array or invoking the HiGHS solver.
    if (
        type(returns) is not list
        or not 1 <= len(returns) <= 10000
        or len(returns) * len(assets) > 250000
    ):
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "invalid_scenario_returns",
        }
        return out
    scenario_rows = []
    cash_idx = assets.index("CASH") if "CASH" in assets else None
    try:
        for row in returns:
            if type(row) is not list or len(row) != len(assets):
                raise ValueError("ragged scenario observation")
            if any(type(value) not in (int, float) for value in row):
                raise ValueError("coercive scenario observation")
            values = [float(value) for value in row]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("nonfinite scenario observation")
            # These are long-only ASSET PRICE returns: an instrument's
            # unlevered price cannot fall below zero, and the model's USD
            # funding bucket CASH cannot earn fictitious price appreciation.
            if any(value < -1.0 for value in values):
                raise ValueError("scenario price return below minus 100 percent")
            if cash_idx is not None and abs(values[cash_idx]) > 1e-14:
                raise ValueError("fabricated base currency CASH price return")
            if cash_idx is not None:
                values[cash_idx] = 0.0  # drops rounding noise, which the check above allows
            scenario_rows.append(values)
    except (ValueError, OverflowError, TypeError):
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "invalid_scenario_returns",
        }
        return out
    scenario_matrix = np.asarray(scenario_rows, dtype=float)
    # Never infer 100% of the LAST asset when the source book is missing.
    # This could silently invent ownership of a risky security instead of
    # the expected base CASH balance and contaminate the CVaR LP.
    if not isinstance(book, dict) or not isinstance(book.get("positions"), list):
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "missing_or_invalid_book",
        }
        return out
    rows = book["positions"]
    if len(rows) != len(assets) or any(
        not isinstance(row, dict) or type(row.get("ticker")) is not str for row in rows
    ):
        out["proposal"] = {"status": "not_ready", "reason_code": "book_asset_mismatch"}
        return out
    positions = {row["ticker"]: row for row in rows}
    if len(positions) != len(rows) or set(positions) != set(assets):
        out["proposal"] = {"status": "not_ready", "reason_code": "book_asset_mismatch"}
        return out
    raw_weights = [positions[a].get("weight") for a in assets]
    if any(type(w) not in (int, float) for w in raw_weights):
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "unfunded_or_coerced_book",
        }
        return out
    try:
        weights = [float(w) for w in raw_weights]
    except (OverflowError, TypeError, ValueError):
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "unfunded_or_coerced_book",
        }
        return out
    if (
        any(not math.isfinite(w) or not 0 <= w <= 1 for w in weights)
        or abs(math.fsum(weights) - 1.0) > 1e-8
    ):
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "unfunded_or_coerced_book",
        }
        return out
    w_prev = np.asarray(weights, dtype=float)
    # Policy, fees and expected returns have DIFFERENT units. They must not
    # be truthiness-coerced into zero costs or mis-scaled LP constraints.
    if type(policy) is not dict:
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "invalid_allocation_policy",
        }
        return out
    p = policy.get("allocation", policy)
    if type(p) is not dict:
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "invalid_allocation_policy",
        }
        return out
    n = len(assets)
    # An absent signal may explicitly mean a no-alpha baseline. An explicit
    # invalid signal is NOT allowed to fall back silently to that baseline.
    raw_mu = (
        strategic["mu"] if "mu" in strategic else p["mu"] if "mu" in p else [0.0] * n
    )
    mu = _typed_vector(raw_mu, n)
    # Absent trading costs are unknown, NOT estimated zero-fee trades.
    cost = _typed_vector(p.get("cost"), n, minimum=0.0, maximum=1.0)
    w_max = _typed_vector(
        p["w_max"] if "w_max" in p else [1.0] * n, n, minimum=0.0, maximum=1.0
    )
    if mu is None or cost is None or w_max is None:
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "invalid_allocation_policy",
        }
        return out
    bounds = _hard_bounds(policy, list(assets), w_prev, w_max)
    if isinstance(bounds, str):
        out["proposal"] = {
            "status": "not_ready"
            if bounds == "invalid_hard_weight_policy"
            else "infeasible",
            "reason_code": bounds,
        }
        return out
    w_min, w_max = bounds
    # A long-term target mix is a pair of bounds for each asset. Inside its band nothing has
    # to trade; outside it the solver takes the cheapest trade back to the edge.
    if p.get("target_weights") is not None:
        try:
            low, high = target_bounds(assets, p["target_weights"], p.get("target_band"))
        except ValueError:
            out["proposal"] = {
                "status": "not_ready",
                "reason_code": "invalid_target_mix",
            }
            return out
        narrowed = _native.narrow_bounds(w_min.tolist(), w_max.tolist(), low, high)
        if narrowed is None:
            out["proposal"] = {
                "status": "infeasible",
                "reason_code": "target_mix_breaks_hard_limits",
            }
            return out
        w_min, w_max = (np.asarray(x, dtype=float) for x in narrowed)
    # Optional: charge distance from the target, so a view moves a weight in proportion
    # to its size and no view leaves the mix near the target (docs/TAX_AND_COSTS.md).
    pull = None
    if "target_pull" in p and p["target_pull"] is not None:
        pull_rate = _typed_number(p["target_pull"], minimum=0.0, maximum=1.0)
        if p.get("target_weights") is None or pull_rate is None or pull_rate <= 0.0:
            out["proposal"] = {
                "status": "not_ready",
                "reason_code": "invalid_allocation_policy",
            }
            return out
        mix = {k.strip().upper(): float(v) for k, v in p["target_weights"].items()}
        pull = {
            "target": [mix[a] for a in assets],
            "target_band": float(p["target_band"]),
            "target_pull": pull_rate,
        }
    # Instrument profiles, when given, say how far each asset may go. A research-only asset
    # cannot be sized from its data, so it stays at today's weight: it is neither bought
    # nor sold here (docs/MULTI_HORIZON_ARCHITECTURE_REVIEW.md, ARC-04).
    frozen = _research_only(doc.get("instruments"), list(assets))
    if isinstance(frozen, str):
        out["proposal"] = {"status": "not_ready", "reason_code": frozen}
        return out
    for i in frozen:
        if not w_min[i] - 1e-12 <= w_prev[i] <= w_max[i] + 1e-12:
            out["proposal"] = {
                "status": "infeasible",
                "reason_code": "limits_need_a_research_only_asset_to_move",
            }
            return out
        w_min[i] = w_max[i] = w_prev[i]
    # Expected returns are measured over the interest that cash earns, so CASH is zero by
    # definition and an asset's mu is what it adds over cash. Interest is not dropped: it is
    # the zero line. A nonzero CASH entry would count it twice.
    if cash_idx is not None and abs(float(mu[cash_idx])) > 1e-14:
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "invalid_cash_expected_return",
        }
        return out
    es_budget = p.get("es_budget")
    if es_budget is None:
        out["proposal"] = {"status": "not_ready", "reason_code": "missing_es_budget"}
        return out
    es = _typed_number(es_budget, minimum=0.0, maximum=1.0)
    alpha = _typed_number(p.get("alpha", 0.95))
    turnover_cap = p.get("turnover_cap")
    if turnover_cap is not None:
        turnover_cap = _typed_number(turnover_cap, minimum=0.0, maximum=2.0)
    if (
        es is None
        or alpha is None
        or not 0.0 < alpha < 1.0
        or (
            "turnover_cap" in p
            and p["turnover_cap"] is not None
            and turnover_cap is None
        )
    ):
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "invalid_allocation_policy",
        }
        return out
    tax = doc.get("tax_costs")
    if tax is None:
        # No tax/cost section: keep main's no-modeled-tax behaviour (zero
        # sell tax, nothing blocked). A section that is present is validated
        # strictly below and never coerced.
        tax = {"asset_rates": {"default": 0.0}, "sell_blocked_tickers": []}
    if type(tax) is not dict or type(tax.get("asset_rates")) is not dict:
        out["proposal"] = {"status": "not_ready", "reason_code": "invalid_tax_rates"}
        return out
    rates = tax["asset_rates"]
    # Preserve the dedicated fail-closed CASH diagnostic from #229 before
    # validating the rest of the research tax-rate map.
    if (
        "CASH" in rates
        and _typed_number(rates["CASH"], minimum=0.0, maximum=0.0) is None
    ):
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "invalid_cash_tax_rate",
        }
        return out
    # Validate the entire declared rate map, including defaults and currently
    # unused assets. Malformed fields must never hide behind a winning symbol.
    if len(rates) > 1000 or any(
        type(symbol) is not str
        or not symbol
        or symbol != symbol.strip()
        or (symbol != "default" and symbol != symbol.upper())
        or _typed_number(rate, minimum=0.0, maximum=1.0) is None
        for symbol, rate in rates.items()
    ):
        out["proposal"] = {"status": "not_ready", "reason_code": "invalid_tax_rates"}
        return out
    raw_blocked = tax.get("sell_blocked_tickers", [])
    if (
        type(raw_blocked) is not list
        or len(raw_blocked) > 1000
        or any(
            type(a) is not str or not a or a != a.strip() or a not in assets
            for a in raw_blocked
        )
        or len(set(raw_blocked)) != len(raw_blocked)
    ):
        out["proposal"] = {"status": "not_ready", "reason_code": "invalid_tax_rates"}
        return out
    sell_blocked = set(raw_blocked)
    if "CASH" in sell_blocked:
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "invalid_cash_lot_block",
        }
        return out
    sell_rates = []
    for asset in assets:
        if asset == "CASH":
            sell_rates.append(0.0)
            continue
        if asset not in rates and "default" not in rates:
            out["proposal"] = {
                "status": "not_ready",
                "reason_code": "invalid_tax_rates",
            }
            return out
        tax_rate = _typed_number(
            rates.get(asset, rates.get("default")), minimum=0.0, maximum=1.0
        )
        if tax_rate is None:
            out["proposal"] = {
                "status": "not_ready",
                "reason_code": "invalid_tax_rates",
            }
            return out
        sell_rates.append(tax_rate)
    sell_cost = np.asarray(sell_rates, dtype=float)
    sell_allowed = np.asarray([a not in sell_blocked for a in assets], dtype=bool)
    if p.get("target_weights") is not None:
        # Say which limit stands in the way, instead of an unexplained solver failure.
        reason = _native.target_obstacle(
            w_prev.tolist(), w_min.tolist(), w_max.tolist(), sell_allowed.tolist(), turnover_cap
        )
        if reason is not None:
            out["proposal"] = {"status": "infeasible", "reason_code": reason}
            return out
    # The lower-level research LP has its own stricter finite/geometry
    # invariant. Direct-call rejection is not an optimizer infeasibility and
    # must not escape the public document adapter as a server exception.
    try:
        result = cvar_allocate(
            scenario_matrix,
            mu,
            w_prev,
            cost,
            max(es - _SOLVER_MARGIN, 0.0),
            w_max,
            alpha=alpha,
            turnover_cap=(
                None if turnover_cap is None else max(turnover_cap - _SOLVER_MARGIN, 0.0)
            ),
            sell_cost=sell_cost,
            sell_allowed=sell_allowed,
            w_min=w_min,
            **(pull or {}),
        )
    except ValueError:
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "invalid_allocator_core_inputs",
        }
        return out
    if result is None:
        proposal = {"status": "infeasible", "reason_code": "allocation_lp_failed"}
    else:
        # Every figure is worked out from the final weights, so none describes another plan.
        weights = _native.exact_weights(
            result["w"].tolist(), w_min.tolist(), w_max.tolist()
        )
        w = np.asarray(weights, dtype=float)
        cvar = result["cvar"]
        if cash_idx is not None:
            try:
                cvar = tail_loss(list(assets), weights, scenario_rows, alpha)
            except ValueError:
                out["proposal"] = {
                    "status": "not_ready",
                    "reason_code": "invalid_scenario_returns",
                }
                return out
        expected = float(mu @ w)
        trading = float(cost @ np.abs(w - w_prev))
        taxes = float(sell_cost @ np.maximum(w_prev - w, 0.0))
        proposal = {
            "status": "candidate",
            "assets": list(assets),
            "weights": weights,
            "turnover": math.fsum(abs(x) for x in w - w_prev),
            "cvar": cvar,
            "expected_return": expected,
            "trading_cost": trading,
            "tax_cost": taxes,
            "net_expected_return": expected - trading - taxes,
            # What the trade adds over today's holdings, before its costs. The gate
            # compares this with the costs, not the level of return above.
            "expected_benefit": float(mu @ (w - w_prev)),
            "research_only_held": [assets[i] for i in frozen],
        }
    out["proposal"] = proposal
    return out
