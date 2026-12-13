"""Independent, conservative and NON-AUTHORIZING final-target risk arithmetic.

This evaluates local supplied numeric inputs only. It neither trusts forecast
claims nor attests scenario/quote provenance, and can never approve an order.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Literal
from unicodedata import normalize

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from reflexive.research._clock_precision import require_microsecond_clock

# Resource admission bounds for the public synchronous risk API, NOT trading
# limits, empirical risk calibration, or a promise about Python memory usage.
_MAX_RISK_ASSETS = 256
_MAX_SCENARIO_CELLS = 1_000_000


class _RiskPanelCapacityExceeded(ValueError):
    """The declared input panel exceeds the independent compute budget."""


class FinalTargetRiskPolicy(BaseModel):
    """Hard bounds for a self-contained long-only portfolio risk screen."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )
    schema_version: Literal["rfa/final-target-risk/1"] = "rfa/final-target-risk/1"
    min_cash_weight: float = Field(ge=0.0, le=1.0)
    max_single_risky_weight: float = Field(gt=0.0, le=1.0)
    max_gross_leverage: float = Field(ge=1.0, le=2.0)
    max_scenario_cvar_loss: float = Field(ge=0.0, le=1.0)
    tail_confidence: float = Field(ge=0.80, le=0.999)
    max_quote_age_seconds: int = Field(ge=0, le=86400)
    min_scenarios: int = Field(ge=20, le=10000)

    @model_validator(mode="after")
    def constraints_feasible(self):
        if self.min_cash_weight >= 1.0:
            raise ValueError("cash-only policies do not screen new-risk portfolios")
        return self


def _time(value: str) -> datetime:
    # A str subclass can override methods and fabricate a different
    # decision/quote clock. Require the actual immutable builtin str.
    if type(value) is not str:
        raise TypeError("timestamp must be a string with UTC offset")
    require_microsecond_clock(value)
    if "Z" in value[:-1]:
        raise ValueError("invalid ISO timestamp: embedded Z")
    timestamp = datetime.fromisoformat(value)
    if timestamp.tzinfo is None:
        raise ValueError("timestamp must include a UTC offset")
    return timestamp.astimezone(UTC)


def _number(value: object) -> float:
    if type(value) not in (float, int):
        raise ValueError("numeric evidence must be strictly typed")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid numeric evidence") from exc
    if not math.isfinite(result):
        raise ValueError("numeric evidence must be finite")
    return result


def _tail_cvar(losses: list[float], confidence: float) -> float:
    """Equal-probability discrete CVaR with a fractional boundary scenario.

    Worst losses are descending, and the worst (1-confidence) probability
    mass receives an exact fractional share of the boundary observation.
    The risk metric is floored at zero: uniformly profitable scenarios are
    not treated as a negative budget that can offset other missing risks.
    """
    ordered = sorted(losses, reverse=True)
    mass = len(ordered) * (1.0 - confidence)
    whole = math.floor(mass)
    remaining = mass - whole
    # Scale by the largest absolute observed tail loss BEFORE dividing by
    # probability mass. Direct raw tail sums can overflow even when their
    # average is finite, while dividing tiny subnormal losses by mass first
    # can silently underflow a genuine nonzero risk to zero.
    boundary = ordered[:whole]
    if remaining:
        boundary = [*boundary, ordered[whole]]
    scale = max((abs(loss) for loss in boundary), default=0.0)
    if scale == 0.0:
        return 0.0
    contributions = [(loss / scale) / mass for loss in ordered[:whole]]
    if remaining:
        contributions.append((remaining / mass) * (ordered[whole] / scale))
    result = scale * math.fsum(contributions)
    if not math.isfinite(result):
        raise ValueError("unrepresentable discrete CVaR")
    return max(0.0, result)


def assess_final_target(
    *,
    assets: list[str],
    weights: list[float],
    scenarios: list[list[float]],
    quotes: dict[str, dict[str, object]],
    decision_asof: str,
    policy: FinalTargetRiskPolicy,
    reported_cvar_loss: float | None = None,
) -> dict:
    """Numeric screen for final target, never a permission or a source attestation.

    Asset returns are expressed as decimal price returns. CASH must be explicit,
    and its scenario returns must be zero; interest/income belongs in a vetted
    separately versioned scenario model, not an invented cash credit.
    """
    reasons: list[str] = []
    metrics: dict[str, float | int] = {}
    try:
        # Subclasses can override model_dump() and forge looser thresholds,
        # or throw an arbitrary exception before the independent risk gate.
        # Require the exact validated frozen policy type before revalidation.
        if type(policy) is not FinalTargetRiskPolicy:
            raise TypeError("validated versioned risk policy required")
        # Pydantic model_copy(update=...) skips validation: recheck at API edge.
        policy = FinalTargetRiskPolicy.model_validate(policy.model_dump())
    except (ValueError, ValidationError, TypeError):
        reasons.append("invalid_final_target_policy")

    try:
        # Even a genuine plain list is caller-owned and can change after
        # source admission. Pin one private ordered asset snapshot before
        # checking resource bounds, quote identities or CASH index. Strings
        # are exact builtins (prior source-type check), so a shallow copy is
        # sufficient against later ordinary caller list mutations.
        if type(assets) is list:
            assets = assets.copy()
        # Pin caller-owned weight order before time/quote or scenario work.
        # Exact list types eliminate forged iteration/length methods; cap
        # declared size before copying to avoid unbounded duplicate inputs.
        # Resource admission first: an oversized asset inventory reports the
        # stable capacity reason rather than a generic weight-shape error.
        if type(assets) is list and len(assets) > _MAX_RISK_ASSETS:
            raise _RiskPanelCapacityExceeded()
        if type(weights) is not list or len(weights) > _MAX_RISK_ASSETS:
            raise ValueError("invalid source weight inventory")
        weight_inputs = weights.copy()
        # Source scenarios are caller-owned nested lists. Require exact plain
        # list types before any overridable methods, then retain one private
        # outer identity snapshot before risk calculations begin. The nested
        # rows are also copied below, before weight/CVaR conversion.
        if type(scenarios) is not list:
            raise ValueError("invalid source scenario matrix")
        # Fail before any per-cell conversion or CVaR work: callers can
        # otherwise submit a formally valid 10,000-row, arbitrarily wide
        # scenario matrix. Keep both public limits constant and predictable.
        if type(assets) is list and len(assets) * len(scenarios) > _MAX_SCENARIO_CELLS:
            raise _RiskPanelCapacityExceeded()
        if not 20 <= len(scenarios) <= 10000:
            raise ValueError("invalid scenario sample count")
        # Only copy once resource admission has passed. Copying the outer
        # list first could allocate a second enormous panel before the cap.
        scenario_inputs = scenarios.copy()
        asof = _time(decision_asof)
        # Plain source asset identities only: custom list.count/index or
        # str.__eq__/hash/strip can fabricate a CASH bucket or evade the
        # canonical risk exposure map. Refuse subclasses before any methods.
        if (
            type(assets) is not list
            or not assets
            or any(type(x) is not str or len(x) > 128 or not x.strip() for x in assets)
            or len(set(assets)) != len(assets)
            # Case/spacing/NFKC aliases of the same source instrument
            # must not split exposure across different risk columns.
            # Reject ambiguity; do NOT silently merge or remap prices.
            or len({normalize("NFKC", a).strip().casefold() for a in assets})
            != len(assets)
            # CASH is the reserved base-currency ledger bucket, not an
            # orderable risky ticker with case/Unicode/space aliases.
            or any(
                a != "CASH" and normalize("NFKC", a).strip().casefold() == "cash"
                for a in assets
            )
            or assets.count("CASH") != 1
        ):
            raise ValueError("invalid asset identifiers or absent CASH")
        if type(quotes) is not dict:
            raise ValueError("missing or unexpected quotes")
        # Pin the outer symbol inventory before checking its admitted keys.
        # A caller rebind after validation must not change the visited rows.
        quote_inputs = quotes.copy()
        if set(quote_inputs) != (set(assets) - {"CASH"}):
            raise ValueError("missing or unexpected quotes")
        # The caller owns both this mapping and each nested quote record.
        # Copy exact ordinary dicts once BEFORE any CVaR work, then validate
        # only private captured quote records in the final source screen.
        # A malformed source record remains malformed even if a caller edits
        # it later. Reject non-dict records via the existing deterministic
        # invalid_or_missing_quote reason; no invented default quote values.
        quote_snapshot = {
            name: (quote.copy() if type(quote) is dict else None)
            for name, quote in quote_inputs.items()
        }
        # Validate and copy ordinary rows, preserving the exact source
        # observation order. Later mutations to the caller's source panel
        # cannot rewrite historical loss scenarios or the tail risk budget.
        if any(
            type(row) is not list or len(row) != len(assets) for row in scenario_inputs
        ):
            raise ValueError("scenario row shape mismatch")
        scenario_snapshot = [row.copy() for row in scenario_inputs]
        if len(weight_inputs) != len(assets):
            raise ValueError("weight vector length mismatch")
        ws = [_number(x) for x in weight_inputs]
        # Never let large but individually finite offsetting positions bypass
        # the fail-closed boundary when their absolute gross exposure overflows.
        gross = math.fsum(abs(x) for x in ws)
        if not math.isfinite(gross):
            raise ValueError("unrepresentable gross leverage")
        cash_idx = assets.index("CASH")
        losses: list[float] = []
        for row in scenario_snapshot:
            if not isinstance(row, list) or len(row) != len(assets):
                raise ValueError("scenario row shape mismatch")
            returns = [_number(x) for x in row]
            if any(x < -1.0 for x in returns) or returns[cash_idx] != 0.0:
                raise ValueError("unbounded return or fabricated cash return")
            weighted = [w * r for w, r in zip(ws, returns)]
            if any(not math.isfinite(value) for value in weighted):
                raise ValueError("unrepresentable weighted scenario return")
            loss = -math.fsum(weighted)
            if not math.isfinite(loss):
                raise ValueError("unrepresentable scenario loss")
            losses.append(loss)
        if not math.isfinite(math.fsum(ws)):
            raise ValueError("nonfinite weight sum")
    except _RiskPanelCapacityExceeded:
        reasons.append("risk_panel_capacity_exceeded")
    except (ValueError, TypeError, OverflowError, IndexError):
        reasons.append("invalid_final_target_inputs")

    if not reasons:
        # Recomputed values are independent of optimizer/research doc claims.
        # Gross was checked for overflow in the same guarded preflight as
        # scenario inputs; no extra unhandled fsum is permitted here.
        total = math.fsum(ws)
        cash = ws[cash_idx]
        metrics.update(
            gross_leverage=gross,
            cash_weight=cash,
            max_risky_weight=max(abs(w) for i, w in enumerate(ws) if i != cash_idx)
            if len(ws) > 1
            else 0.0,
            n_scenarios=len(losses),
        )
        # The machine target must conserve its declared weight budget.
        # There is no undocumented 1e-9 pool of unallocated capital.
        if total != 1.0:
            reasons.append("weights_not_fully_funded")
        if any(x < 0.0 for x in ws):
            reasons.append("short_positions_not_supported")
        if cash < policy.min_cash_weight or cash < 0:
            reasons.append("cash_floor_breached")
        # Literal hard policy ceilings have no implicit absolute allowance.
        if gross > policy.max_gross_leverage:
            reasons.append("gross_leverage_limit_breached")
        if metrics["max_risky_weight"] > policy.max_single_risky_weight:
            reasons.append("concentration_limit_breached")
        if len(losses) < policy.min_scenarios:
            reasons.append("too_few_scenarios")
        try:
            cvar = _tail_cvar(losses, policy.tail_confidence)
            if not math.isfinite(cvar):
                raise ValueError("nonfinite empirical tail loss")
        except (ValueError, OverflowError, ZeroDivisionError):
            # Invalid derived risk can only block the target, not raise out of
            # the public risk gate or be interpreted as a successful screen.
            cvar = None
            reasons.append("invalid_derived_cvar")
        if cvar is not None:
            metrics["empirical_cvar_loss"] = cvar
            # Never mint an absolute epsilon of risk budget: even a
            # measured subnormal loss must breach an explicit zero ceiling.
            if cvar > policy.max_scenario_cvar_loss:
                reasons.append("empirical_cvar_budget_breached")
        if reported_cvar_loss is not None:
            try:
                claimed = _number(reported_cvar_loss)
                # Machine-audit CVaR claims must match the independently
                # recomputed binary64 value. Display rounding is not a
                # substitute for a versioned evidence precision contract.
                if cvar is None or claimed < 0 or claimed != cvar:
                    reasons.append("reported_cvar_mismatch")
            except ValueError:
                reasons.append("reported_cvar_mismatch")
        for quote in quote_snapshot.values():
            try:
                if type(quote) is not dict or set(quote) != {"price", "observed_at"}:
                    raise ValueError("invalid quote")
                px = _number(quote["price"])
                quoted = _time(quote["observed_at"])
                if px <= 0:
                    raise ValueError("non-positive quote")
                age = (asof - quoted).total_seconds()
                if age < 0 or age > policy.max_quote_age_seconds:
                    reasons.append("stale_or_future_quote")
            except (ValueError, TypeError, KeyError, OverflowError):
                reasons.append("invalid_or_missing_quote")
    return {
        "schema": "rfa/final-target-risk-screen/1",
        "numeric_screen_passed": not reasons,
        "new_risk_authorized": False,
        "broker_execution_allowed": False,
        "reason_codes": sorted(set(reasons))
        or ["numeric_screen_only_independent_approval_required"],
        "metrics": metrics,
        "scenario_source_truth_attested": False,
        "quote_source_truth_attested": False,
    }
