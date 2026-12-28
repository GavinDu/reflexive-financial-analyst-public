"""Reallocation engine (research): CVaR-budgeted weight proposals.

Reference implementation from the 2026-10-23 quant-lead review. Maximizes
net expected return subject to a scenario-CVaR budget, using the
Rockafellar-Uryasev LP formulation:

  variables x = [w (N), t (N), zeta, u (S), sell (N)]
  max   mu.w - cost.t
  s.t.  CVaR_alpha(-R w) <= es_budget     (zeta + sum(u)/((1-alpha)S))
        u_s >= -R_s.w - zeta, u >= 0
        t_i >= |w_i - w_prev_i|           (turnover; cost.t is trading cost)
        sum(w) = 1, 0 <= w_i <= w_max_i

R: (S, N) joint scenario returns over the horizon (e.g. vol-scaled
historical simulation + stress overlay). mu: (N,) SHRUNK expected returns
over the horizon — the default tilt over cash should be ~0 unless a signal
has passed the promotion gate. Optimizers amplify estimation error, so mu
must be shrunk, capped, and ideally resampled before any weight is
proposed.

This module only PROPOSES. It does not trade, and it is not wired into the
daily loop: a proposal section there is gated work (counterfactual table,
human APPROVE via the registry, ledger records forecast + weights).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def _strict_number(value: object, name: str) -> float:
    """Require a genuinely numeric, finite scalar; never bool/text coercion."""
    if type(value) not in (int, float) and not (
        isinstance(value, (np.integer, np.floating)) and not isinstance(value, np.bool_)
    ):
        raise ValueError(f"{name} must be a real number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} overflows a finite real") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _strict_numeric_array(source: object, rank: int, name: str) -> np.ndarray:
    """Convert typed numeric input only, rejecting bool/text/object arrays."""
    if isinstance(source, np.ndarray):
        if (rank == 1 and source.size > 1000) or (
            rank == 2
            and (
                source.ndim != 2
                or source.shape[0] > 10000
                or source.shape[1] > 1000
                or source.size > 250000
            )
        ):
            raise ValueError(f"{name} exceeds dense LP input limits")
        raw = source
    elif type(source) in (list, tuple):
        if rank == 1 and len(source) > 1000:
            raise ValueError(f"{name} vector too large")
        if rank == 2 and (
            not source
            or len(source) > 10000
            or type(source[0]) not in (list, tuple)
            or len(source[0]) > 1000
            or len(source) * len(source[0]) > 250000
        ):
            raise ValueError(f"{name} exceeds dense LP input limits")
        if rank == 1:
            if any(
                type(item) not in (int, float)
                and not isinstance(item, (np.integer, np.floating))
                for item in source
            ):
                raise ValueError(f"{name} contains non-numeric entries")
        else:
            if any(type(row) not in (list, tuple) for row in source):
                raise ValueError(f"{name} must be 2D numeric rows")
            for row in source:
                if any(
                    type(item) not in (int, float)
                    and not isinstance(item, (np.integer, np.floating))
                    for item in row
                ):
                    raise ValueError(f"{name} contains non-numeric entries")
        try:
            raw = np.asarray(source)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"{name} is ragged or nonnumeric") from exc
    else:
        raise ValueError(f"{name} must be a numeric array")
    if raw.ndim != rank or raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must have typed numeric rank {rank}")
    try:
        values = raw.astype(float, copy=True)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} cannot be represented as finite numbers") from exc
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains nonfinite values")
    return values


def _strict_bool_mask(source: object, n: int) -> np.ndarray:
    if isinstance(source, np.ndarray):
        if source.ndim != 1 or source.dtype.kind != "b":
            raise ValueError("sell_allowed must be an actual boolean vector")
        result = source.astype(bool, copy=True)
    elif type(source) in (list, tuple) and all(
        type(value) is bool or isinstance(value, np.bool_) for value in source
    ):
        result = np.asarray(source, dtype=bool)
    else:
        raise ValueError("sell_allowed must be an actual boolean vector")
    if len(result) != n:
        raise ValueError("sell_allowed length mismatch")
    return result


# Steps of the distance-from-target charge, and the near-zero charge of the first step.
_PULL_STEPS = 5
_PULL_TIE = 1e-6


def _cvar_inputs(
    R,
    mu,
    w_prev,
    cost,
    es_budget,
    w_max,
    alpha=0.95,
    turnover_cap=None,
    sell_cost=None,
    sell_allowed=None,
    w_min=None,
    target=None,
    target_band=None,
    target_pull=None,
) -> dict:
    # Sparse CVaR scenario blocks avoid allocating a dense S x S identity.
    # Bound actual source cells and session count before constructing LP rows.
    if type(R) in (list, tuple) and len(R) > 10000:
        raise ValueError("bounded CVaR scenario budget exceeded")
    if isinstance(R, np.ndarray) and (
        R.ndim != 2 or R.shape[0] > 10000 or R.size > 250000
    ):
        raise ValueError("bounded CVaR scenario budget exceeded")
    R = _strict_numeric_array(R, 2, "scenario_returns")
    S, N = R.shape
    if not (1 <= S <= 10000 and 1 <= N <= 1000 and S * N <= 250000):
        raise ValueError("invalid bounded CVaR scenario geometry")
    if np.any(R < -1.0):
        raise ValueError("impossible long-only asset price returns")
    mu = _strict_numeric_array(mu, 1, "mu")
    w_prev = _strict_numeric_array(w_prev, 1, "w_prev")
    cost = _strict_numeric_array(cost, 1, "cost")
    w_max = _strict_numeric_array(w_max, 1, "w_max")
    if any(vec.size != N for vec in (mu, w_prev, cost, w_max)):
        raise ValueError("CVaR vector length mismatch")
    if np.any(w_prev < 0) or np.any(w_prev > 1) or abs(math.fsum(w_prev) - 1.0) > 1e-8:
        raise ValueError("prior book must be funded long-only weights")
    if np.any(cost < 0) or np.any(cost > 1) or np.any(w_max < 0) or np.any(w_max > 1):
        raise ValueError("CVaR cost or position bounds out of range")
    if math.fsum(w_max) < 1.0 - 1e-8:
        raise ValueError("CVaR maximum weights cannot fund a portfolio")
    # Hard policy floors are LP bounds. Changing weights after the solve would
    # leave the stored CVaR, costs and turnover describing another portfolio.
    w_min = (
        np.zeros(N, dtype=float)
        if w_min is None
        else _strict_numeric_array(w_min, 1, "w_min")
    )
    if (
        w_min.size != N
        or np.any(w_min < 0)
        or np.any(w_min > w_max + 1e-12)
        or math.fsum(w_min) > 1.0 + 1e-8
    ):
        raise ValueError("CVaR minimum weights are out of range")
    es_budget = _strict_number(es_budget, "es_budget")
    alpha = _strict_number(alpha, "alpha")
    if not 0 <= es_budget <= 1 or not 0 < alpha < 1:
        raise ValueError("CVaR budget/confidence must be admissible")
    if turnover_cap is not None:
        turnover_cap = _strict_number(turnover_cap, "turnover_cap")
        if not 0 <= turnover_cap <= 2:
            raise ValueError("CVaR turnover cap is out of range")
    sell_cost = (
        np.zeros(N, dtype=float)
        if sell_cost is None
        else _strict_numeric_array(sell_cost, 1, "sell_cost")
    )
    if len(sell_cost) != N or np.any(sell_cost < 0) or np.any(sell_cost > 1):
        raise ValueError("sell_cost must be a bounded finite fraction vector")
    sell_allowed = (
        np.ones(N, dtype=bool)
        if sell_allowed is None
        else _strict_bool_mask(sell_allowed, N)
    )
    pull = None
    if target_pull is not None:
        target_pull = _strict_number(target_pull, "target_pull")
        target_band = _strict_number(target_band, "target_band")
        target = _strict_numeric_array(target, 1, "target")
        if (
            not 0 < target_pull <= 1
            or not 0 < target_band <= 1
            or target.size != N
            or np.any(target < 0)
            or np.any(target > 1)
            or abs(math.fsum(target) - 1.0) > 1e-8
        ):
            raise ValueError("target pull, band or mix is out of range")
        pull = {"target": target, "band": target_band, "pull": target_pull}
    elif target is not None or target_band is not None:
        raise ValueError("a target mix for the allocator needs target_pull")
    return {
        "pull": pull,
        "R": R,
        "mu": mu,
        "w_prev": w_prev,
        "cost": cost,
        "es_budget": es_budget,
        "w_max": w_max,
        "w_min": w_min,
        "alpha": alpha,
        "turnover_cap": turnover_cap,
        "sell_cost": sell_cost,
        "sell_allowed": sell_allowed,
        "S": S,
        "N": N,
    }


def _solve_cvar_lp_scipy(inp: dict):
    R = inp["R"]
    mu = inp["mu"]
    w_prev = inp["w_prev"]
    cost = inp["cost"]
    es_budget = inp["es_budget"]
    w_max = inp["w_max"]
    w_min = inp["w_min"]
    alpha = inp["alpha"]
    turnover_cap = inp["turnover_cap"]
    sell_cost = inp["sell_cost"]
    sell_allowed = inp["sell_allowed"]
    S = inp["S"]
    N = inp["N"]
    # Sell variables make tax/cost charges conditional on reductions in weight.
    # Every pre-existing constraint row is explicitly zero-padded for them.
    nv = 3 * N + 1 + S
    c = np.concatenate([-mu, cost, [0.0], np.zeros(S), sell_cost])
    A, b = [], []
    # Variables x=[w(N), t(N), zeta, u(S), sell(N)].
    # Use CSR for the SxS slack identity: dense np.eye(S) would consume
    # O(S^2) bytes and make long, point-in-time replay impractical.
    I = sparse.eye(N, format="csr")
    blank = sparse.csr_matrix((S, N))
    A.append(
        sparse.hstack(
            [
                -sparse.csr_matrix(R),
                blank,
                -sparse.csr_matrix(np.ones((S, 1))),
                -sparse.eye(S, format="csr"),
                blank,
            ],
            format="csr",
        )
    )
    b.append(np.zeros(S))
    # CVaR budget zeta + sum(u_s)/((1-alpha)*S) <= es_budget.
    tail_columns = np.arange(2 * N + 1, 2 * N + 1 + S)
    budget_cols = np.concatenate(([2 * N], tail_columns))
    budget_data = np.concatenate(([1.0], np.full(S, 1.0 / ((1 - alpha) * S))))
    A.append(
        sparse.csr_matrix(
            (budget_data, (np.zeros(S + 1, dtype=int), budget_cols)), shape=(1, nv)
        )
    )
    b.append([es_budget])
    # Absolute turnover |w-w_prev| <= t.
    Z = sparse.csr_matrix((N, 1 + S + N))
    A.append(sparse.hstack([I, -I, Z], format="csr"))
    b.append(w_prev)
    A.append(sparse.hstack([-I, -I, Z], format="csr"))
    b.append(-w_prev)
    if turnover_cap is not None:
        A.append(
            sparse.csr_matrix(
                (np.ones(N), (np.zeros(N, dtype=int), np.arange(N, 2 * N))),
                shape=(1, nv),
            )
        )
        b.append([turnover_cap])
    # True sell-only tax: -w_i-sell_i <= -w_prev_i.
    A.append(
        sparse.hstack(
            [
                -I,
                sparse.csr_matrix((N, N + 1 + S)),
                -I,
            ],
            format="csr",
        )
    )
    b.append(-w_prev)
    Aeq = sparse.hstack(
        [
            sparse.csr_matrix(np.ones((1, N))),
            sparse.csr_matrix((1, nv - N)),
        ],
        format="csr",
    )
    sell_bounds = [(0, None) if allowed else (0, 0) for allowed in sell_allowed]
    bounds = (
        [(float(lo), float(hi)) for lo, hi in zip(w_min, w_max)]
        + [(0, None)] * N
        + [(None, None)]
        + [(0, None)] * S
        + sell_bounds
    )
    A_ub = sparse.vstack(A, format="csr")
    b_eq = [1.0]
    pull = inp.get("pull")
    if pull is not None:
        # Distance from the target in K steps of band/K each side, the last one open. The
        # first step costs almost nothing (it only breaks ties) so drift inside it never
        # pays for a trade; later steps cost more and more, up to the pull at the band edge.
        K = _PULL_STEPS
        slopes = np.array([_PULL_TIE] + [pull["pull"] * k / (K - 1) for k in range(1, K)])
        width = pull["band"] / K
        steps = 2 * N * K  # x += [up(N*K), down(N*K)], asset-major
        c = np.concatenate([c, np.tile(slopes, N), np.tile(slopes, N)])
        A_ub = sparse.hstack([A_ub, sparse.csr_matrix((A_ub.shape[0], steps))], format="csr")
        # w_i - sum_k up_ik + sum_k down_ik = target_i
        spread = sparse.kron(sparse.eye(N), np.ones((1, K)), format="csr")
        Aeq = sparse.vstack(
            [
                sparse.hstack([Aeq, sparse.csr_matrix((1, steps))], format="csr"),
                sparse.hstack(
                    [sparse.eye(N), sparse.csr_matrix((N, nv - N)), -spread, spread],
                    format="csr",
                ),
            ],
            format="csr",
        )
        b_eq = [1.0, *pull["target"].tolist()]
        step_bounds = [(0, width)] * (K - 1) + [(0, None)]
        bounds = bounds + step_bounds * N + step_bounds * N
    r = linprog(
        c,
        A_ub=A_ub,
        b_ub=np.concatenate([np.atleast_1d(x) for x in b]),
        A_eq=Aeq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )
    # The reader below knows only the original variables.
    return r.x[:nv] if r.success else None


def _cvar_result(x, inp: dict) -> dict | None:
    N = inp["N"]
    S = inp["S"]
    alpha = inp["alpha"]
    w_prev = inp["w_prev"]
    cost = inp["cost"]
    sell_cost = inp["sell_cost"]
    w_min = inp["w_min"]
    w_max = inp["w_max"]
    es_budget = inp["es_budget"]
    turnover_cap = inp["turnover_cap"]
    mu = inp["mu"]
    nv = 3 * N + 1 + S
    if x is None or x.shape != (nv,) or not np.isfinite(x).all():
        return None
    w = x[:N]
    if (
        abs(math.fsum(w) - 1.0) > 1e-6
        or np.any(w < w_min - 1e-7)
        or np.any(w > w_max + 1e-7)
    ):
        return None
    turnover = float(np.abs(w - w_prev).sum())
    risk = float(x[2 * N] + x[2 * N + 1 : 2 * N + 1 + S].sum() / ((1 - alpha) * S))
    expected = float(mu @ w)
    trading = float(cost @ np.abs(w - w_prev))
    tax = float(sell_cost @ x[2 * N + 1 + S :])
    net = float(expected - trading - tax)
    if not all(math.isfinite(v) for v in (turnover, risk, expected, trading, tax, net)):
        return None
    if (
        risk > es_budget + 1e-6
        or trading < -1e-7
        or tax < -1e-7
        or (turnover_cap is not None and turnover > turnover_cap + 1e-6)
    ):
        return None
    return {
        "w": w,
        "turnover": turnover,
        "cvar": risk,
        "expected_return": expected,
        "trading_cost": trading,
        "tax_cost": tax,
        "net_exp_ret": net,
    }


def cvar_allocate(
    R,
    mu,
    w_prev,
    cost,
    es_budget,
    w_max,
    alpha=0.95,
    turnover_cap=None,
    sell_cost=None,
    sell_allowed=None,
    w_min=None,
    target=None,
    target_band=None,
    target_pull=None,
):
    """Solve the CVaR-budgeted allocation LP. Returns a dict with the
    proposed weights, turnover, realized CVaR and net expected return,
    or None if the LP is infeasible/fails.

    ``target_pull`` (with ``target`` and ``target_band``) charges each weight for its
    distance from the target mix: nothing within the inner fifth of the band, then rising
    in even steps to ``target_pull`` a year at the band edge. A view moves a weight out in
    proportion to its size, and with no view the weights settle near the target instead
    of at an arbitrary corner of the band."""
    inp = _cvar_inputs(
        R,
        mu,
        w_prev,
        cost,
        es_budget,
        w_max,
        alpha=alpha,
        turnover_cap=turnover_cap,
        sell_cost=sell_cost,
        sell_allowed=sell_allowed,
        w_min=w_min,
        target=target,
        target_band=target_band,
        target_pull=target_pull,
    )
    return _cvar_result(_solve_cvar_lp_scipy(inp), inp)
