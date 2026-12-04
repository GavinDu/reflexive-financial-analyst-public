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

import numpy as np
from scipy.optimize import linprog


def cvar_allocate(R, mu, w_prev, cost, es_budget, w_max, alpha=0.95,
                  turnover_cap=None, sell_cost=None, sell_allowed=None):
    """Solve the CVaR-budgeted allocation LP. Returns a dict with the
    proposed weights, turnover, realized CVaR and net expected return,
    or None if the LP is infeasible/fails."""
    R = np.asarray(R)
    if (R.ndim != 2 or not all(R.shape) or R.dtype.kind not in "iuf"
            or not np.isfinite(R).all()):
        raise ValueError("allocation requires a finite nonempty scenario matrix")
    S, N = R.shape
    vectors = {}
    for name, value in (("mu", mu), ("w_prev", w_prev), ("cost", cost),
                        ("w_max", w_max), ("sell_cost", np.zeros(N) if sell_cost is None
                                             else sell_cost)):
        vector = np.asarray(value)
        if (vector.shape != (N,) or vector.dtype.kind not in "iuf"
                or not np.isfinite(vector).all()):
            raise ValueError(f"allocation {name} requires finite asset-aligned numbers")
        vectors[name] = vector.astype(float)
    mu, w_prev, cost, w_max, sell_cost = (
        vectors[name] for name in ("mu", "w_prev", "cost", "w_max", "sell_cost"))
    if (any((v < 0).any() for v in (w_prev, cost, w_max, sell_cost))
            or (w_max > 1).any() or not np.isclose(w_prev.sum(), 1.0, rtol=0, atol=1e-8)):
        raise ValueError("allocation requires long-only weights and nonnegative costs")
    for name, value in (("alpha", alpha), ("es_budget", es_budget),
                        ("turnover_cap", turnover_cap)):
        if value is None and name == "turnover_cap":
            continue
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)):
            raise ValueError(f"allocation {name} must be finite")
    if not 0 < alpha < 1 or es_budget < 0 or (
            turnover_cap is not None and turnover_cap < 0):
        raise ValueError("allocation risk and turnover limits are invalid")
    sell_allowed = np.ones(N, dtype=bool) if sell_allowed is None else np.asarray(sell_allowed)
    if sell_allowed.shape != (N,) or sell_allowed.dtype.kind != "b":
        raise ValueError("allocation sell_allowed requires asset-aligned booleans")
    # Sell variables make tax/cost charges conditional on reductions in weight.
    # Every pre-existing constraint row is explicitly zero-padded for them.
    nv = 3 * N + 1 + S
    c = np.concatenate([-np.asarray(mu), np.asarray(cost), [0.0],
                        np.zeros(S), sell_cost])
    A, b = [], []
    # u_s + R_s.w + zeta >= 0
    A.append(np.hstack([-R, np.zeros((S, N)), -np.ones((S, 1)),
                        -np.eye(S), np.zeros((S, N))]))
    b.append(np.zeros(S))
    # CVaR budget
    row = np.zeros(nv)
    row[2 * N] = 1.0
    row[2 * N + 1:2 * N + 1 + S] = 1.0 / ((1 - alpha) * S)
    A.append(row[None, :])
    b.append([es_budget])
    # |w - w_prev| <= t
    I, Z = np.eye(N), np.zeros((N, 1 + S + N))
    A.append(np.hstack([I, -I, Z]))
    b.append(np.asarray(w_prev))
    A.append(np.hstack([-I, -I, Z]))
    b.append(-np.asarray(w_prev))
    if turnover_cap is not None:
        row = np.zeros(nv)
        row[N:2 * N] = 1.0
        A.append(row[None, :])
        b.append([turnover_cap])
    # sell_i >= w_prev_i - w_i, or -w_i - sell_i <= -w_prev_i.
    # The old positive weight coefficient charged purchases, not sales.
    sell_rows = np.zeros((N, nv))
    sell_rows[:, :N] = -I
    sell_rows[:, 2 * N + 1 + S:] = -I
    A.append(sell_rows)
    b.append(-w_prev)
    Aeq = np.zeros((1, nv))
    Aeq[0, :N] = 1.0
    sell_bounds = [(0, None) if allowed else (0, 0) for allowed in sell_allowed]
    bounds = ([(0, m) for m in w_max] + [(0, None)] * N + [(None, None)]
              + [(0, None)] * S + sell_bounds)
    r = linprog(c, A_ub=np.vstack(A),
                b_ub=np.concatenate([np.atleast_1d(x) for x in b]),
                A_eq=Aeq, b_eq=[1.0], bounds=bounds, method="highs")
    if not r.success:
        return None
    if r.x.shape != (nv,) or not np.isfinite(r.x).all():
        return None
    w = r.x[:N]
    # Reconcile actual economic reductions, not arbitrary LP slack (a
    # zero-cost sell variable need not be minimized by the solver).
    reductions = np.maximum(w_prev - w, 0.0)
    turnover = float(np.abs(w - w_prev).sum())
    cvar = float(r.x[2 * N]
                 + r.x[2 * N + 1:2 * N + 1 + S].sum() / ((1 - alpha) * S))
    tolerance = 1e-7
    if (abs(w.sum() - 1.0) > tolerance or (w < -tolerance).any()
            or (w > w_max + tolerance).any()
            or (reductions[~sell_allowed] > tolerance).any()
            or cvar > es_budget + tolerance
            or (turnover_cap is not None and turnover > turnover_cap + tolerance)):
        return None
    return {"w": w,
            "turnover": turnover,
            "cvar": cvar,
            "expected_return": float(mu @ w),
            "trading_cost": float(cost @ np.abs(w - w_prev)),
            "tax_cost": float(sell_cost @ reductions),
            "net_exp_ret": float(mu @ w - cost @ np.abs(w - w_prev)
                                  - sell_cost @ reductions)}
