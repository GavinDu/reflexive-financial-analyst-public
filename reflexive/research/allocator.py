"""Reallocation engine (research): CVaR-budgeted weight proposals.

Reference implementation from the 2026-10-23 quant-lead review. Maximizes
net expected return subject to a scenario-CVaR budget, using the
Rockafellar-Uryasev LP formulation:

  variables x = [w (N), t (N), zeta, u (S)]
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
                  turnover_cap=None, cost_sell=None):
    """Solve the CVaR-budgeted allocation LP. Returns a dict with the
    proposed weights, turnover, realized CVaR and net expected return,
    or None if the LP is infeasible/fails.

    ``cost`` is the per-unit cost of trading in either direction (it is the
    buy cost). ``cost_sell``, when given, is the all-in cost of SELLING a unit
    (transaction cost plus the tax a sale triggers) and must be >= ``cost``
    elementwise; the difference is charged only on the sold amount through N
    extra variables s_i >= w_prev_i - w_i. Omitting it reproduces the original
    symmetric model exactly."""
    S, N = R.shape
    asym = cost_sell is not None
    if asym:
        extra = np.asarray(cost_sell, dtype=float) - np.asarray(cost, dtype=float)
        if (extra < -1e-12).any():
            raise ValueError("cost_sell must be >= cost for every asset")
        extra = np.maximum(extra, 0.0)
    nv = 2 * N + 1 + S + (N if asym else 0)
    c = np.concatenate([-np.asarray(mu), np.asarray(cost), [0.0],
                        np.zeros(S)] + ([extra] if asym else []))
    A, b = [], []
    # u_s + R_s.w + zeta >= 0
    A.append(np.hstack([-R, np.zeros((S, N)), -np.ones((S, 1)),
                        -np.eye(S), np.zeros((S, nv - (2 * N + 1 + S)))]))
    b.append(np.zeros(S))
    # CVaR budget
    row = np.zeros(nv)
    row[2 * N] = 1.0
    row[2 * N + 1:] = 1.0 / ((1 - alpha) * S)
    A.append(row[None, :])
    b.append([es_budget])
    # |w - w_prev| <= t
    I = np.eye(N)
    Z = np.zeros((N, nv - 2 * N))
    A.append(np.hstack([I, -I, Z]))
    b.append(np.asarray(w_prev))
    A.append(np.hstack([-I, -I, Z]))
    b.append(-np.asarray(w_prev))
    if asym:
        # s_i >= w_prev_i - w_i   ->   -w_i - s_i <= -w_prev_i
        sell = np.zeros((N, nv))
        sell[:, :N] = -np.eye(N)
        sell[:, 2 * N + 1 + S:] = -np.eye(N)
        A.append(sell)
        b.append(-np.asarray(w_prev))
    if turnover_cap is not None:
        row = np.zeros(nv)
        row[N:2 * N] = 1.0
        A.append(row[None, :])
        b.append([turnover_cap])
    Aeq = np.zeros((1, nv))
    Aeq[0, :N] = 1.0
    bounds = ([(0, m) for m in w_max] + [(0, None)] * N + [(None, None)]
              + [(0, None)] * S + ([(0, None)] * N if asym else []))
    r = linprog(c, A_ub=np.vstack(A),
                b_ub=np.concatenate([np.atleast_1d(x) for x in b]),
                A_eq=Aeq, b_eq=[1.0], bounds=bounds, method="highs")
    if not r.success:
        return None
    w = r.x[:N]
    sold = np.maximum(np.asarray(w_prev) - w, 0.0)
    trade_cost = float(np.asarray(cost) @ np.abs(w - w_prev)
                       + (extra @ sold if asym else 0.0))
    return {"w": w,
            "turnover": float(np.abs(w - w_prev).sum()),
            "cvar": float(r.x[2 * N]
                          + r.x[2 * N + 1:].sum() / ((1 - alpha) * S)),
            "net_exp_ret": float(mu @ w - trade_cost),
            "trade_cost": trade_cost}
