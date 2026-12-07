"""Manual holdings file -> portfolio snapshot.

The user keeps a CSV (default ``portfolio/holdings.csv``)::

    ticker,quantity,cost_basis,account,notes
    SPY,100,580.12,taxable,core equity
    TLT,50,92.40,ira,duration hedge
    CASH,25000,1.0,taxable,settlement cash (price fixed at 1.0)

``snapshot()`` prices it with the latest closes and returns positions plus
portfolio-level stats. Missing prices are reported, never treated as zero.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REQUIRED_COLS = ["ticker"]
OPTIONAL_COLS = ["quantity", "cost_basis", "market_value", "account", "notes"]

DEFAULT_PATH = Path("portfolio/holdings.csv")
DEFAULT_PORTFOLIO_YAML = Path("portfolio/portfolio.yaml")


def load_holdings(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    """Read and validate the manual holdings file.

    Each row needs either (quantity + cost_basis) or market_value (quantity
    is then derived as market_value / last price at snapshot time, and
    unrealized P&L shows as n/a until a cost basis is provided).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"holdings file not found: {p}. Create it with columns "
            f"{REQUIRED_COLS + OPTIONAL_COLS}"
        )
    h = pd.read_csv(p)
    missing = [c for c in REQUIRED_COLS if c not in h.columns]
    if missing:
        raise ValueError(f"holdings file missing columns: {missing}")
    for c in OPTIONAL_COLS:
        if c not in h.columns:
            h[c] = ""
    h = h[h["ticker"].notna() & (h["ticker"].astype(str).str.strip() != "")]
    h["ticker"] = h["ticker"].astype(str).str.strip().str.upper()
    for c in ("quantity", "cost_basis", "market_value"):
        h[c] = pd.to_numeric(h[c], errors="coerce")
    ok = (h["quantity"].notna() & h["cost_basis"].notna()) | h["market_value"].notna()
    bad = h[~ok]
    if len(bad):
        raise ValueError(
            f"rows need (quantity + cost_basis) or market_value: "
            f"{bad['ticker'].tolist()}"
        )
    h = h[h["quantity"].notna() & (h["quantity"] != 0) | h["market_value"].notna()]
    return h.reset_index(drop=True)


def snapshot(holdings: pd.DataFrame, close: pd.DataFrame) -> dict:
    """Price holdings at the latest close. Returns positions + summary.

    Uses each ticker's last non-null price, not the frame's last row: on
    weekends/holidays 24/5 instruments (e.g. Brent futures) print while
    exchange-traded tickers are NaN, and the old close.iloc[-1] logic
    silently dropped every exchange-traded holding.
    """
    asof = close.index[-1]
    rows, missing = [], []
    for _, r in holdings.iterrows():
        t = r["ticker"]
        price_asof = None
        if t == "CASH":
            px = 1.0
        elif t in close.columns:
            s = close[t].dropna()
            if len(s) == 0:
                missing.append(t)
                continue
            px = float(s.iloc[-1])
            price_asof = s.index[-1]
        else:
            missing.append(t)
            continue
        qty = r.get("quantity")
        cb = r.get("cost_basis")
        mv = r.get("market_value")
        if pd.isna(qty) and pd.notna(mv):
            # market-value row: derive share count at current price
            qty = float(mv) / px if px else float("nan")
        if pd.isna(qty):
            missing.append(t)
            continue
        qty = float(qty)
        cb = float(cb) if pd.notna(cb) else float("nan")
        mv_now = qty * px
        cost = qty * cb if pd.notna(cb) else float("nan")
        rows.append(
            {
                "ticker": t,
                "quantity": qty,
                "cost_basis": cb,
                "last_price": px,
                "market_value": mv_now,
                "cost": cost,
                "price_asof": (
                    str(price_asof.date())
                    if price_asof is not None and hasattr(price_asof, "date")
                    else None
                ),
                "unrealized": (mv_now - cost) if pd.notna(cost) else float("nan"),
                "unrealized_pct": (
                    (mv_now / cost - 1) if pd.notna(cost) and cost else float("nan")
                ),
                "account": r.get("account", ""),
                "notes": r.get("notes", ""),
            }
        )
    pos = pd.DataFrame(rows)
    if len(pos):
        total_mv = pos["market_value"].sum()
        pos["weight"] = pos["market_value"] / total_mv if total_mv else 0.0
        pos = pos.sort_values("weight", ascending=False).reset_index(drop=True)
    summary = {
        "asof": str(asof.date()) if hasattr(asof, "date") else str(asof),
        "n_positions": len(pos),
        "total_market_value": float(np.nansum(pos["market_value"]))
        if len(pos)
        else 0.0,
        "total_cost": float(np.nansum(pos["cost"])) if len(pos) else 0.0,
        "total_unrealized": float(np.nansum(pos["unrealized"])) if len(pos) else 0.0,
        "largest_weight": (float(pos["weight"].max()) if len(pos) else 0.0),
        "largest_position": (pos.iloc[0]["ticker"] if len(pos) else None),
        "missing_prices": missing,
    }
    summary["total_unrealized_pct"] = (
        summary["total_unrealized"] / summary["total_cost"]
        if summary["total_cost"]
        else float("nan")
    )
    return {"positions": pos, "summary": summary}


def portfolio_returns(close: pd.DataFrame, holdings: pd.DataFrame) -> pd.Series:
    """Buy-and-hold proxy returns of the current holdings mix.

    Used for the daily risk read (VaR, drawdown) on the actual book.
    Rebalanced to current weights at each point -- a holdings-based proxy,
    not a traded history.
    """
    tickers = [t for t in holdings["ticker"].unique() if t != "CASH"]
    px = close[[t for t in tickers if t in close.columns]].dropna()
    rets = px.pct_change().fillna(0)
    snap = snapshot(holdings, px)
    w = snap["positions"].set_index("ticker")["weight"]
    w = w.reindex(rets.columns).fillna(0)
    cash_w = 1.0 - w.sum()
    return (rets * w).sum(axis=1)  # cash earns 0 in the proxy


# ---------------------------------------------------------------------------
# Full-portfolio file (portfolio.yaml): home, mortgage, securities, cash.


def load_portfolio_yaml(path: str | Path = DEFAULT_PORTFOLIO_YAML) -> dict:
    """Read the formalized full-portfolio file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"portfolio file not found: {p}")
    return yaml.safe_load(p.read_text())


def _num(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else None  # Reject NaN and infinity
    except (TypeError, ValueError):
        return None


def net_worth_summary(pf: dict, liquid_market_value: float | None = None) -> dict:
    """Balance-sheet summary from the portfolio file.

    liquid_market_value: optionally override the securities+cash total with
    the live-priced snapshot (more current than the file's stated values).
    """
    home = (pf.get("real_estate") or [{}])[0]
    mort = (pf.get("liabilities") or [{}])[0]
    home_value = _num(home.get("market_value"))
    mort_bal = _num(mort.get("balance"))
    secs = [_num(s.get("market_value")) or 0 for s in pf.get("securities", [])]
    cash = [_num(c.get("balance")) or 0 for c in pf.get("cash", [])]
    liquid = (
        liquid_market_value
        if liquid_market_value is not None
        else sum(secs) + sum(cash)
    )

    out = {
        "home_value": home_value,
        "mortgage_balance": mort_bal,
        "mortgage_type": mort.get("type"),
        "mortgage_rate_pct": _num(mort.get("rate_pct")),
        "mortgage_fixed_until": mort.get("fixed_until"),
        "home_equity": (
            home_value - mort_bal
            if home_value is not None and mort_bal is not None
            else None
        ),
        "ltv": (mort_bal / home_value if home_value and mort_bal else None),
        "liquid_assets": liquid,
        "securities_stated": sum(secs),
        "cash_stated": sum(cash),
        "total_assets": ((home_value or 0) + liquid),
        "net_worth": ((home_value or 0) + liquid - (mort_bal or 0)),
    }
    return out


def render_net_worth(nw: dict) -> list[str]:
    """Briefing-ready lines for the balance sheet."""
    L = ["## Net worth"]
    if nw["home_value"] is not None:
        L.append(f"Home: ${nw['home_value']:,.0f}")
    if nw["mortgage_balance"] is not None:
        rate = (
            f" at {nw['mortgage_rate_pct']:.2f}%"
            if nw["mortgage_rate_pct"]
            else " (rate TBD)"
        )
        reset = (
            f", resets {nw['mortgage_fixed_until']}"
            if nw["mortgage_fixed_until"] not in (None, "TBD")
            else ""
        )
        L.append(
            f"Mortgage ({nw['mortgage_type'] or 'n/a'}{rate}{reset}): "
            f"**-${nw['mortgage_balance']:,.0f}**"
        )
    if nw["home_equity"] is not None:
        ltv = f", LTV {nw['ltv']:.1%}" if nw["ltv"] else ""
        L.append(f"Home equity: **${nw['home_equity']:,.0f}**{ltv}")
    L.append(f"Liquid (securities + cash): **${nw['liquid_assets']:,.0f}**")
    L.append(f"Net worth: **${nw['net_worth']:,.0f}**")
    if nw["mortgage_rate_pct"] is None:
        L.append(
            "_Rate sensitivity unknown until the mortgage rate and reset "
            "date are filled in — that is the biggest missing input for "
            "the reflexive rates read._"
        )
    return L
