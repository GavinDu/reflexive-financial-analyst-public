"""
Reflexive Macro Strategy Framework
=================================
A quantitative research scaffold that operationalizes Soros-style reflexivity
as a control-systems problem:

    Beliefs -> Actions -> Prices -> Fundamentals -> Beliefs

instead of the traditional  Fundamentals -> Prices.

Design principle (the important one):
    Don't build one reflexivity indicator. Build a state-space of independent
    forces, then measure how strongly they reinforce or oppose each other.

The 10-factor state space
-------------------------
 1. Fundamental state   - what the economy is actually doing
 2. Valuation           - how much reality is already priced
 3. Price / trend       - the market's directional memory (multi-speed)
 4. Expectations        - what investors believe will happen
 5. Positioning / flow  - who is already positioned
 6. Liquidity           - how easily price can move (price-impact elasticity)
 7. Credit / leverage   - the financial accelerator
 8. Financial conditions- aggregate funding environment (NFCI family)
 9. Volatility          - the system's nonlinear sensitivity (a state variable)
10. Constraint/fragility- distance to forced regime change

Reflexive gain (the central metric)
-----------------------------------
Instead of one gain, four partial gains whose product approximates the
closed-loop gain:

    G_reflexive ~= G_B * G_F * G_M * G_Fund

    G_B    = d(Expectations) / d(Price)      (behavioral gain)
    G_F    = d(Flow) / d(Expectations)       (flow gain)
    G_M    = d(Price) / d(Flow)              (market-impact gain)
    G_Fund = d(Fundamentals) / d(Price)      (fundamental gain)

Because true expectations/flow data needs institutional feeds, v1 estimates
observable proxies with rolling regressions on price/volume/macro data and
labels every proxy honestly. See EXTENSION POINTS.

Strategies (5 horizons)
-----------------------
 1. short_term_shock_continuation  - 1-5 day holding, reflexive shock + flow
 2. weekly_reflexive_trend         - 1-4 week holding, multi-speed trend
 3. monthly_macro_regime           - 1-3 month holding, cross-asset rotation
 4. quarterly_financial_accelerator- 3-12 month holding, credit-cycle states
 5. yearly_risk_budget             - 1-3 year horizon, portfolio risk scalar

Plus: event-study shock/decay classifier (absorb / persist / amplify).

Data
----
 * Prices/volume/OHLC: yfinance (no key needed)
 * Macro: FRED via fredapi (needs free API key in FRED_API_KEY env var;
   everything still runs price-only without it)

Usage
-----
    python reflexive_macro_strategy.py            # runs demo on SPY
    python reflexive_macro_strategy.py --no-fred  # price-only mode

    from reflexive_macro_strategy import *
    px = fetch_prices(["SPY","TLT","GLD"])
    state = build_state(px)
    w = strategy_weekly_reflexive_trend(state)
    res = backtest(px[["SPY"]], w, cost_bps=5)

Research hierarchy (recommended order)
--------------------------------------
 Phase 1: transparent features (z-score, velocity, acceleration, interactions)
 Phase 2: reflexivity proxies (rolling betas for each partial gain)
 Phase 3: regime detection (stable/expansion/reflexive/overheated/
          constraint/inversion/recovery)
 Phase 4: strategy (state -> signal -> sizing -> execution)
 Phase 5: ML only after structure works (HMM, Kalman, change-point detection)

Honest limitations of v1
-------------------------
 * No CFTC positioning, ETF flows, options IV/skew, dealer gamma, Treasury
   depth, CDS, earnings revisions, or margin-debt feeds (see EXTENSION POINTS).
 * FRED series need an API key; without it macro factors degrade gracefully.
 * Valuation is proxied (no true CAPE/forward-EPS feed in v1).
 * Backtester is vectorized: no intraday slippage model, no borrow costs,
   no corporate-action subtleties beyond yfinance auto-adjust.
 * This is a research scaffold, not a production trading system.
"""

from __future__ import annotations

import os

from reflexive import *
from reflexive import build_state, build_state_from_frames, make_synthetic_bars


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="10y")
    ap.add_argument("--no-fred", action="store_true")
    ap.add_argument(
        "--synthetic",
        action="store_true",
        help="use generated offline data (no network needed)",
    )
    args = ap.parse_args()

    print("Building market state...")
    if args.synthetic:
        syn = make_synthetic_bars(
            ["SPY", "TLT", "GLD", "UUP", "HYG", "BZ=F"],
            years=10,
            seed=20261206,
            asof="2026-12-04",
        )
        state = build_state_from_frames(
            syn["close"], syn["volume"], syn["ohlc"], syn["macro"]
        )
        # synthetic 24/7 gold: GLD path extended to weekends
        paxg = make_synthetic_paxg(syn["close"]["GLD"])
        brent = syn["close"]["BZ=F"].pct_change()
    else:
        state = build_state(
            period=args.period,
            fred_api_key=None if args.no_fred else os.environ.get("FRED_API_KEY"),
        )
        try:
            oh = fetch_offhours(["PAXG-USD", "BZ=F"], period=args.period)
            paxg = oh["close"]["PAXG-USD"]
            brent = oh["close"]["BZ=F"].pct_change()
        except Exception as e:  # noqa: BLE001 - 24/7 feed is optional
            print(f"[offhours] unavailable: {e}")
            paxg, brent = None, None

    print("\n-- Shock/decay event study (SPY) --")
    ev = state.events
    if not ev.empty:
        print(ev["regime"].value_counts().to_string())
        print("\nMost recent amplified events:")
        amp = ev[ev.regime == "amplify"].tail(5)
        print(
            amp[
                [
                    c
                    for c in amp.columns
                    if c in ("shock", "shock_z", "fwd_5d", "fwd_20d")
                ]
            ].to_string()
            if not amp.empty
            else "  (none in sample)"
        )

    print("\n-- Reflexive gain (tail) --")
    if not state.gain.empty:
        cols = [
            c
            for c in ("G_B", "G_F", "G_M", "G_Fund", "G_loop_state_adj", "stability")
            if c in state.gain.columns
        ]
        print(state.gain[cols].tail(8).to_string())

    # --- 24/7 gold (暗盘黄金): weekend fear gauge + energy-shock screen ---
    print("\n-- 24/7 gold / energy-shock screen --")
    if paxg is not None:
        attach_offhours(state, paxg)
        wf = state.factors["offhours"]["weekend_fear"]
        print("weekend_fear tail:")
        print(wf.tail(6).to_string())
        print("top-5 fear weekends:")
        print(wf.nlargest(5).to_string())
    if brent is not None:
        eshocks = detect_energy_shock(brent)
        print(f"energy shocks (Brent >+4%/day): {len(eshocks)}")
        if not eshocks.empty:
            print(eshocks.tail(5).to_string())
        # liquidation signature: oil shock + gold down (+ volume spike)
        liq = state.factors["liquidity"]
        gvol = (
            liq[("GLD", "vol_shock")] if ("GLD", "vol_shock") in liq.columns else None
        )
        gold_ret = state.close["GLD"].pct_change() if "GLD" in state.close else None
        if gold_ret is not None:
            lsig = liquidation_signature(
                brent.reindex(gold_ret.index).fillna(0), gold_ret, gvol
            )
            print(f"liquidation-signature days: {int(lsig.sum())}")
        # channel decomposition on GLD
        try:
            macro = state.macro
            d_ry = macro["DGS10"].diff() if "DGS10" in macro else None
            _contrib, dom = decompose_gold_move(
                gold_ret,
                d_real_yield=d_ry,
                d_oil=brent.reindex(gold_ret.index).fillna(0),
            )
            print("dominant gold channel (tail):")
            print(dom.tail(6).to_string())
            print("channel share over sample:")
            print(dom.value_counts(normalize=True).round(3).to_string())
        except Exception as e:  # noqa: BLE001 - decomposition is best-effort
            print(f"[decompose] skipped: {e}")

    # --- Bayesian mispricing -> investigated cases (the fusion) ---
    print("\n-- Bayesian mispricing report --")
    rep = mispricing_report(state)
    if not rep.empty:
        print(
            rep[
                [
                    "assumption",
                    "implied",
                    "posterior",
                    "edge_z",
                    "repricing_p",
                    "bet_score",
                ]
            ].to_string(index=False)
        )
        from reflexive.bayes.investigate.graph import trace_backward
        from reflexive.bayes.investigate.store import Store as CaseStore

        cstore = CaseStore(":memory:")
        cids = open_cases_for_report(cstore, rep, min_abs_edge_z=0.5)
        print(f"\nopened {len(cids)} investigated edge case(s):")
        for cid in cids:
            print(f"  {cid}: {cstore.get_case(cid).title}")
        if cids:
            # show the evidence chain behind the top edge, then human-gate it
            top = cids[0]
            res = trace_backward(cstore, top, f"{top}-A")
            print(f"\nevidence paths into {top}-A: {res['n_paths']}")
            approve_edge_case(cstore, top, reviewer="demo-pm", note="demo approval")
            print(
                "approved edges:", [e["case_id"] for e in approved_edges(cstore, cids)]
            )
        cstore.close()
    else:
        print("(no implied priors: price-only mode)")

    px = state.close[
        [c for c in ("SPY", "TLT", "GLD", "UUP", "HYG") if c in state.close.columns]
    ]
    w1 = strategy_short_term_shock(state)
    print_stats(
        "S1 short-term shock continuation (SPY, 1-5d)", backtest(px[["SPY"]], w1)
    )
    w2 = strategy_weekly_trend(state)
    print_stats("S2 weekly reflexive trend (SPY, 1-4w)", backtest(px[["SPY"]], w2))
    w3 = strategy_monthly_macro_regime(state)
    print_stats("S3 monthly macro regime (multi-asset, 1-3m)", backtest(px, w3))
    w4 = strategy_quarterly_accelerator(state)
    print_stats("S4 quarterly financial accelerator (3-12m)", backtest(px, w4))
    w5 = strategy_yearly_risk_budget(state)
    # The strategy returns diagnostic columns alongside executable targets.
    # Keep those diagnostics in `w5`, but pass only the declared price universe
    # to the strict backtester; underscore-prefixed metadata is not an asset.
    w5_targets = w5.reindex(columns=px.columns, fill_value=0.0)
    print_stats("S5 yearly risk budget (governor)", backtest(px, w5_targets))

    print(
        "\nDone. Next: Phase 2 — add CFTC/ETF/options feeds at EXTENSION POINTs, "
        "then Phase 3 regime HMM on the gain series."
    )


if __name__ == "__main__":
    main()
