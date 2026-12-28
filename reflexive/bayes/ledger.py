"""Prediction ledger: record the mispricing engine's daily claims, score them.

The daily briefing makes falsifiable predictions every run (implied vs
posterior, edge_z, repricing probability) and then discards them. This module
persists them and, after a horizon, scores what actually happened:

  direction_hit   realized implied moved the way the posterior said
  convergence     (realized - implied) / (posterior - implied); 1.0 = the
                  market fully repriced to the posterior, 0 = no move,
                  negative = moved away
  repricing_event convergence >= 0.5 (the market moved at least halfway)
  brier           (repricing_p - repricing_event)^2, compared against a
                  climatology baseline (always predict the base rate)

Realized implied values are recomputed with the SAME extract_implied_prior
formulas used at prediction time, on data sliced to the target date, so a
prediction is always judged by its own yardstick. Storage is SQLite;
the daily loop appends, a scorer (CLI or cron) grades matured predictions.

This module measures. It does not tune anything: fitting parameters against
ledger outcomes is calibrate.py's job, behind the usual gates.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

DEFAULT_DB_PATH = Path("predictions/ledger.sqlite3")
DEFAULT_HORIZONS = (5, 20, 60)
REPRICING_THRESHOLD = 0.5  # convergence at/above this counts as a repricing

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY,
    date TEXT NOT NULL,
    assumption TEXT NOT NULL,
    implied REAL NOT NULL,
    posterior REAL NOT NULL,
    edge_z REAL NOT NULL,
    repricing_p REAL NOT NULL,
    bet_score REAL,
    regime TEXT,
    UNIQUE(date, assumption)
);
CREATE TABLE IF NOT EXISTS outcomes (
    prediction_id INTEGER NOT NULL REFERENCES predictions(id),
    horizon INTEGER NOT NULL,
    target_date TEXT NOT NULL,
    realized REAL NOT NULL,
    direction_hit INTEGER,
    convergence REAL,
    repricing_event INTEGER NOT NULL,
    brier REAL NOT NULL,
    UNIQUE(prediction_id, horizon)
);
CREATE TABLE IF NOT EXISTS portfolio_forecasts (
    id INTEGER PRIMARY KEY,
    date TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    regime TEXT,
    weights TEXT NOT NULL,
    q05 REAL, q25 REAL, q50 REAL, q75 REAL, q95 REAL,
    mean REAL, es95 REAL,
    cash_return REAL,
    UNIQUE(date, horizon)
);
"""


def default_db_path() -> Path:
    return Path(os.environ.get("LEDGER_DB_PATH", DEFAULT_DB_PATH))


class PredictionLedger:
    """Append-only store of mispricing predictions and their outcomes."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.executescript(_SCHEMA)
        columns = {row[1] for row in self.conn.execute("PRAGMA table_info(portfolio_forecasts)")}
        if "cash_return" not in columns:  # a ledger from before cash interest was kept
            self.conn.execute("ALTER TABLE portfolio_forecasts ADD COLUMN cash_return REAL")
        self.conn.commit()

    def record(self, date: str, report: pd.DataFrame, regime: str | None = None) -> int:
        """Append one day's mispricing report. Idempotent per (date,
        assumption): re-recording the same day replaces nothing and adds
        nothing. Returns the number of new rows."""
        if report is None or report.empty:
            return 0
        n = 0
        for _, r in report.iterrows():
            cur = self.conn.execute(
                """INSERT OR IGNORE INTO predictions
                   (date, assumption, implied, posterior, edge_z,
                    repricing_p, bet_score, regime)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(date),
                    str(r["assumption"]),
                    float(r["implied"]),
                    float(r["posterior"]),
                    float(r["edge_z"]),
                    float(r["repricing_p"]),
                    float(r["bet_score"]) if pd.notna(r.get("bet_score")) else None,
                    regime,
                ),
            )
            n += cur.rowcount
        self.conn.commit()
        return n

    def predictions(self) -> pd.DataFrame:
        return pd.read_sql(
            "SELECT * FROM predictions ORDER BY date, assumption", self.conn
        )

    def unscored(self, horizon: int) -> pd.DataFrame:
        return pd.read_sql(
            """SELECT p.* FROM predictions p
               LEFT JOIN outcomes o
                 ON o.prediction_id = p.id AND o.horizon = ?
               WHERE o.prediction_id IS NULL
               ORDER BY p.date""",
            self.conn,
            params=(horizon,),
        )

    def record_outcome(
        self,
        prediction_id: int,
        horizon: int,
        target_date: str,
        realized: float,
        direction_hit: bool | None,
        convergence: float | None,
        repricing_event: bool,
        brier: float,
    ) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO outcomes
               (prediction_id, horizon, target_date, realized,
                direction_hit, convergence, repricing_event, brier)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                prediction_id,
                horizon,
                target_date,
                realized,
                None if direction_hit is None else int(direction_hit),
                convergence,
                int(repricing_event),
                brier,
            ),
        )
        self.conn.commit()

    def outcomes(self) -> pd.DataFrame:
        return pd.read_sql(
            """SELECT o.*, p.date AS pred_date, p.assumption,
                      p.implied, p.posterior, p.repricing_p
               FROM outcomes o JOIN predictions p ON p.id = o.prediction_id
               ORDER BY p.date""",
            self.conn,
        )

    def record_portfolio_forecast(
        self,
        date: str,
        weights: dict,
        samples,
        regime: str | None = None,
        horizon: int = 21,
        cash_return: float = 0.0,
    ) -> None:
        """Store one day's portfolio return forecast (quantiles only --
        samples are reproducible from the recorded weights + regime).

        ``cash_return`` is the interest over the horizon that the samples count for CASH;
        scoring counts the same.

        Idempotent per (date, horizon)."""
        import json

        s = np.asarray(samples, float)
        q = np.quantile(s, [0.05, 0.25, 0.5, 0.75, 0.95])
        tail = s[s <= q[0]]
        es95 = float(tail.mean()) if len(tail) else float(q[0])
        self.conn.execute(
            """INSERT OR IGNORE INTO portfolio_forecasts
               (date, horizon, regime, weights, q05, q25, q50, q75, q95,
                mean, es95, cash_return)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                str(date),
                int(horizon),
                regime,
                json.dumps(weights),
                *(float(x) for x in q),
                float(s.mean()),
                es95,
                float(cash_return),
            ),
        )
        self.conn.commit()

    def portfolio_forecasts(self) -> pd.DataFrame:
        return pd.read_sql("SELECT * FROM portfolio_forecasts ORDER BY date", self.conn)

    def close(self) -> None:
        """Close the SQLite connection owned by this ledger."""
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def __del__(self) -> None:
        connection = getattr(self, "conn", None)
        if connection is not None:
            connection.close()


def _implied_at(close: pd.DataFrame, macro: pd.DataFrame, upto: pd.Timestamp) -> dict:
    """Implied prior as of `upto`, using the engine's own formulas."""
    from .mispricing import extract_implied_prior

    shim = SimpleNamespace(
        close=close.loc[:upto],
        macro=macro.loc[:upto] if macro is not None else pd.DataFrame(),
    )
    return {k: a.implied for k, a in extract_implied_prior(shim).items()}


def score_predictions(
    ledger: PredictionLedger,
    close: pd.DataFrame,
    macro: pd.DataFrame | None = None,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
) -> int:
    """Grade every matured prediction. Returns outcomes written.

    A prediction dated D is scored at horizon h against the implied read on
    the h-th trading day after the last trading day on/before D. Predictions
    whose horizon has not elapsed yet are left unscored.
    """
    from data_loader.market import align_macro_to_daily, align_to_trading_calendar

    # horizons are TRADING days: drop 24/7-asset weekend rows first
    close = align_to_trading_calendar(close)
    if macro is not None and not macro.empty:
        # scoring grades against REALIZED prints (what the series actually
        # showed for that date); point-in-time lags govern live features
        # (state building), not outcome measurement
        macro = align_macro_to_daily(macro, close.index, point_in_time=False)
    else:
        macro = pd.DataFrame(index=close.index)
    index = close.index
    written = 0
    for h in horizons:
        for _, p in ledger.unscored(h).iterrows():
            pred_day = pd.Timestamp(p["date"])
            pos = int(index.searchsorted(pred_day, side="right")) - 1
            if pos < 0 or pos + h >= len(index):
                continue  # not mature yet (or predates the price panel)
            target = index[pos + h]
            realized_map = _implied_at(close, macro, target)
            if p["assumption"] not in realized_map:
                continue
            realized = float(realized_map[p["assumption"]])
            gap = float(p["posterior"]) - float(p["implied"])
            moved = realized - float(p["implied"])
            if abs(gap) < 1e-9:
                # no predicted gap: direction/convergence undefined, and
                # with nothing to reprice toward there is no repricing event
                direction_hit, convergence = None, None
                event = False
            else:
                direction_hit = bool(
                    np.sign(moved) == np.sign(gap) and abs(moved) > 1e-9
                )
                convergence = float(moved / gap)
                event = bool(convergence >= REPRICING_THRESHOLD)
            brier = float((float(p["repricing_p"]) - float(event)) ** 2)
            ledger.record_outcome(
                int(p["id"]),
                h,
                target.strftime("%Y-%m-%d"),
                realized,
                direction_hit,
                convergence,
                event,
                brier,
            )
            written += 1
    return written


def _non_overlapping(g: pd.DataFrame) -> pd.DataFrame:
    """Greedy non-overlapping subset: daily predictions at a fixed
    horizon overlap almost completely (21d windows share 20 days), so
    raw counts overstate the evidence ~horizon-fold. Keep a row only if
    it was predicted at/after the previous kept row's target date."""
    g = g.sort_values("pred_date")
    kept, last_target = [], None
    for _, r in g.iterrows():
        if last_target is None or r["pred_date"] >= last_target:
            kept.append(r)
            last_target = r["target_date"]
    return pd.DataFrame(kept) if kept else g.iloc[0:0]


def calibration_report(ledger: PredictionLedger) -> dict:
    """Aggregate scored outcomes: is the engine calibrated, and does it
    beat just predicting the base rate?"""
    out = ledger.outcomes()
    report: dict = {
        "n_predictions": len(ledger.predictions()),
        "n_scored": len(out),
        "by_group": {},
    }
    if out.empty:
        report["note"] = (
            "no matured outcomes yet; the ledger needs "
            "predictions older than the shortest horizon"
        )
        return report
    groups = [("ALL", out)]
    for (assumption, horizon), g in out.groupby(["assumption", "horizon"]):
        groups.append((f"{assumption}@{horizon}d", g))
    for name, g in groups:
        n_raw = len(g)
        g = _non_overlapping(g)  # headline stats on independent bets only
        base_rate = float(g["repricing_event"].mean())
        brier = float(g["brier"].mean())
        brier_clim = float(((base_rate - g["repricing_event"]) ** 2).mean())
        hits = g["direction_hit"].dropna()
        report["by_group"][name] = {
            "n": len(g),
            "n_raw": int(n_raw),
            "direction_hit_rate": (float(hits.mean()) if len(hits) else None),
            "mean_convergence": (
                float(g["convergence"].mean())
                if g["convergence"].notna().any()
                else None
            ),
            "event_rate": base_rate,
            "mean_brier": brier,
            "climatology_brier": brier_clim,
            "brier_skill": (float(1 - brier / brier_clim) if brier_clim > 0 else None),
        }
    # reliability of repricing_p: bucket predictions, compare mean p to the
    # observed event rate in each bucket (non-overlapping rows only)
    out_eff = (
        pd.concat(
            [_non_overlapping(g) for _, g in out.groupby(["assumption", "horizon"])]
        )
        if not out.empty
        else out
    )
    bins = pd.cut(out_eff["repricing_p"], bins=[-0.01, 0.25, 0.4, 0.55, 0.7, 1.0])
    rel = out_eff.groupby(bins, observed=True).agg(
        n=("repricing_event", "size"),
        mean_p=("repricing_p", "mean"),
        event_rate=("repricing_event", "mean"),
    )
    report["reliability"] = {
        str(k): {
            "n": int(v["n"]),
            "mean_p": float(v["mean_p"]),
            "event_rate": float(v["event_rate"]),
        }
        for k, v in rel.iterrows()
    }
    return report


def score_portfolio_forecasts(
    ledger: PredictionLedger, close: pd.DataFrame
) -> pd.DataFrame:
    """Grade matured portfolio forecasts against realized returns.

    Returns one row per matured forecast: realized weighted return
    (weights x asset returns over the horizon; CASH earns the interest
    the forecast counted, or 0 for a row that didn't keep it), an
    approximate PIT from the stored quantiles (piecewise-linear CDF),
    approximate CRPS from the 5 stored quantiles (2x mean pinball loss),
    and the 5% VaR breach flag.
    """
    import json

    fc = ledger.portfolio_forecasts()
    if fc.empty:
        return fc
    cal = close.index
    rows = []
    taus = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    for _, f in fc.iterrows():
        d = pd.Timestamp(f["date"])
        if d not in cal:
            continue
        i = int(cal.get_loc(d))
        if i + int(f["horizon"]) >= len(cal):
            continue  # not matured
        w = json.loads(f["weights"])
        interest = f["cash_return"]
        realized = w.get("CASH", 0.0) * (float(interest) if pd.notna(interest) else 0.0)
        for tkr, wt in w.items():
            if tkr == "CASH" or tkr not in close.columns:
                continue
            p0, p1 = close[tkr].iloc[i], close[tkr].iloc[i + int(f["horizon"])]
            if pd.notna(p0) and pd.notna(p1) and p0 > 0:
                realized += wt * (p1 / p0 - 1.0)
        qs = np.array([f["q05"], f["q25"], f["q50"], f["q75"], f["q95"]])
        pit = float(np.interp(realized, qs, taus, left=0.025, right=0.975))
        pinball = np.where(
            realized >= qs, taus * (realized - qs), (1 - taus) * (qs - realized)
        )
        rows.append(
            {
                "date": f["date"],
                "horizon": int(f["horizon"]),
                "regime": f["regime"],
                "realized": realized,
                "pit": pit,
                "crps_approx": float(2 * pinball.mean()),
                "var_breach": bool(realized < f["q05"]),
            }
        )
    return pd.DataFrame(rows)


def portfolio_calibration(ledger: PredictionLedger, close: pd.DataFrame) -> dict:
    """Summary of scored portfolio forecasts: 5% VaR breach rate (target
    ~0.05), PIT uniformity (mean ~0.5), mean approximate CRPS."""
    sc = score_portfolio_forecasts(ledger, close)
    if sc.empty:
        return {"n": 0, "note": "no matured portfolio forecasts yet"}
    return {
        "n": len(sc),
        "var_breach_rate": float(sc["var_breach"].mean()),
        "pit_mean": float(sc["pit"].mean()),
        "mean_crps_approx": float(sc["crps_approx"].mean()),
    }


def print_report(report: dict) -> None:
    print(
        f"predictions recorded: {report['n_predictions']}, "
        f"outcomes scored: {report['n_scored']}"
    )
    if "note" in report:
        print(report["note"])
        return
    for name, g in report["by_group"].items():
        conv = (
            f"{g['mean_convergence']:+.2f}"
            if g["mean_convergence"] is not None
            else "n/a"
        )
        skill = f"{g['brier_skill']:+.2f}" if g["brier_skill"] is not None else "n/a"
        print(
            f"  {name:18s} n={g['n']:4d} hit={g['direction_hit_rate']} "
            f"conv={conv} brier={g['mean_brier']:.3f} "
            f"(climatology {g['climatology_brier']:.3f}, skill {skill})"
        )
    print("reliability (repricing_p bucket -> observed event rate):")
    for bucket, v in report["reliability"].items():
        print(
            f"  {bucket}: n={v['n']}, mean p={v['mean_p']:.2f}, "
            f"observed={v['event_rate']:.2f}"
        )


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="reflexive.bayes.ledger")
    ap.add_argument("cmd", choices=["report", "score"])
    ap.add_argument("--db", default=None)
    args = ap.parse_args(argv)
    ledger = PredictionLedger(args.db)
    if args.cmd == "score":
        from data_loader.market import fetch_fred, fetch_prices_sequential

        from ..core.config import UNIVERSE
        from .mispricing import extract_implied_prior  # noqa: F401 (warm)

        frames = fetch_prices_sequential(sorted(set(UNIVERSE)), period="5y")
        macro = fetch_fred()
        n = score_predictions(ledger, frames["close"], macro)
        print(f"scored {n} new outcomes")
    print_report(calibration_report(ledger))


if __name__ == "__main__":
    main()
