"""Tests for the prediction ledger (record, score, calibration)."""
import numpy as np
import pandas as pd
import pytest

from reflexive.bayes.ledger import (PredictionLedger, calibration_report,
                                    score_predictions)


def _report(implied=2.0, posterior=3.0, p=0.6):
    return pd.DataFrame([{
        "assumption": "inflation", "implied": implied,
        "posterior": posterior, "edge_z": 1.5, "repricing_p": p,
        "bet_score": 0.9}])


@pytest.fixture()
def ledger(tmp_path):
    return PredictionLedger(tmp_path / "ledger.sqlite3")


def _macro_panel(values, start="2026-01-05"):
    idx = pd.bdate_range(start, periods=len(values))
    macro = pd.DataFrame({"T10YIE": values}, index=idx)
    close = pd.DataFrame({"SPY": np.linspace(100, 110, len(values))},
                         index=idx)
    return close, macro


def test_record_idempotent(ledger):
    assert ledger.record("2026-01-05", _report(), "expansion") == 1
    assert ledger.record("2026-01-05", _report(), "expansion") == 0
    assert len(ledger.predictions()) == 1


def test_score_full_convergence(ledger):
    # predict on day 0: implied 2.0 -> posterior 3.0; T10YIE rises to 3.0
    # by the 5th trading day and stays there
    values = [2.0] * 5 + [3.0] * 40
    close, macro = _macro_panel(values)
    ledger.record("2026-01-05", _report(), None)
    n = score_predictions(ledger, close, macro, horizons=(5,))
    assert n == 1
    out = ledger.outcomes().iloc[0]
    assert out["realized"] == pytest.approx(3.0)
    assert out["direction_hit"] == 1
    assert out["convergence"] == pytest.approx(1.0)
    assert out["repricing_event"] == 1
    assert out["brier"] == pytest.approx((0.6 - 1.0) ** 2)


def test_score_moved_away(ledger):
    values = [2.0] * 5 + [1.0] * 40  # falls instead of rising
    close, macro = _macro_panel(values)
    ledger.record("2026-01-05", _report(), None)
    score_predictions(ledger, close, macro, horizons=(5,))
    out = ledger.outcomes().iloc[0]
    assert out["direction_hit"] == 0
    assert out["convergence"] == pytest.approx(-1.0)
    assert out["repricing_event"] == 0
    assert out["brier"] == pytest.approx(0.6 ** 2)


def test_immature_prediction_not_scored(ledger):
    values = [2.0] * 10
    close, macro = _macro_panel(values)
    ledger.record("2026-01-05", _report(), None)
    n = score_predictions(ledger, close, macro, horizons=(20,))
    assert n == 0
    assert ledger.outcomes().empty


def test_calibration_report_empty(ledger):
    rep = calibration_report(ledger)
    assert rep["n_predictions"] == 0 and "note" in rep


def test_calibration_report_aggregates(ledger):
    values = [2.0] * 5 + [3.0] * 40
    close, macro = _macro_panel(values)
    ledger.record("2026-01-05", _report(), None)
    score_predictions(ledger, close, macro, horizons=(5,))
    rep = calibration_report(ledger)
    g = rep["by_group"]["inflation@5d"]
    assert g["n"] == 1 and g["direction_hit_rate"] == 1.0
    assert g["mean_convergence"] == pytest.approx(1.0)
    assert "reliability" in rep


def test_legacy_outcome_cannot_be_silently_replaced_by_revised_truth(ledger):
    import sqlite3

    ledger.record("2026-01-05", _report(), None)
    ledger.record_outcome(1, 5, "2026-01-12", 3.0, True, 1.0, True, 0.16)
    ledger.record_outcome(1, 5, "2026-01-12", 3.0, True, 1.0, True, 0.16)
    with pytest.raises(ValueError, match="legacy outcome changed"):
        ledger.record_outcome(1, 5, "2026-01-12", 1.0, False, -1.0, False, 0.36)
    with pytest.raises(sqlite3.IntegrityError):
        ledger.conn.execute("UPDATE outcomes SET brier=0 WHERE prediction_id=1")
    assert float(ledger.outcomes().iloc[0]["realized"]) == 3.0
