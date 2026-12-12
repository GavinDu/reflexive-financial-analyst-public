"""#767: no lossy native-to-modeled event-clock conversion at causal gates."""
from dataclasses import replace

import pandas as pd
import pytest
from test_final_target_risk import screen
from test_governed_run_identity import _fixture
from test_hidden_news_first_known_clock_441 import LocalReceiptStore, source
from test_paper_fill_quote_age_end_451 import bar as fill_bar
from test_paper_fill_quote_age_end_451 import simulate
from test_paper_multi_bar_event_bridge_453 import bar, order, policy, replay

from reflexive.research.governed_run_identity import build_governed_run_identity
from reflexive.research.hidden.events import events_from_newsdb
from reflexive.research.paper_event_ledger import PaperTransition
from reflexive.research.paper_fill_event_bridge import replay_single_modeled_bar_fill
from reflexive.research.paper_fills import FillAssumptions


@pytest.mark.parametrize("end", [
    "2026-11-06T14:02:00.000000001Z",
    "2026-11-06T10:02:00,000000001-04:00",
])
def test_model_cannot_fill_a_bar_one_ns_after_evaluation(end):
    result = simulate(quote=fill_bar(end_at=end),
                      evaluated="2026-11-06T14:02:00Z")
    assert result["status"] == "blocked"
    assert result["filled_quantity"] == 0
    assert result["broker_execution_allowed"] is False


def test_microsecond_precision_bar_boundary_still_executable_in_model():
    out = simulate(quote=fill_bar(end_at="2026-11-06T14:02:00.000001Z"),
                   evaluated="2026-11-06T14:02:00.000001Z")
    assert out["status"] == "paper_simulated_partial"
    assert out["broker_execution_allowed"] is False


def test_submicrosecond_transition_cannot_hide_future_event():
    with pytest.raises(ValueError, match="precision"):
        PaperTransition(
            event_id="e1", order_id="q1", sequence=1, kind="SUBMIT",
            occurred_at="2026-11-19T12:00:00.000000001Z",
            known_at="2026-11-19T12:00:00Z",
        )


def test_single_bar_bridge_rejects_later_evaluation_before_replay():
    ticket = order()
    with pytest.raises(ValueError, match="precision"):
        replay_single_modeled_bar_fill(
            order=ticket, bar={}, submitted_at="2026-11-19T11:00:00Z",
            evaluated_at="2026-11-19T19:00:00.000000001Z",
            assumptions=FillAssumptions(), policy=policy(ticket),
            initial_cash_usd=50000.0, initial_shares={},
        )


def test_multibar_receipt_and_cancel_ack_do_not_truncate_native_clocks():
    with pytest.raises(ValueError, match="precision"):
        replace(bar(), first_available_at="2026-11-19T12:00:46.000000001Z")
    with pytest.raises(ValueError, match="precision"):
        replay(cancel="2026-11-19T13:00:00.000000001Z")


def test_risk_screen_cannot_treat_future_ns_quote_as_observed():
    result = screen(quotes={"SPY": {"price": 100.0,
                    "observed_at": "2026-11-12T12:00:30.000000001Z"}})
    assert result["numeric_screen_passed"] is False
    assert result["new_risk_authorized"] is False


def test_governed_identity_cannot_round_away_future_source_receipt(tmp_path):
    spec, config = _fixture(tmp_path)
    spec["source_revisions"]["market"]["first_available_at"] = (
        "2026-11-12T15:00:00.000000001Z"
    )
    with pytest.raises(ValueError, match="precision"):
        build_governed_run_identity(
            root=tmp_path, names=["prices.csv", "calendar.json"], spec=spec,
            config=config, replay_bundle_sha256="b" * 64,
        )


def test_news_db_does_not_receive_a_truncated_pandas_asof():
    db = LocalReceiptStore([])
    with pytest.raises(ValueError, match="precision"):
        events_from_newsdb(db, source(),
                           available_asof=pd.Timestamp("2026-11-09T23:00:00.000000001Z"))
    assert db.receipt_calls == []
