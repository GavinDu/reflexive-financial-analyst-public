"""Synthetic ledger scope cases, not native execution evidence."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.nautilus_financial_receipts import (
    require_position_reconciliation,
)


def test_unregistered_source_symbols_are_not_native_position_witnesses():
    ledger = pd.DataFrame({"SPY": [0., 4.], "TLT": [0., 0.], "GLD": [0., 0.]})
    assert require_position_reconciliation({"SPY": 4}, ledger, ["SPY"], ledger.columns) == ["TLT", "GLD"]


def test_registered_flat_symbol_still_requires_native_witness():
    ledger = pd.DataFrame({"SPY": [0., 4.], "TLT": [0., 0.]})
    with pytest.raises(ValueError, match="snapshot"):
        require_position_reconciliation({"SPY": 4}, ledger, ["SPY", "TLT"], ledger.columns)
    assert require_position_reconciliation({"SPY": 4, "TLT": 0}, ledger, ["SPY", "TLT"], ledger.columns) == []


@pytest.mark.parametrize("bad", [1., -1., np.nan, np.inf, False, "0"])
def test_unregistered_historical_exposure_is_rejected_even_when_final_flat(bad):
    ledger = pd.DataFrame({"SPY": [0., 4.], "TLT": [bad, 0.]})
    with pytest.raises(ValueError, match="unregistered"):
        require_position_reconciliation({"SPY": 4}, ledger, ["SPY"], ledger.columns)


@pytest.mark.parametrize("snapshot", [{}, {"SPY": 4, "TLT": 0}, {"SPY": 4.5}, {"SPY": False}])
def test_incomplete_or_invalid_native_witness_still_rejected(snapshot):
    ledger = pd.DataFrame({"SPY": [0., 4.], "TLT": [0., 0.]})
    with pytest.raises(ValueError):
        require_position_reconciliation(snapshot, ledger, ["SPY"], ledger.columns)


def test_registered_ledger_mismatch_rejected():
    ledger = pd.DataFrame({"SPY": [0., 4.], "TLT": [0., 0.]})
    with pytest.raises(RuntimeError, match="do not reconcile"):
        require_position_reconciliation({"SPY": 3}, ledger, ["SPY"], ledger.columns)


@pytest.mark.parametrize("targets,source", [([], ["SPY"]), (["SPY", "SPY"], ["SPY"]), (["GLD"], ["SPY"]), (["SPY"], ["SPY", "TLT"]), (["SPY"], ["SPY", "SPY"])])
def test_invalid_scope_rejected(targets, source):
    with pytest.raises(ValueError, match="scope"):
        require_position_reconciliation({"SPY": 4}, pd.DataFrame({"SPY": [4.]}), targets, source)
