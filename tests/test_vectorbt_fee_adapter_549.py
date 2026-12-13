"""#549 adapter call contract with an EXPLICIT synthetic vectorbt stub.

The real RFA run_vectorbt_backtest implementation executes, but these tests
are NOT a pinned native vectorbt E2E test: they inject a fake Portfolio API
solely to verify the validator receives the configured native fee rate.
"""
from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest


def native_receipt(commission: float) -> pd.DataFrame:
    arr = np.zeros(1, dtype=[
        ('id', 'i8'), ('col', 'i8'), ('idx', 'i8'),
        ('size', 'f8'), ('price', 'f8'), ('fees', 'f8'), ('side', 'i8'),
    ])
    arr['id'] = [0]
    arr['col'] = [0]
    arr['idx'] = [1]
    arr['size'] = [2.0]
    arr['price'] = [100.0]
    arr['fees'] = [commission]
    arr['side'] = [0]
    return pd.DataFrame.from_records(arr)


def run_stub(monkeypatch, *, fee: float, requested_rate: float = 5.0):
    idx = pd.bdate_range('2026-11-09', periods=4, tz='UTC')
    close = pd.DataFrame({'SPY': [100.,100.,102.,103.]}, index=idx)
    targets = pd.DataFrame({'SPY': [0.5]}, index=idx[:1])
    starting = 10_000.0
    real_report = native_receipt(fee)

    class FakePortfolio:
        def __init__(self, prices):
            self.source = prices
            self.orders = SimpleNamespace(records=real_report)
        def value(self):
            return pd.Series(starting, index=self.source.index, dtype=float)
        def returns(self):
            return pd.Series(0.0, index=self.source.index, dtype=float)
        def assets(self):
            return pd.DataFrame(0.0, index=self.source.index,
                                columns=self.source.columns)

    mock_module = ModuleType('vectorbt')
    mock_module.Portfolio = SimpleNamespace(
        from_orders=lambda frame, **kwargs: FakePortfolio(frame))
    mock_portfolio = ModuleType('vectorbt.portfolio')
    mock_enums = ModuleType('vectorbt.portfolio.enums')
    mock_enums.SizeType = SimpleNamespace(TargetPercent=42)
    monkeypatch.setitem(sys.modules, 'vectorbt', mock_module)
    monkeypatch.setitem(sys.modules, 'vectorbt.portfolio', mock_portfolio)
    monkeypatch.setitem(sys.modules, 'vectorbt.portfolio.enums', mock_enums)

    # Import the actual complete source adapter. The tiny backtest stub is
    # confined to these tests; it is NOT a claim that real engines executed.
    stub_backtest = ModuleType('reflexive.research.backtest')
    def fake_canonical(frame, weights, *, cost_bps):
        return {
            'returns': pd.Series(0.0, index=frame.index, dtype=float),
            'equity': pd.Series(1.0, index=frame.index, dtype=float),
        }
    stub_backtest.backtest = fake_canonical
    # Import the real package before the stub so it cannot leak into
    # reflexive/__init__.py when this file runs on its own.
    import reflexive.research.vectorbt_engine as adapter
    monkeypatch.setitem(sys.modules, 'reflexive.research.backtest', stub_backtest)
    monkeypatch.setattr(adapter, 'version', lambda pkg: '1.2.1')
    monkeypatch.setattr(adapter, 'backtest', fake_canonical)
    return adapter.run_vectorbt_backtest(close, targets,
                                       cost_bps=requested_rate,
                                       starting_cash=starting)


@pytest.mark.parametrize('fee', [0.0, 0.09, 0.11, 10.0])
def test_actual_adapter_must_refuse_wrong_native_commission(monkeypatch, fee):
    with pytest.raises(ValueError, match='commission fee rate mismatch'):
        run_stub(monkeypatch, fee=fee)


def test_actual_adapter_accepts_matching_native_commission(monkeypatch):
    report = run_stub(monkeypatch, fee=0.10)
    assert report['stats']['n_orders'] == 1
    assert report['modeled_fee_fraction'].iloc[1] == pytest.approx(0.10 / 10_000)
    assert report['broker_execution_allowed'] is False
    assert report['promotion_authorized'] is False
    assert report['source_truth_attested'] is False


def test_actual_adapter_zero_rate_zero_fee_supported(monkeypatch):
    result = run_stub(monkeypatch, fee=0.0, requested_rate=0.0)
    assert result['modeled_fee_fraction'].sum() == 0
    assert not result['economic_edge_proven']
