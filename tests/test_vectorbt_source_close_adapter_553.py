"""#553: verify actual RFA adapter calls strict observed-close source check.
Synthetic native Portfolio is intentionally mocked, not native E2E.
"""
from __future__ import annotations

import pytest
import test_vectorbt_fee_adapter_549 as fixtures


def test_adapter_refuses_plausible_percentage_fees_at_wrong_source_close(monkeypatch):
    original=fixtures.native_receipt
    def forged(fees):
        result=original(fees)
        result.loc[0,'price']=90.0
        return result
    with monkeypatch.context() as patch:
        patch.setattr(fixtures,'native_receipt',forged)
        with pytest.raises(ValueError,match='observed source close'):
            fixtures.run_stub(patch,fee=0.09)


def test_adapter_accepts_genuine_matching_source_close_no_slippage(monkeypatch):
    result=fixtures.run_stub(monkeypatch,fee=0.10)
    assert result['stats']['n_orders']==1
    assert result['modeled_fee_fraction'].iloc[1]==pytest.approx(0.10/10_000)
    assert result['broker_execution_allowed'] is False
    assert result['promotion_authorized'] is False
