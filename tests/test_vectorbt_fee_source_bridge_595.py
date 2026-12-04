"""Source-close and modeled commission binding of validated native orders.

The pinned portfolio is mocked; this tests adapter source consistency only.
"""
from __future__ import annotations
import pandas as pd
import pytest
from reflexive.research.vectorbt_order_records import validated_vectorbt_order_records
from test_vectorbt_native_record_bridge_591 import native, run_fake, market


def test_source_consistent_fee_valid_at_real_adapter_boundary(monkeypatch):
    x=run_fake(monkeypatch,native())
    assert x['modeled_fee_fraction'].iloc[1] == pytest.approx(0.0505/1000)


def test_forged_price_with_matching_fee_is_not_source_close(monkeypatch):
    o=native(); o.loc[0,'price']=90.; o.loc[0,'fees']=.045
    with pytest.raises(ValueError,match='observed source close'):
        run_fake(monkeypatch,o)


def test_forged_price_without_fee_change_is_rejected(monkeypatch):
    o=native(); o.loc[0,'price']=90.
    with pytest.raises(ValueError,match='commission fee|observed source close'):
        run_fake(monkeypatch,o)


def test_source_session_mismatch_fails_instead_of_same_day_matching(monkeypatch):
    o=native(); o.loc[0,'idx']=2  # native still reports session-1 $101
    with pytest.raises(ValueError,match='observed source close'):
        run_fake(monkeypatch,o)


@pytest.mark.parametrize('fake_fee', [0., 0.05, 1.0])
def test_native_report_fee_must_equal_configured_proportional_policy(monkeypatch,fake_fee):
    o=native(); o.loc[0,'fees']=fake_fee
    with pytest.raises(ValueError,match='commission fee rate'):
        run_fake(monkeypatch,o)


def test_true_zero_cost_model_can_have_zero_fee():
    o=native(); o.loc[0,'fees']=0.
    idx,qty,px,fees=validated_vectorbt_order_records(
        o,n_sessions=4,n_assets=1,expected_cost_bps=0)
    assert fees.tolist()==[0.] and idx.tolist()==[1]


def test_source_close_externally_rebased_price_is_rejected():
    o=native(); close,_=market()
    close.iloc[1,0]=102.
    with pytest.raises(ValueError,match='observed source close'):
        validated_vectorbt_order_records(
            o,n_sessions=4,n_assets=1,observed_close_prices=close)


def test_invalid_source_panel_shape_refused_before_native_attribution():
    o=native(); close,_=market()
    with pytest.raises(ValueError,match='source close panel'):
        validated_vectorbt_order_records(
            o,n_sessions=3,n_assets=1,observed_close_prices=close)


def test_correct_source_and_fee_round_trip():
    o=native(); close,_=market()
    idx,qty,px,fees=validated_vectorbt_order_records(
        o,n_sessions=4,n_assets=1,expected_cost_bps=5.,observed_close_prices=close)
    assert idx.tolist()==[1] and qty.tolist()==[1.] and px.tolist()==[101.]
    assert fees.tolist()==pytest.approx([.0505])


def test_empty_orders_do_not_fabricate_model_fees():
    o=native(0);close,_=market()
    idx,size,price,fees=validated_vectorbt_order_records(
        o,n_sessions=4,n_assets=1,expected_cost_bps=5.,observed_close_prices=close)
    assert len(idx)==len(size)==len(price)==len(fees)==0


def test_subcent_nonzero_price_deviation_rejected_when_zero_slippage_contract(monkeypatch):
    o=native(); o.loc[0,'price']=101.+1e-12
    o.loc[0,'fees']=o.loc[0,'price']*5/10000
    with pytest.raises(ValueError,match='observed source close'):
        run_fake(monkeypatch,o)
