"""#553: native v1 next-close price must match its observed RFA source close.

RFA configured price=close and slippage=0.0: an order record that reports
an unrelated monetary price is not a valid next-observed-close model fill.
These source-shaped tests do NOT execute installed native vectorbt.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_order_records import validated_vectorbt_order_records


DATES = pd.bdate_range('2026-11-09', periods=4, tz='UTC')


def source_close():
    return pd.DataFrame({'SPY': [100., 101., 102., 103.],
                         'QQQ': [200., 201., 202., 203.]}, index=DATES)


def native(*, col=0, idx=1, price=101., size=2., fee=0.101):
    d = np.zeros(1, dtype=[('id','i8'),('col','i8'),('idx','i8'),
                             ('size','f8'),('price','f8'),('fees','f8'),('side','i8')])
    d['col'] = [col]
    d['idx'] = [idx]
    d['size'] = [size]
    d['price'] = [price]
    d['fees'] = [fee]
    return pd.DataFrame.from_records(d)


def check(data, close=None):
    return validated_vectorbt_order_records(
        data, n_sessions=4, n_assets=2, expected_cost_bps=5.,
        observed_close_prices=source_close() if close is None else close)


@pytest.mark.parametrize('unobserved_price', [99.0, 100.0, 102.0, 104.0, 0.01, 1000.0])
def test_no_false_next_close_fill_from_another_source_bar(unobserved_price):
    with pytest.raises(ValueError, match='observed source close'):
        check(native(price=unobserved_price, fee=2*unobserved_price*0.0005))


def test_wrong_asset_source_close_fails_even_on_matching_session():
    with pytest.raises(ValueError, match='observed source close'):
        check(native(col=1, idx=1, price=101.0, fee=0.101))


def test_delayed_real_source_session_price_must_match_that_session():
    src = native(idx=3, price=103.0, fee=0.103)
    idx,size,px,fee=check(src)
    assert idx.tolist()==[3]
    assert px.tolist()==[103.]
    assert fee.tolist()==[0.103]
    assert size.tolist()==[2.]


def test_multiasset_observed_source_mapping_is_positional_and_lossless():
    row1=native(idx=2, col=1,price=202.0,fee=0.202)
    row2=native(idx=3, col=0,price=103.0,fee=0.103)
    row2.loc[0,'id']=1
    report=pd.concat([row1,row2],ignore_index=True)
    assert check(report)[2].tolist()==[202.,103.]


def test_actual_close_input_not_rewritten_by_ingress_or_report_check():
    close=source_close()
    before=close.copy(deep=True)
    data=native()
    check(data,close=close)
    pd.testing.assert_frame_equal(close,before)


class ForgedSourceClose(pd.DataFrame):
    @property
    def _constructor(self):
        return ForgedSourceClose
    def to_numpy(self,*args,**kwargs):
        raise AssertionError('untrusted source price subclass method must not run')


def test_source_close_dataframe_subclass_cannot_supply_fake_prices():
    with pytest.raises(ValueError,match='source close'):
        check(native(),close=ForgedSourceClose(source_close()))


@pytest.mark.parametrize('mutate',[
    lambda c: c.drop(columns=['QQQ']),
    lambda c: c.iloc[:-1].copy(),
    lambda c: c.assign(QQQ=c.QQQ.astype('object')),
    lambda c: c.assign(SPY=[100.,np.nan,102.,103.]),
    lambda c: c.assign(SPY=[100.,0.,102.,103.]),
    lambda c: c.assign(SPY=[True]*4),
    lambda c: c.set_axis([DATES[0]]*len(c)),
])
def test_invalid_source_close_panels_fail_closed(mutate):
    with pytest.raises(ValueError,match='source close'):
        check(native(),close=mutate(source_close()))


def test_legacy_pure_receipt_call_without_source_panel_remains_supported():
    src=native(price=99.,fee=0.099)
    result=validated_vectorbt_order_records(src,n_sessions=4,n_assets=2,expected_cost_bps=5.)
    assert result[2].tolist()==[99.]


def test_empty_native_orders_with_observed_close_panel_are_valid():
    out=check(native().iloc[:0].copy())
    assert all(len(v)==0 for v in out)


def test_bounded_source_panel_refused_before_large_copy(monkeypatch):
    import reflexive.research.vectorbt_order_records as receipts
    with monkeypatch.context() as patch:
        patch.setattr(receipts, '_MAX_SOURCE_CLOSE_CELLS', 7)
        with pytest.raises(ValueError, match='source close'):
            check(native())  # 4 sessions * 2 risky assets = 8 source cells


def test_late_caller_source_mutation_cannot_reprice_bound_receipt(monkeypatch):
    close = source_close()
    real_get = pd.DataFrame.__getitem__
    mutations = []

    def mutate_external_after_snapshot(frame, key):
        if key == 'id' and not mutations:
            mutations.append(True)
            close.loc[DATES[1], 'SPY'] = 999.0
        return real_get(frame, key)

    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, '__getitem__', mutate_external_after_snapshot)
        result = check(native(), close=close)
    assert mutations == [True]
    assert close.loc[DATES[1], 'SPY'] == 999.0
    assert result[2].tolist() == [101.0]
