"""Plain native pandas report objects cannot change evidence via instance.copy."""
import pandas as pd
import pytest

from reflexive.research.native_execution_events import read_native_v1_reports


def frames():
    return pd.DataFrame({'last_px':[0.0]}),pd.DataFrame({'last_px':[0.0]})


def call(orders,events):
    class Trader:
        def generate_order_fills_report(self): return orders
        def generate_fills_report(self): return events
    return read_native_v1_reports(Trader())


@pytest.mark.parametrize('which',[0,1])
def test_untrusted_plain_report_copy_cannot_fake_price(which):
    a=list(frames());source=a[which];clean=pd.DataFrame({'last_px':[100.]})
    source.copy=lambda deep=True:pd.DataFrame.copy(clean,deep=deep)
    pair=call(*a)
    assert pair[which]['last_px'].tolist()==[0.0]


@pytest.mark.parametrize('which',[0,1])
def test_untrusted_plain_report_copy_exception_never_runs(which):
    a=list(frames())
    def throwing(*args,**kw):
        raise AssertionError('instance copy override executed')
    a[which].copy=throwing
    pair=call(*a)
    assert pair[which]['last_px'].tolist()==[0.0]


def test_both_valid_plain_reports_and_custody_unchanged():
    orders,events=frames();pair=call(orders,events)
    assert pair[0].equals(orders) and pair[1].equals(events)
    assert pair[0] is not orders and pair[1] is not events


def test_reject_not_plain_report():
    class Spoof(pd.DataFrame):pass
    with pytest.raises(TypeError,match='DataFrames'):
        call(Spoof(frames()[0]),frames()[1])
