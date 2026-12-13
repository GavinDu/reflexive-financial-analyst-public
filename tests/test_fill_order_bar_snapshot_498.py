"""#498 modeled fill must pin mutable source order and bar dictionaries once."""
from copy import deepcopy

import pytest

import reflexive.research.paper_fills as fills
from reflexive.research.paper_fills import FillAssumptions, simulate_limit_fill


def order(**kwargs):
    return {'symbol': 'SPY', 'side': 'BUY', 'quantity': 99.0, 'limit_price': 105.0,
                'lot_size': 1, 'submitted_at': '2026-11-19T14:00:00+00:00',
                'commission_bps': 25.0} | kwargs


def bar(**kwargs):
    return {'symbol': 'SPY', 'start_at': '2026-11-19T14:01:00+00:00',
                'end_at': '2026-11-19T14:02:00+00:00',
                'quote_asof': '2026-11-19T14:00:59+00:00', 'halted': False,
                'bid': 99.9, 'ask': 100.1, 'volume': 10000.0, 'volatility': .01} | kwargs


def run(t, b):
    result=simulate_limit_fill(t, b, assumptions=FillAssumptions(),
                    evaluated_at='2026-11-19T14:03:00+00:00')
    for key in ('broker_execution_allowed','promotion_authorized',
                'native_nautilus_subfill_stream_attested',
                'original_broker_fill_attested'):
        assert result[key] is False
    return result


@pytest.mark.parametrize('which,field,forged', [
    ('bar','bid',98.0),
    ('bar','ask',101.5),
    ('bar','volume',50.0),
    ('bar','volatility',0.5),
    ('bar','halted',True),
    ('bar','ask',90.0),
    ('order','commission_bps',0.0),
    ('order','commission_bps',100.0),
    ('order','lot_size',2),
])
def test_after_clock_interleaving_cannot_change_sealed_model_inputs(monkeypatch,which,field,forged):
    expected=run(order(),bar())
    t,b=order(),bar()
    baseline_order,baseline_bar=deepcopy(t),deepcopy(b)
    original=fills._utc
    intercepted=[]
    def race(clock):
        dt=original(clock)
        if clock=='2026-11-19T14:00:59+00:00' and not intercepted:
            intercepted.append(True)
            (b if which=='bar' else t)[field]=forged
        return dt
    monkeypatch.setattr(fills,'_utc',race)
    result=run(t,b)
    assert intercepted==[True]
    assert result == expected
    assert baseline_order==order() and baseline_bar==bar()


def test_changed_order_or_bar_before_entry_remains_visible_model_input():
    baseline=run(order(),bar())
    modified=run(order(commission_bps=100),bar())
    assert modified['commission']>baseline['commission']
    assert modified['fill_price']==baseline['fill_price']
    amended=run(order(),bar(bid=99.0,ask=99.1))
    assert amended['fill_price']<baseline['fill_price']


def test_exact_plain_dicts_are_accepted_as_model_input():
    r=run(order(),bar())
    assert r['status']=='paper_simulated_full'
    assert r['filled_quantity']==99.0


class RewritingOrder(dict):
    def __getitem__(self, key):
        if key=='commission_bps':
            return -100.0
        return super().__getitem__(key)


class RewritingBar(dict):
    def get(self,key,default=None):
        if key=='symbol':
            return 'SPY'
        return super().get(key,default)


@pytest.mark.parametrize('alter', ['order','bar'])
def test_dict_subclass_custom_method_cannot_make_unstable_model_sources(alter):
    t,b=order(),bar()
    if alter=='order':
        t=RewritingOrder(t)
    else:
        b=RewritingBar(b)
    result=run(t,b)
    assert result['status']=='blocked'
    assert result['reason_code']=='missing_or_invalid_paper_fill_inputs'
    assert result['commission']==0


def test_after_return_caller_changes_do_not_edit_finished_report():
    t,b=order(),bar()
    output=run(t,b)
    prior=deepcopy(output)
    t['commission_bps']=-100
    b['ask']=110
    assert output==prior
