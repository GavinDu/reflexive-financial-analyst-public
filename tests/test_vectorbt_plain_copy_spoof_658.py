"""Source-custody check: a literal pandas DataFrame can override instance.copy."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_order_records import (
    validated_vectorbt_order_records as validate,
)
from reflexive.research.vectorbt_order_records import (
    validated_vectorbt_order_schedule as validate_schedule,
)

NATIVE = np.dtype([
    ('id', 'i8'), ('col', 'i8'), ('idx', 'i8'), ('size', 'f8'),
    ('price', 'f8'), ('fees', 'f8'), ('side', 'i8'),
])


def fixtures():
    original = np.zeros(1, dtype=NATIVE)
    original['id'] = 0
    original['col'] = 0
    original['idx'] = 1
    original['size'] = 1.0
    original['price'] = 100.0
    original['fees'] = 0.05
    original['side'] = 0
    good = pd.DataFrame.from_records(original)
    bad = pd.DataFrame.copy(good, deep=True)
    bad.at[0, 'price'] = 0.0  # actual native evidence invalid
    index = pd.date_range('2026-11-16', periods=3, tz='UTC')
    close = pd.DataFrame({'SPY': [100.0, 100.0, 100.0]}, index=index)
    scheduled = pd.DataFrame({'SPY': [np.nan, 0.5, np.nan]}, index=index)
    return good, bad, close, scheduled


def invoke(frame, close, scheduled, direct):
    if direct:
        return validate(frame, n_sessions=3, n_assets=1,
                        observed_close_prices=close, expected_cost_bps=5)
    return validate_schedule(frame, scheduled,
                             source_index=close.index, source_assets=close.columns,
                             observed_close_prices=close, expected_cost_bps=5)


@pytest.mark.parametrize('direct', [True, False])
def test_plain_frame_copy_override_cannot_launder_invalid_real_fill(direct):
    good, bad, close, scheduled = fixtures()
    assert type(bad) is pd.DataFrame
    bad.copy = lambda deep=True: pd.DataFrame.copy(good, deep=deep)
    # A forged per-instance copy must not replace actual 0.0 native price
    # with a fabricated positive fill before strict native economics.
    with pytest.raises(ValueError, match='native order economic receipt invalid'):
        invoke(bad, close, scheduled, direct)


@pytest.mark.parametrize('direct', [True, False])
def test_plain_frame_throwing_instance_copy_must_not_run(direct):
    good, _bad, close, scheduled = fixtures()
    good.copy = lambda deep=True: (_ for _ in ()).throw(
        AssertionError('caller-owned overridden copy method ran'))
    idx, _size, price, fee = invoke(good, close, scheduled, direct)
    assert idx.tolist() == [1]
    assert price.tolist() == [100.0]
    assert fee.tolist() == [0.05]


def test_bad_native_economics_still_denied_without_spoof():
    _, bad, close, scheduled = fixtures()
    with pytest.raises(ValueError, match='native order economic receipt invalid'):
        invoke(bad, close, scheduled, True)


def test_plain_normal_native_scheduling_unaffected():
    good, _, close, scheduled = fixtures()
    idx, *_ = invoke(good, close, scheduled, False)
    assert idx.tolist() == [1]


@pytest.mark.parametrize('direct', [True, False])
def test_plain_source_close_copy_override_cannot_forge_missing_market_price(direct):
    good, _, close, scheduled = fixtures()
    corrupted = pd.DataFrame.copy(close, deep=True)
    corrupted.iloc[1, 0] = float('nan')
    corrupted.copy = lambda deep=True: pd.DataFrame.copy(close, deep=deep)
    with pytest.raises(ValueError, match='observed source close panel invalid'):
        invoke(good, corrupted, scheduled, direct)


def test_plain_schedule_copy_override_cannot_forge_issued_target():
    good, _, close, scheduled = fixtures()
    absent = pd.DataFrame.copy(scheduled, deep=True)
    absent.iloc[1, 0] = np.nan
    absent.copy = lambda deep=True: pd.DataFrame.copy(scheduled, deep=deep)
    with pytest.raises(ValueError, match='unscheduled source intent'):
        invoke(good, close, absent, direct=False)


def test_plain_schedule_and_close_copy_overrides_cannot_throw():
    good, _, close, scheduled = fixtures()
    def exploding_copy(*args, **kwargs):
        raise AssertionError('untrusted instance copy executed')
    close.copy = exploding_copy
    scheduled.copy = exploding_copy
    idx, *_ = invoke(good, close, scheduled, direct=False)
    assert idx.tolist() == [1]
