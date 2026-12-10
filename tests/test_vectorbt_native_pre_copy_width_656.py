"""Issue #656: untrusted wide native order report MUST be rejected BEFORE copy."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_order_records import (
    validated_vectorbt_order_records as parse,
)
from reflexive.research.vectorbt_order_records import (
    validated_vectorbt_order_schedule as schedule,
)


def wide(ncols=400):
    df = pd.DataFrame(np.zeros((2, ncols), dtype=np.float64))
    def forbidden_copy(*args, **kwargs):
        raise AssertionError('unreviewed wide native input copied before schema admission')
    df.copy = forbidden_copy
    return df


def calls(df):
    index = pd.date_range('2026-01-05T21:00:00Z', periods=3, freq='D')
    assets = pd.Index(['SPY'])
    targets = pd.DataFrame({'SPY': [float('nan'), 0.5, float('nan')]}, index=index)
    return [lambda: parse(df, n_sessions=3, n_assets=1),
            lambda: schedule(df, targets, source_index=index, source_assets=assets)]


@pytest.mark.parametrize('ncols', [0, 8, 400, 1200])
@pytest.mark.parametrize('entrypoint', [0, 1])
def test_bad_width_denied_before_any_source_copy(ncols, entrypoint):
    with pytest.raises(ValueError, match='schema invalid'):
        calls(wide(ncols))[entrypoint]()


def test_strict_plain_dataframe_guard_still_applies():
    class Forged(pd.DataFrame):
        def copy(self,*args,**kwargs):
            raise AssertionError('subclass copied')
    with pytest.raises(ValueError, match='schema invalid'):
        calls(Forged(wide(8)))[0]()
