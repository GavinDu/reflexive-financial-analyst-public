"""#666: reject UTC-date forgery through a source DatetimeIndex subclass.

This is actual source-exact pure Nautilus audit/ledger testing; not installed
NautilusTrader E2E, independently witnessed data, or broker evidence.
"""
import pandas as pd
import pytest

from reflexive.research.native_execution_events import (
    audit_native_execution_panel_clocks,
    model_native_eod_cash_ledger,
)


class ForgedSessions(pd.DatetimeIndex):
    def tz_convert(self, tz):
        # Invalid same-day real source bars masquerade as successive UTC days.
        return pd.date_range('2026-11-16T21:00:00Z', periods=len(self), freq='D')


class ExplodingSessions(pd.DatetimeIndex):
    def tz_convert(self, tz):
        raise AssertionError('untrusted DatetimeIndex.tz_convert executed')


def source(idx):
    return pd.DataFrame({'SPY': [100., 101.]}, index=idx)


def audit(kind, close):
    if kind == 'panel':
        return audit_native_execution_panel_clocks(pd.DataFrame(), close)
    return model_native_eod_cash_ledger(pd.DataFrame(), pd.DataFrame(),
                                        close, starting_cash=1000.)


@pytest.mark.parametrize('kind', ['panel', 'ledger'])
def test_subclass_forged_utc_sessions_cannot_appear_valid(kind):
    actual = pd.DatetimeIndex(['2026-11-16T21:00:00Z',
                               '2026-11-16T22:00:00Z'])
    assert not actual.tz_convert('UTC').normalize().is_unique
    forged = ForgedSessions(actual)
    assert forged.tz_convert('UTC').normalize().is_unique
    with pytest.raises(ValueError, match='source panel invalid|plain DatetimeIndex|source clock'):
        audit(kind, source(forged))


@pytest.mark.parametrize('kind', ['panel', 'ledger'])
def test_subclass_method_cannot_be_invoked(kind):
    clean = pd.DatetimeIndex(['2026-11-16T21:00:00Z',
                              '2026-11-17T21:00:00Z'])
    with pytest.raises(ValueError, match='source panel invalid|plain DatetimeIndex|source clock'):
        audit(kind, source(ExplodingSessions(clean)))


@pytest.mark.parametrize('kind', ['panel', 'ledger'])
def test_real_duplicate_utc_sessions_still_rejected(kind):
    actual = pd.DatetimeIndex(['2026-11-16T21:00:00Z',
                               '2026-11-16T22:00:00Z'])
    with pytest.raises(ValueError, match='source EOD|source clock'):
        audit(kind, source(actual))


@pytest.mark.parametrize('kind', ['panel', 'ledger'])
def test_valid_plain_source_is_model_only(kind):
    clean = pd.DatetimeIndex(['2026-11-16T21:00:00Z',
                              '2026-11-17T21:00:00Z'])
    result = audit(kind, source(clean))
    if kind == 'panel':
        assert result == {}
    else:
        assert result['status'] == 'MODEL_ONLY_EOD_CASH_LEDGER'
        assert result['broker_execution_allowed'] is False
        assert result['research_eod_cash'].eq(1000.).all()
