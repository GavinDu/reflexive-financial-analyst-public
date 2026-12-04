"""#269: refuse reliability laundering in explicitly supplied MVP news events."""
from types import SimpleNamespace

import pandas as pd

import pytest
from test_hidden_mvp_positive_kernel_atomic_263 import record, run


def news(value):
    return SimpleNamespace(published_at=pd.Timestamp('2026-02-05'),
                           headline='Synthetic market research event',
                           event_type='headlines', reliability=value)


@pytest.mark.parametrize('bad', [True, False, '0.5', '1', None,
                                 float('nan'), float('inf'), -float('inf'),
                                 -0.01, 1.01, [], {'value': 0.5}])
def test_bad_news_reliability_refused_before_event_record(monkeypatch, bad):
    raw = []
    with pytest.raises(ValueError, match='invalid explicit news reliability'):
        run(monkeypatch, [record(0, 0., .7), record(1, 2., .9)],
            news_override=[news(bad)], raw_tap=raw)
    assert raw == []


def test_numeric_text_is_not_converted_to_valid_reliability(monkeypatch):
    with pytest.raises(ValueError, match='invalid explicit news reliability'):
        run(monkeypatch, [], news_override=[news('0.8')])


def test_valid_measured_zero_half_one_preserved(monkeypatch):
    raw = []
    supplied = [news(0), news(.5), news(1.0)]
    snapshots = [(e.reliability, e.headline, e.published_at) for e in supplied]
    result = run(monkeypatch, [record(0, 0., .7), record(1, 2., .9)],
                 news_override=supplied, raw_tap=raw)
    assert result['synthetic'] is not None
    assert [r['confidence'] for r in raw] == [0.0, .5, 1.0]
    assert all(type(r['confidence']) is float for r in raw)
    assert snapshots == [(e.reliability, e.headline, e.published_at) for e in supplied]
    assert all(r['source'] == 'newsdb' for r in raw)


def test_missing_reliability_refuses_instead_of_fallback(monkeypatch):
    e = news(0.5)
    del e.reliability
    with pytest.raises(ValueError, match='invalid explicit news reliability'):
        run(monkeypatch, [], news_override=[e])


def test_float_like_untrusted_object_is_never_invoked(monkeypatch):
    class Forged:
        def __float__(self):
            raise AssertionError('untrusted __float__ must never execute')
    with pytest.raises(ValueError, match='invalid explicit news reliability'):
        run(monkeypatch, [], news_override=[news(Forged())])


@pytest.mark.parametrize('bad', ['not a list', (news(.7),), False])
def test_container_must_be_a_bounded_explicit_list(monkeypatch, bad):
    with pytest.raises(ValueError, match='explicit news events must be a bounded list'):
        run(monkeypatch, [], news_override=bad)


def test_news_event_collection_is_bounded(monkeypatch):
    with pytest.raises(ValueError, match='explicit news events must be a bounded list'):
        run(monkeypatch, [], news_override=[news(.75)] * 10001)
