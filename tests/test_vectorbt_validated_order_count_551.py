"""#551: native modeled order count must come from accepted receipt arrays.

The real complete RFA adapter executes against a synthetic Portfolio object.
This is not a genuine installed vectorbt E2E or broker source attestation.
"""
from __future__ import annotations

import sys
from types import ModuleType

import pandas as pd
import pytest

import test_vectorbt_fee_adapter_549 as fixtures


def source_adapter(monkeypatch):
    fake_canonical = ModuleType('reflexive.research.backtest')
    fake_canonical.backtest = lambda *args, **kwargs: {}
    monkeypatch.setitem(sys.modules, 'reflexive.research.backtest', fake_canonical)
    from reflexive.research import vectorbt_engine as adapter
    return adapter


def changes_during_admission(monkeypatch, change):
    adapter = source_adapter(monkeypatch)
    real = adapter.validated_vectorbt_order_records
    observed = []

    def bound_validation(external_source, **kwargs):
        observed.append(len(external_source))
        change(external_source)
        # Actual strict validator executes; only external source rows change.
        return real(external_source, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(adapter, 'validated_vectorbt_order_records', bound_validation)
        result = fixtures.run_stub(patch, fee=0.10)
    assert observed == [1]
    return result


def test_removed_receipt_cannot_leave_phantom_native_order_count(monkeypatch):
    def remove_original(frame):
        frame.drop(index=frame.index[0], inplace=True)
    report = changes_during_admission(monkeypatch, remove_original)
    assert report['stats']['n_orders'] == 0
    assert report['modeled_fee_fraction'].sum() == 0
    assert report['modeled_turnover_fraction'].sum() == 0
    assert report['broker_execution_allowed'] is False


def test_added_receipt_count_matches_validated_fee_and_turnover(monkeypatch):
    def add_order(frame):
        frame.loc[1] = frame.loc[0].copy()
        frame.loc[1, 'id'] = 1
        frame.loc[1, 'idx'] = 2
        # The actual RFA source close on observed session 2 is 102.
        frame.loc[1, 'price'] = 102.0
        frame.loc[1, 'fees'] = 0.102
        for field in ('id', 'col', 'idx', 'side'):
            frame[field] = frame[field].astype('int64')
    report = changes_during_admission(monkeypatch, add_order)
    assert report['stats']['n_orders'] == 2
    assert report['modeled_fee_fraction'].sum() == pytest.approx(0.202 / 10_000)
    assert report['modeled_turnover_fraction'].sum() == pytest.approx(404. / 10_000)


class ExplodingLength(pd.DataFrame):
    def __len__(self):
        raise AssertionError('untrusted subclass __len__ cannot be read')


def test_subclass_length_must_not_throw_before_plain_frame_guard(monkeypatch):
    actual = fixtures.native_receipt
    with monkeypatch.context() as patch:
        patch.setattr(fixtures, 'native_receipt',
                      lambda fees: ExplodingLength(actual(fees)))
        with pytest.raises(ValueError, match='schema invalid'):
            fixtures.run_stub(patch, fee=0.10)


def test_normal_unmodified_native_count_and_fee(monkeypatch):
    result = fixtures.run_stub(monkeypatch, fee=0.10)
    assert result['stats']['n_orders'] == 1
    assert result['modeled_fee_fraction'].iloc[1] == pytest.approx(0.10 / 10_000)
    assert not result['source_truth_attested']


def test_model_authority_flags_never_promoted_by_receipt_count(monkeypatch):
    result = fixtures.run_stub(monkeypatch, fee=0.10)
    assert result['broker_execution_allowed'] is False
    assert result['promotion_authorized'] is False
    assert result['economic_edge_proven'] is False
