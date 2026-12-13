from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime, timedelta

import pytest

from reflexive.research.hidden.paired_post_decision_labels import (
    validate_paired_post_decision_labels,
)


def iso(day, hour=21):
    return datetime(2026, 11, day, hour, tzinfo=UTC).isoformat()


def label(*, decision=5, entry=6, exit_=13, symbol='GLD'):
    # The exact schema returned by #197's build_post_decision_label.
    begin = datetime(2026, 11, decision, 21, tzinfo=UTC)
    e = datetime(2026, 11, entry, 21, tzinfo=UTC)
    x = datetime(2026, 11, exit_, 21, tzinfo=UTC)
    return {
        'schema': 'rfa/research-post-decision-eod-label/1',
        'instrument': symbol,
        'horizon_elapsed_observed_sessions': 5,
        'decision_source_id': f'{symbol}-src-{decision}',
        'decision_source_session': begin.date().isoformat(),
        'entry_source_id': f'{symbol}-src-{entry}',
        'entry_source_session': e.date().isoformat(),
        'exit_source_id': f'{symbol}-src-{exit_}',
        'exit_source_session': x.date().isoformat(),
        'decision_source_bar_close_at': begin.isoformat(),
        'decision_source_bar_first_available_at': (begin + timedelta(minutes=5)).isoformat(),
        'decision_asof': (begin + timedelta(minutes=6)).isoformat(),
        'entry_observed_at': e.isoformat(),
        'entry_first_available_at': (e + timedelta(minutes=5)).isoformat(),
        'exit_observed_at': x.isoformat(),
        'exit_first_available_at': (x + timedelta(minutes=5)).isoformat(),
        'entry_price': 100.0, 'exit_price': 105.0,
        'gross_price_to_price_return': 105.0 / 100.0 - 1.0,
        'source_calendar_sha256': 'a' * 64,
        'n_used_local_source_receipts': 7,
        'used_local_source_receipts_sha256': 'b' * 64,
        'source_observation_not_executable_fill': True,
        'original_vendor_pit_attested': False,
        'fees_and_slippage_applied': False,
        'broker_execution_allowed': False,
        'promotion_authorized': False,
    }


def pair(rows):
    return validate_paired_post_decision_labels(deepcopy(rows), deepcopy(rows))


def test_exact_source_folds_match_without_mutation_or_execution_authority():
    rows = [label(), label(decision=16, entry=17, exit_=25)]
    original = deepcopy(rows)
    a = pair(rows)
    b = validate_paired_post_decision_labels([rows[1], rows[0]], rows)
    assert a['n_paired_folds'] == 2
    assert a['folds_sha256'] == b['folds_sha256']
    assert rows == original
    assert a['independent_fold_samples_attested'] is False
    assert a['broker_execution_allowed'] is False
    assert a['promotion_authorized'] is False


@pytest.mark.parametrize('field,value', [
    ('entry_source_id', 'other-source'),
    ('decision_source_bar_first_available_at', iso(5, 22)),
    ('entry_source_session', '2026-11-07'),
    ('exit_source_id', 'altered-exit'),
    ('entry_first_available_at', iso(6, 23)),
    ('exit_observed_at', iso(14)),
    ('exit_price', 107.0), ('entry_price', 101.0),
    ('source_calendar_sha256', 'c'*64),
    ('used_local_source_receipts_sha256', 'd'*64),
])
def test_forged_candidate_source_receipt_or_price_refused(field, value):
    a, b = label(), label()
    b[field] = value
    with pytest.raises(ValueError):
        validate_paired_post_decision_labels([a], [b])


def test_missing_or_extra_candidate_folds_cannot_select_profitable_subset():
    a, b = label(), label(decision=16, entry=17, exit_=25)
    with pytest.raises(ValueError, match='unmatched'):
        validate_paired_post_decision_labels([a, b], [a])
    with pytest.raises(ValueError, match='unmatched'):
        validate_paired_post_decision_labels([a], [a, b])


def test_duplicate_same_decision_even_with_different_time_spelling_fails():
    a = label()
    b = deepcopy(a)
    b['decision_asof'] = b['decision_asof'].replace('+00:00', 'Z')
    with pytest.raises(ValueError, match='duplicate'):
        validate_paired_post_decision_labels([a, b], [a, b])


def test_two_overlapping_per_asset_label_windows_not_called_independent():
    a, b = label(), label(decision=10, entry=11, exit_=18)
    r = pair([a, b])
    assert r['n_overlapping_within_instrument_folds'] == 1
    assert r['independent_fold_samples_attested'] is False


@pytest.mark.parametrize('field,value', [
    ('schema', 'other'), ('horizon_elapsed_observed_sessions', 21),
    ('horizon_elapsed_observed_sessions', True),
    ('n_used_local_source_receipts', 6),
    ('n_used_local_source_receipts', True),
    ('entry_price', '100'), ('entry_price', True), ('entry_price', 0),
    ('exit_price', float('nan')), ('gross_price_to_price_return', float('inf')),
    ('gross_price_to_price_return', 0.06),
    ('source_calendar_sha256', 'BAD_HASH'),
    ('decision_source_id', ''),
    ('decision_asof', '2026-11-05T21:06:00'),
    ('entry_observed_at', iso(5)),
    ('original_vendor_pit_attested', True),
    ('source_observation_not_executable_fill', 1),
    ('fees_and_slippage_applied', True),
    ('broker_execution_allowed', True),
    ('promotion_authorized', True),
])
def test_invalid_original_gross_label_denied_before_pairing(field, value):
    bad = label()
    bad[field] = value
    with pytest.raises(ValueError):
        validate_paired_post_decision_labels([bad], [label()])


def test_extra_untrusted_key_rejected_instead_of_ignored():
    a = label()
    a['broker_order_id'] = 'forged'
    with pytest.raises(ValueError, match='exact evidence schema'):
        validate_paired_post_decision_labels([a], [label()])


def test_maximum_batch_bounded_and_no_empty_success_report():
    with pytest.raises(ValueError):
        validate_paired_post_decision_labels([], [])
    with pytest.raises(ValueError):
        validate_paired_post_decision_labels([label()] * 2001, [label()])


def test_same_instant_with_other_offset_spelling_is_not_byte_identical_evidence():
    # Main compares the two arms' labels byte for byte, so a respelled
    # clock is refused rather than normalized.
    a, b = label(), label()
    b['decision_asof'] = b['decision_asof'].replace('+00:00', 'Z')
    with pytest.raises(ValueError, match='evidence differs'):
        validate_paired_post_decision_labels([a], [b])


def test_cross_asset_same_decision_remains_separate_fold():
    rows = [label(), label(symbol='SPY')]
    report = pair(rows)
    assert report['n_paired_folds'] == 2
    assert report['n_overlapping_within_instrument_folds'] == 0


def test_repeated_source_id_across_distinct_session_dates_is_not_new_bar():
    row = label()
    row['exit_source_id'] = row['entry_source_id']
    with pytest.raises(ValueError, match='repeats observed source'):
        pair([row])


def test_negative_gross_loss_is_matched_without_inventing_alpha():
    row = label()
    row['exit_price'] = 90.0
    row['gross_price_to_price_return'] = 90.0 / 100.0 - 1.0
    r = pair([row])
    assert r['matched_local_observation_labels'] is True
    assert r['fees_and_slippage_applied'] is False
    assert r['economic_alpha_verified'] is False
    assert r['broker_execution_allowed'] is False


def test_noncanonical_extra_key_in_candidate_is_denied_even_if_baseline_valid():
    a, b = label(), label()
    b['reported_net_profit'] = 10000000.0
    with pytest.raises(ValueError, match='exact evidence schema'):
        validate_paired_post_decision_labels([a], [b])


def test_one_digit_gross_return_revision_is_not_accepted():
    a, b = label(), label()
    import math
    b['gross_price_to_price_return'] = math.nextafter(b['gross_price_to_price_return'], 1.0)
    with pytest.raises(ValueError, match='gross return|evidence differs'):
        validate_paired_post_decision_labels([a], [b])
