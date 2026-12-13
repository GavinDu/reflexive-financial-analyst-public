"""#304: OOS summaries must reconcile their recorded component scores."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.walkforward import summarize_walk_forward


def rows(n=8):
    dt = pd.bdate_range('2025-01-02', periods=n, tz='UTC')
    cond = np.array([-1.0 + 0.1*i for i in range(n)], dtype=float)
    uncond = cond - 0.04
    return pd.DataFrame({
        'date': dt,
        'll_cond': np.round(cond, 4),
        'll_uncond': np.round(uncond, 4),
        'll_gain': np.full(n, 0.04),
        'n_events': np.full(n, 12, dtype=int),
        'ess': np.full(n, 8.5),
        'cum_ll_gain': np.round(np.cumsum(np.full(n, .04)), 4),
    })


def test_reconciled_scored_cohort_remains_research_only():
    result = summarize_walk_forward(rows())
    assert result['n_folds'] == 8
    assert result['score_components_reconciled'] is True
    assert result['performance_verdict'] == 'INCONCLUSIVE'
    assert not result['promotion_authorized']
    assert result['mean_ll_gain'] == pytest.approx(0.04)


def test_altered_log_gain_cannot_invent_positive_model_pattern():
    df = rows()
    df.loc[df.index[-1], 'll_gain'] = 99.0
    with pytest.raises(ValueError, match='reconcile'):
        summarize_walk_forward(df)


def test_forged_cumulative_gain_is_rejected():
    df = rows()
    df.loc[df.index[-1], 'cum_ll_gain'] += 3.5
    with pytest.raises(ValueError, match='cumulative'):
        summarize_walk_forward(df)


@pytest.mark.parametrize('column,bad', [
    ('ll_cond', float('nan')),
    ('ll_uncond', float('inf')),
    ('ess', float('nan')),
    ('ess', 0.0),
    ('n_events', 0),
    ('n_events', -1),
])
def test_invalid_source_score_or_support_is_denied(column, bad):
    df = rows()
    df.loc[0, column] = bad
    with pytest.raises(ValueError, match='source score|event support'):
        summarize_walk_forward(df)


def test_fractional_event_count_and_nonfinite_ess_are_denied():
    df = rows()
    df['n_events'] = df['n_events'].astype(float)
    df.loc[0, 'n_events'] = 2.5
    with pytest.raises(ValueError, match='event support'):
        summarize_walk_forward(df)
    df = rows()
    df.loc[0, 'ess'] = float('inf')
    with pytest.raises(ValueError, match='event support'):
        summarize_walk_forward(df)


def test_effective_density_support_may_exceed_event_count_after_window_spread():
    df = rows()
    df.loc[0, 'ess'] = 22.0  # one analog can span multiple forward-return labels
    assert summarize_walk_forward(df)['score_components_reconciled'] is True


def test_structural_empty_scorer_frame_is_still_inconclusive():
    df = rows().iloc[:0].copy()
    result = summarize_walk_forward(df)
    assert result['n_folds'] == 0
    assert result['verdict'] == 'INCONCLUSIVE (no OOS folds)'
    assert result['score_components_reconciled'] is False


def test_legacy_minimal_date_gain_series_cannot_claim_positive_pattern():
    df = rows()[['date', 'll_gain']].copy()
    result = summarize_walk_forward(df)
    assert result['n_folds'] == 8
    assert result['score_components_reconciled'] is False
    assert result['verdict'] == 'INCONCLUSIVE (unreconciled score components)'
    assert result['promotion_authorized'] is False


def test_partially_supplied_component_columns_do_not_bypass_reconciliation():
    df = rows().drop(columns=['ess'])
    with pytest.raises(ValueError, match='complete score components'):
        summarize_walk_forward(df)


def test_four_decimal_rounding_does_not_false_reject_valid_scores():
    df = rows(1)
    df.loc[0, 'll_cond'] = -1.1001
    df.loc[0, 'll_uncond'] = -1.1500
    df.loc[0, 'll_gain'] = 0.0498  # up to 0.0001 rounding drift allowed
    df.loc[0, 'cum_ll_gain'] = 0.0498
    result = summarize_walk_forward(df)
    assert result['score_components_reconciled'] is True
