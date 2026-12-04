"""Content-addressed LOCAL typed research fold evidence, never a PIT signature.

The declared commit and lock hashes are unverified assertions from the caller;
this is NOT durable append-only custody, a broker statement, deterministic full
backtest replay, independent human review, or a source first-known receipt.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import re

import numpy as np
import pandas as pd

_SCHEMA = 'rfa/typed-frozen-walkforward-local-fold-seal/v1'
_CAR = 'rfa/event-response/arithmetic-residual-car/v1'
_RAW = 'rfa/event-response/raw-price-geometric-h5-decision-exclusive/v1'
_HEX40 = re.compile(r'[0-9a-f]{40}\Z')
_HEX64 = re.compile(r'[0-9a-f]{64}\Z')
_REQUIRED_SCORE = ('date', 'll_cond', 'll_uncond', 'll_gain', 'n_events', 'ess')
_TERMINAL_FOLD_STATUSES = frozenset({
    'scored', 'insufficient_history', 'frozen_factor_inconclusive',
    'typed_factor_source_inconclusive', 'typed_joint_source_inconclusive',
    'insufficient_mature_events', 'synthetic_analog_inconclusive',
    'typed_raw_price_source_inconclusive', 'insufficient_density_support',
    'kde_fit_inconclusive', 'realized_label_unavailable',
    'kde_density_inconclusive',
})


def _canonical(obj: object) -> bytes:
    """Refuse non-JSON/future/coercive data rather than lossy stringifying."""
    try:
        # allow_nan=False ensures no malformed NaN/Infinity manifest payload.
        encoded = json.dumps(obj, sort_keys=True, ensure_ascii=False,
                             allow_nan=False, separators=(',', ':'))
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError('fold seal requires canonical finite JSON evidence') from exc
    return encoded.encode('utf-8')


def _validated_source(source: pd.DataFrame) -> tuple[pd.DatetimeIndex, bytes]:
    if (not isinstance(source, pd.DataFrame) or source.empty
            or not isinstance(source.index, pd.DatetimeIndex)
            or source.index.tz is None or source.index.hasnans
            or not source.index.is_unique or not source.index.is_monotonic_increasing
            or not source.index.tz_convert('UTC').normalize().is_unique
            or not source.columns.is_unique
            or not 1 <= len(source.columns) <= 256
            or len(source) * len(source.columns) > 1000000
            or any(type(c) is not str or not c.strip() for c in source.columns)
            or any(getattr(t, 'kind', '') not in 'iuf' for t in source.dtypes)):
        raise ValueError('fold seal requires ordered aware finite EOD raw price source')
    values = source.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or not (values > 0).all():
        raise ValueError('fold seal requires complete finite positive raw price source')
    # Include source metadata, exact UTC nanosecond instants AND value bytes.
    # Float64 is always little-endian to make hashes reproducible by CPU.
    ns = source.index.tz_convert('UTC').asi8.tolist()
    header = _canonical({'index_utc_ns': ns, 'assets': list(source.columns),
                         'shape': list(values.shape), 'float_bytes': 'f64-le'})
    binary = np.asarray(values, dtype='<f8', order='C').tobytes(order='C')
    return source.index, len(header).to_bytes(8, 'big') + header + binary


def _source_sha(source: pd.DataFrame) -> str:
    _, content = _validated_source(source)
    return sha256(content).hexdigest()


def _validate_config(config: dict) -> dict:
    if (type(config) is not dict or not config
            or type(config.get('n_factors')) is not int
            or not 1 <= config['n_factors'] <= 256
            or config.get('event_response_family') != 'typed_car_h5'
            or config.get('factor_basis') != 'train_frozen'
            or type(config.get('horizon')) is not int or config['horizon'] != 5
            or type(config.get('target')) is not str or not config['target'].strip()):
        raise ValueError('fold seal requires typed frozen 5-session experiment configuration')
    # Strongly forbid caller-supplied claimed rights from experiment config.
    if {'broker_execution_allowed', 'source_first_known_attested',
            'promotion_authorized', 'paper_trading_allowed'} & set(config):
        raise ValueError('fold seal config must not include unverified authorization')
    # Roundtrip creates a defensive copy and refuses unsupported mutable types.
    return json.loads(_canonical(config))


def _parse_fold_clock(value: object, source_idx: pd.DatetimeIndex, *, label: str) -> pd.Timestamp:
    if type(value) is not str:
        raise ValueError('fold seal requires literal aware ' + label)
    try:
        instant = pd.Timestamp(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError('fold seal has malformed ' + label) from exc
    if pd.isna(instant) or instant.tz is None or source_idx.get_indexer([instant])[0] < 0:
        raise ValueError('fold seal ' + label + ' must be observed aware source instant')
    return instant


def _validate_audit(fold_audit: list[dict], source: pd.DataFrame, config: dict) -> tuple[list[dict], list[pd.Timestamp], list[str]]:
    if (type(fold_audit) is not list or not 1 <= len(fold_audit) <= 10000
            or any(type(rec) is not dict for rec in fold_audit)):
        raise ValueError('fold seal requires bounded complete list of scheduled fold evidence')
    index = source.index
    source_dates: list[pd.Timestamp] = []
    statuses: list[str] = []
    cloned = json.loads(_canonical(fold_audit))
    for rec in cloned:
        decision = _parse_fold_clock(rec.get('decision_date'), index, label='decision')
        if source_dates and decision <= source_dates[-1]:
            raise ValueError('fold seal decision clocks must be unique increasing')
        if (rec.get('event_response_family') != 'typed_car_h5'
                or rec.get('factor_basis') != 'train_frozen'
                or rec.get('event_response_schema') != _CAR
                or rec.get('density_label_schema') != _RAW
                or rec.get('original_source_first_known_attested') is not False
                or rec.get('broker_execution_allowed') is not False
                or rec.get('promotion_authorized') is not False):
            raise ValueError('fold seal refuses mixed CAR/price units or authority')
        status = rec.get('status')
        if type(status) is not str or status not in _TERMINAL_FOLD_STATUSES:
            raise ValueError('fold seal requires recognized terminal scheduled fold status')
        for key in ('eligible_events', 'conditional_samples', 'baseline_samples'):
            if type(rec.get(key)) is not int or rec[key] < 0:
                raise ValueError('fold seal requires nonnegative literal event/sample count')
        if status == 'scored':
            training_sha = rec.get('fold_training_sha256')
            if type(training_sha) is not str or not _HEX64.fullmatch(training_sha):
                raise ValueError('fold seal requires real recorded frozen-PCA training digest')
            if (rec.get('conditional_source_schema') != _RAW
                    or rec.get('baseline_source_schema') != _RAW
                    or rec.get('density_support_status') != 'MODELED_SOURCE_SUPPORT_ONLY'
                    or rec['eligible_events'] < 2
                    or rec['conditional_samples'] < 30
                    or rec['baseline_samples'] < 100
                    or rec.get('fold_basis_comparable_across_folds') is not False):
                raise ValueError('fold seal refuses unsupported or mixed scored fold')
            beta_start = _parse_fold_clock(rec.get('beta_ready_source_start'), index, label='beta ready')
            fit_end = _parse_fold_clock(rec.get('fold_train_end'), index, label='train end')
            held_start = _parse_fold_clock(rec.get('fold_heldout_start'), index, label='heldout start')
            held_end = _parse_fold_clock(rec.get('fold_heldout_end'), index, label='heldout end')
            if not beta_start < fit_end < held_start <= held_end == decision:
                raise ValueError('fold seal frozen training or beta-ready chronology invalid')
            if rec.get('fold_factor_columns') != [f'LF{i}' for i in range(1, config.get('n_factors', 0)+1)]:
                raise ValueError('fold seal factor model columns differ from recorded configuration')
            if rec.get('fold_model_assets') != [c for c in source.columns if c != '^VIX']:
                raise ValueError('fold seal frozen universe differs from source assets')
        # This can attest only local source bytes, not original market availability.
        rec['decision_source_prefix_sha256'] = _source_sha(source.loc[:decision])
        source_dates.append(decision)
        statuses.append(status)
    return cloned, source_dates, statuses


def _validate_scores(scored: pd.DataFrame, audit: list[dict], clocks: list[pd.Timestamp],
                     statuses: list[str], source: pd.DataFrame, config: dict) -> list[dict]:
    if (not isinstance(scored, pd.DataFrame)
            or not set(_REQUIRED_SCORE).issubset(scored.columns)
            or not scored.columns.is_unique
            or not pd.api.types.is_datetime64_any_dtype(scored['date'])
            or len(scored) > len(clocks)
            or set(scored.columns) - set(_REQUIRED_SCORE) - {'cum_ll_gain'}):
        raise ValueError('fold seal requires source-dated score table')
    if any(getattr(scored[k].dtype, 'kind', '') not in 'iuf'
           for k in ('ll_cond', 'll_uncond', 'll_gain', 'ess')):
        raise ValueError('fold seal requires numeric score components')
    if getattr(scored['n_events'].dtype, 'kind', '') not in 'iu':
        raise ValueError('fold seal requires literal integer event count')
    if any(not np.isfinite(scored[k].to_numpy(dtype=float)).all()
           for k in ('ll_cond', 'll_uncond', 'll_gain', 'ess')):
        raise ValueError('fold seal refuses missing or nonfinite score')
    if len(scored):
        if ('cum_ll_gain' not in scored.columns
                or getattr(scored['cum_ll_gain'].dtype, 'kind', '') not in 'iuf'
                or not np.isfinite(scored['cum_ll_gain'].to_numpy(dtype=float)).all()
                or not np.allclose(
                    scored['cum_ll_gain'].to_numpy(dtype=float),
                    np.round(np.cumsum(scored['ll_gain'].to_numpy(dtype=float)), 4),
                    rtol=0, atol=0.00005)):
            raise ValueError('fold seal cumulative log gain contradicts event score stream')
    dates = pd.DatetimeIndex(scored['date'])
    if (dates.hasnans or dates.tz is None or not dates.is_unique
            or not dates.is_monotonic_increasing):
        raise ValueError('fold seal scored dates must be unique ordered aware')
    scored_audit = [r for r, status in zip(audit, statuses) if status == 'scored']
    if len(scored_audit) != len(scored):
        raise ValueError('fold seal scored rows do not match all scored audit folds')
    result=[]
    for i,(date, rec) in enumerate(zip(dates,scored_audit)):
        if date != pd.Timestamp(rec['decision_date']):
            raise ValueError('fold seal scored decision date differs from audit')
        row=scored.iloc[i]
        cond,base,gain=float(row['ll_cond']),float(row['ll_uncond']),float(row['ll_gain'])
        if (abs((cond-base)-gain)>0.00011
                or int(row['n_events'])!=rec['eligible_events']
                or not (float(row['ess'])>0)):
            raise ValueError('fold seal score/ESS/event count contradicts original audit')
        pos=source.index.get_indexer([date])[0]
        if pos < 0 or pos+5 >= len(source):
            raise ValueError('fold seal scored future price H5 exit not observed')
        target_px = source[config['target']].to_numpy(dtype=float)
        gross = target_px[pos+5]/target_px[pos]
        if not np.isfinite(gross) or gross <= 0:
            raise ValueError('fold seal OOS raw-price H5 label invalid')
        realized = float(gross - 1.0)
        if not np.isfinite(realized) or realized <= -1:
            raise ValueError('fold seal raw-price OOS label overflow or underflow')
        result.append({'decision_date':date.isoformat(), 'll_cond':cond,
                       'll_uncond':base, 'll_gain':gain,
                       'ess':float(row['ess']),'n_events':int(row['n_events']),
                       'realized_raw_price_h5': realized,
                       'realized_price_exit':source.index[pos+5].isoformat()})
    return result


@dataclass(frozen=True, slots=True, init=False)
class TypedFoldAuditSeal:
    schema: str
    local_source_sha256: str
    content_sha256: str
    source_rows: int
    scheduled_folds: int
    scored_folds: int
    _payload_bytes: bytes

    @property
    def evidence_copy(self) -> dict:
        """Never expose or rewrite the canonical frozen local evidence bytes."""
        return json.loads(self._payload_bytes)

    @property
    def original_source_first_known_attested(self) -> bool:
        return False

    @property
    def broker_execution_allowed(self) -> bool:
        return False

    @property
    def promotion_authorized(self) -> bool:
        return False


def seal_typed_walkforward_research_run(
    source_close: pd.DataFrame, fold_audit: list[dict], scored: pd.DataFrame,
    *, declared_code_sha: str, declared_dependency_sha: str,
    experiment_config: dict,
) -> TypedFoldAuditSeal:
    """Seal exact local bytes and fold claims; never attest their truth/vendor.

    This is a deterministic content-equality record; no authoritative key,
    receipt, append-only storage, source provenance or independent replay.
    """
    if (type(declared_code_sha) is not str or not _HEX40.fullmatch(declared_code_sha)
            or type(declared_dependency_sha) is not str
            or not _HEX64.fullmatch(declared_dependency_sha)):
        raise ValueError('fold seal requires literal declared code and dependency hashes')
    cfg = _validate_config(experiment_config)
    index, _ = _validated_source(source_close)
    if cfg.get('target') not in source_close.columns:
        raise ValueError('fold seal target absent from source asset universe')
    audit, clocks, statuses = _validate_audit(fold_audit, source_close, cfg)
    score = _validate_scores(scored, audit, clocks, statuses, source_close, cfg)
    payload = {
        'schema':_SCHEMA, 'declared_code_sha':declared_code_sha,
        'declared_dependency_sha':declared_dependency_sha,
        'experiment_config':cfg, 'local_source_sha256':_source_sha(source_close),
        'source_rows':len(index), 'source_assets':list(source_close.columns),
        'fold_audit':audit, 'scored':score,
        'original_source_first_known_attested':False,
        'broker_execution_allowed':False, 'promotion_authorized':False,
    }
    encoded = _canonical(payload)
    result = object.__new__(TypedFoldAuditSeal)
    for name,value in (('schema',_SCHEMA),('local_source_sha256',payload['local_source_sha256']),
                       ('content_sha256',sha256(encoded).hexdigest()),
                       ('source_rows',len(index)),('scheduled_folds',len(audit)),
                       ('scored_folds',len(score)),('_payload_bytes',encoded)):
        object.__setattr__(result,name,value)
    return result


def verify_typed_walkforward_research_run(
    sealed: TypedFoldAuditSeal, source_close: pd.DataFrame,
    fold_audit: list[dict], scored: pd.DataFrame, *,
    declared_code_sha: str, declared_dependency_sha: str,
    experiment_config: dict,
) -> bool:
    """Fail closed if ANY supplied local source/evidence/meta bytes differ."""
    if type(sealed) is not TypedFoldAuditSeal:
        raise ValueError('fold seal verification requires a typed original seal')
    fresh = seal_typed_walkforward_research_run(
        source_close, fold_audit, scored, declared_code_sha=declared_code_sha,
        declared_dependency_sha=declared_dependency_sha,
        experiment_config=experiment_config)
    if (fresh.content_sha256 != sealed.content_sha256
            or fresh.local_source_sha256 != sealed.local_source_sha256
            or sha256(sealed._payload_bytes).hexdigest() != sealed.content_sha256
            or sealed.schema != _SCHEMA
            or sealed.source_rows != fresh.source_rows
            or sealed.scheduled_folds != fresh.scheduled_folds
            or sealed.scored_folds != fresh.scored_folds
            or sealed._payload_bytes != fresh._payload_bytes):
        raise ValueError('fold seal evidence mismatch: source, audit or model revision changed')
    return True
