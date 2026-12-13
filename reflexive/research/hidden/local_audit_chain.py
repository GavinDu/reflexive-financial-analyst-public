"""Bounded, locally append-only chain of typed research-fold seal digests.

The file stores NO raw prices, holdings, orders, secrets or original evidence.
Its SHA256 chain detects accidental/tampered bytes given an independently held
head; it is NOT WORM, HMAC, authentic original vendor PIT or broker custody.
Linux flock/O_NOFOLLOW + fsync limit concurrent/partial local writes only.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import stat
from dataclasses import dataclass
from hashlib import sha256

from .fold_audit_seal import (
    _HEX40,
    _HEX64,
    TypedFoldAuditSeal,
    _canonical,
)
from .fold_audit_seal import (
    _SCHEMA as _FOLD_SCHEMA,
)

_SCHEMA = 'rfa/local-typed-fold-seal-sha256-chain/v1'
_START = '0' * 64
_RUN_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,95}\Z')
_LIMIT_BYTES = 32_000_000
_LIMIT_RECORDS = 10000
_LIMIT_LINE_BYTES = 8192
_KEYS = frozenset({
    'schema', 'sequence', 'run_id', 'sealed_content_sha256', 'source_sha256',
    'declared_code_sha', 'declared_dependency_sha', 'scheduled_folds',
    'scored_folds', 'previous_record_sha256', 'record_sha256',
})


def _valid_sha(value: object, *, code: bool = False) -> bool:
    return type(value) is str and bool((_HEX40 if code else _HEX64).fullmatch(value))


def _validated_seal(sealed: object) -> dict:
    if type(sealed) is not TypedFoldAuditSeal:
        raise ValueError('local audit chain requires a typed original fold seal')
    if (sealed.schema != _FOLD_SCHEMA
            or not _valid_sha(sealed.content_sha256)
            or sha256(sealed._payload_bytes).hexdigest() != sealed.content_sha256):
        raise ValueError('local audit chain source seal is corrupted')
    payload = sealed.evidence_copy
    if (payload.get('schema') != _FOLD_SCHEMA
            or payload.get('original_source_first_known_attested') is not False
            or payload.get('broker_execution_allowed') is not False
            or payload.get('promotion_authorized') is not False
            or payload.get('local_source_sha256') != sealed.local_source_sha256
            or payload.get('source_rows') != sealed.source_rows
            or len(payload.get('fold_audit', [])) != sealed.scheduled_folds
            or len(payload.get('scored', [])) != sealed.scored_folds
            or not _valid_sha(sealed.local_source_sha256)
            or not _valid_sha(payload.get('declared_code_sha'), code=True)
            or not _valid_sha(payload.get('declared_dependency_sha'))
            or type(sealed.scheduled_folds) is not int
            or type(sealed.scored_folds) is not int
            or not 1 <= sealed.scheduled_folds <= _LIMIT_RECORDS
            or not 0 <= sealed.scored_folds <= sealed.scheduled_folds):
        raise ValueError('local audit chain source seal metadata inconsistent or unauthorized')
    return payload


def _pairs_unique(pairs: list[tuple[str, object]]) -> dict:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError('local audit chain forbids duplicate JSON keys')
        obj[key] = value
    return obj


def _invalid_constant(value: str) -> None:
    raise ValueError('local audit chain forbids JSON nonfinite constants')


def _parse_chain(blob: bytes) -> list[dict]:
    if not blob or not blob.endswith(b'\n') or len(blob) > _LIMIT_BYTES:
        raise ValueError('local audit chain is missing, truncated or oversized')
    rows = blob.splitlines(keepends=True)
    if not 1 <= len(rows) <= _LIMIT_RECORDS:
        raise ValueError('local audit chain record count out of bounds')
    prior = _START
    ids = set()
    records=[]
    for i, line in enumerate(rows):
        if len(line) > _LIMIT_LINE_BYTES or not line.endswith(b'\n'):
            raise ValueError('local audit chain has oversized or incomplete JSONL record')
        try:
            record = json.loads(line[:-1].decode('utf-8'),
                                object_pairs_hook=_pairs_unique,
                                parse_constant=_invalid_constant)
        except (ValueError, TypeError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError('local audit chain has corrupted JSONL source') from exc
        if type(record) is not dict or set(record) != _KEYS:
            raise ValueError('local audit chain includes unknown/unauthorized record fields')
        if line != _canonical(record)+b'\n':
            raise ValueError('local audit chain record is not canonical bytes')
        if (record['schema'] != _SCHEMA
                or type(record['sequence']) is not int or record['sequence'] != i
                or type(record['run_id']) is not str
                or _RUN_ID.fullmatch(record['run_id']) is None
                or record['run_id'] in ids
                or not _valid_sha(record['sealed_content_sha256'])
                or not _valid_sha(record['source_sha256'])
                or not _valid_sha(record['declared_code_sha'],code=True)
                or not _valid_sha(record['declared_dependency_sha'])
                or not _valid_sha(record['previous_record_sha256'])
                or not _valid_sha(record['record_sha256'])
                or record['previous_record_sha256'] != prior
                or type(record['scheduled_folds']) is not int
                or type(record['scored_folds']) is not int
                or not 1 <= record['scheduled_folds'] <= _LIMIT_RECORDS
                or not 0 <= record['scored_folds'] <= record['scheduled_folds']):
            raise ValueError('local audit chain has invalid identity, sequence, digest or source metadata')
        expect = sha256(_canonical({k:v for k,v in record.items()
                                    if k != 'record_sha256'})).hexdigest()
        if record['record_sha256'] != expect:
            raise ValueError('local audit chain has mismatched record SHA256')
        prior = record['record_sha256']
        ids.add(record['run_id'])
        records.append(record)
    return records


def _file(path: os.PathLike[str] | str, *, append: bool) -> tuple[int, bool]:
    if not isinstance(path, (str, os.PathLike)) or not os.fspath(path):
        raise ValueError('local audit chain requires a literal filesystem path')
    candidate = os.fspath(path)
    if type(candidate) is not str or '\x00' in candidate:
        raise ValueError('local audit chain path must be literal text')
    flags = os.O_CLOEXEC | os.O_NOFOLLOW
    created = False
    if append:
        try:
            fd = os.open(candidate, flags | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_EXCL, 0o600)
            created = True
        except FileExistsError:
            fd = os.open(candidate, flags | os.O_RDWR | os.O_APPEND)
    else:
        fd = os.open(candidate, flags | os.O_RDONLY)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1 or info.st_uid != os.getuid()
                or (stat.S_IMODE(info.st_mode) & 0o077)
                or info.st_size > _LIMIT_BYTES):
            raise ValueError('local audit chain requires single-owner private regular file')
    except BaseException:
        os.close(fd)
        raise
    return fd, created


def _read_locked(fd: int) -> bytes:
    os.lseek(fd, 0, os.SEEK_SET)
    data = bytearray()
    while True:
        chunk=os.read(fd,65536)
        if not chunk:
            return bytes(data)
        data.extend(chunk)
        if len(data)>_LIMIT_BYTES:
            raise ValueError('local audit chain log too large')


@dataclass(frozen=True, slots=True)
class LocalAuditChainSnapshot:
    schema: str
    chain_head_sha256: str
    accepted_run_count: int
    most_recent_run_id: str
    model_only: bool = True
    original_source_first_known_attested: bool = False
    broker_execution_allowed: bool = False
    promotion_authorized: bool = False

    def __post_init__(self) -> None:
        if (self.schema != _SCHEMA or not _valid_sha(self.chain_head_sha256)
                or type(self.accepted_run_count) is not int
                or not 1 <= self.accepted_run_count <= _LIMIT_RECORDS
                or type(self.most_recent_run_id) is not str
                or _RUN_ID.fullmatch(self.most_recent_run_id) is None
                or self.model_only is not True
                or self.original_source_first_known_attested is not False
                or self.broker_execution_allowed is not False
                or self.promotion_authorized is not False):
            raise ValueError('forged local audit log count, source or capital authority')


def _snapshot(rows: list[dict]) -> LocalAuditChainSnapshot:
    last=rows[-1]
    return LocalAuditChainSnapshot(_SCHEMA,last['record_sha256'],len(rows),last['run_id'])


def verify_local_audit_chain(
    path: os.PathLike[str] | str, *, expected_chain_head: str | None = None,
) -> LocalAuditChainSnapshot:
    """Verify every local link; optional externally held head detects truncation.

    If no trusted head is supplied, a hostile actor could regenerate all
    hashes. This verifier is NOT a signature or immutable storage system.
    """
    if expected_chain_head is not None and not _valid_sha(expected_chain_head):
        raise ValueError('local audit chain expected head must be literal SHA256')
    fd, _ = _file(path, append=False)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH)
        rows=_parse_chain(_read_locked(fd))
        snapshot=_snapshot(rows)
        if expected_chain_head is not None and snapshot.chain_head_sha256 != expected_chain_head:
            raise ValueError('local audit chain differs from independently held head')
        return snapshot
    finally:
        os.close(fd)


def append_sealed_typed_run(
    path: os.PathLike[str] | str, run_id: str, sealed: TypedFoldAuditSeal,
    *, expected_previous_head: str | None = None,
) -> LocalAuditChainSnapshot:
    """Exclusive-lock idempotent local SHA chain append, never a broker action.

    A crash during writing leaves an invalid incomplete tail and future
    appends fail closed rather than rewriting or silently repairing history.
    """
    if type(run_id) is not str or _RUN_ID.fullmatch(run_id) is None:
        raise ValueError('local audit chain requires bounded literal run identity')
    if expected_previous_head is not None and not _valid_sha(expected_previous_head):
        raise ValueError('local audit chain expected prior head must be literal SHA256')
    payload = _validated_seal(sealed)
    fd, created = _file(path, append=True)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        data = _read_locked(fd)
        if not data and not created:
            # Once a path exists, zero bytes may mean a malicious/corrupt
            # truncate. Never silently start a new chain at the genesis.
            raise ValueError('existing local audit chain truncated to empty')
        rows = _parse_chain(data) if data else []
        old_head = rows[-1]['record_sha256'] if rows else _START
        if expected_previous_head is not None and old_head != expected_previous_head:
            raise ValueError('local audit chain stale expected previous head')
        current = {
            'schema':_SCHEMA,'sequence':len(rows),'run_id':run_id,
            'sealed_content_sha256':sealed.content_sha256,
            'source_sha256':sealed.local_source_sha256,
            'declared_code_sha':payload['declared_code_sha'],
            'declared_dependency_sha':payload['declared_dependency_sha'],
            'scheduled_folds':sealed.scheduled_folds,
            'scored_folds':sealed.scored_folds,
            'previous_record_sha256':old_head,
        }
        for row in rows:
            if row['run_id'] == run_id:
                if all(row[key] == value for key,value in current.items()
                       if key not in ('sequence','previous_record_sha256')):
                    return _snapshot(rows)  # exact retry, no second append
                raise ValueError('local audit chain conflicting duplicate run identity')
        if len(rows) >= _LIMIT_RECORDS:
            raise ValueError('local audit chain record budget exhausted')
        current['record_sha256']=sha256(_canonical(current)).hexdigest()
        line=_canonical(current)+b'\n'
        if len(line) > _LIMIT_LINE_BYTES or len(data)+len(line) > _LIMIT_BYTES:
            raise ValueError('local audit chain new entry exceeds bounded storage')
        remaining=memoryview(line)
        while remaining:
            sent=os.write(fd,remaining)
            if sent <= 0:
                raise OSError('local audit chain append made no progress')
            remaining=remaining[sent:]
        os.fsync(fd)
        if created:
            directory=os.open(os.path.dirname(os.path.abspath(os.fspath(path))),
                              os.O_RDONLY|os.O_DIRECTORY|os.O_CLOEXEC)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        return _snapshot(rows+[current])
    finally:
        os.close(fd)
