"""Daily market snapshots: closes and market-implied odds, saved point in time.

The public-belief track needs two series that can only be collected going
forward: real daily closes for the instruments the hypothesis registry maps
to, and market-implied probabilities (Pi) for the registered hypotheses.
This module collects both, seals each run as one immutable snapshot file,
and serves the files back through the provider contract, so
``observation_sync`` can load them into a ``VintageStore`` like any other
observation dataset.

Layout (one file per run and dataset, never overwritten)::

    <root>/data/YYYY/MM/DD/<dataset_id>_YYYYMMDDHHMMSS.json

Each file is ``{"format": ..., "manifest": {...}, "records": [...]}`` where
records are ``VintageValue`` dicts. Files are private and not
redistributable: keep them in a private location, never in this repository.

Nothing here trades, ranks or predicts. Network access happens only in
:func:`collect`, through fetchers that tests replace with fakes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from data_loader.providers.contract import ProviderError, check_provider_conformance
from data_loader.providers.schema import (
    DatasetDescriptor,
    RecordKind,
    Snapshot,
    SnapshotManifest,
    SnapshotStatus,
)
from data_loader.vintages import VintageValue

SNAPSHOT_FORMAT = "rfa-market-snapshot/1"
PROVIDER_ID = "rfa-market-snapshots"
CLOSES = "daily-closes"
ODDS = "implied-odds"

# Instruments named in the public-views registry's factor mapping.
DEFAULT_INSTRUMENTS: tuple[str, ...] = (
    "TLT", "HYG", "QQQ", "SPY", "SMH", "NVDA", "XLE", "GLD", "IBIT", "EEM", "FXY",
)

# A US cash session ends at 16:00 New York time, which is 20:00 or 21:00 UTC.
# Stamping every close at 21:00 UTC is never earlier than the real close.
CLOSE_STAMP_UTC = time(21, 0)
HTTP_TIMEOUT = 30
USER_AGENT = "rfa-market-snapshots/1"

KALSHI_MARKET_URL = "https://api.elections.kalshi.com/trade-api/v2/markets/{ticker}"
POLYMARKET_MARKETS_URL = "https://gamma-api.polymarket.com/markets?slug={slug}"

DESCRIPTORS: dict[str, DatasetDescriptor] = {
    CLOSES: DatasetDescriptor(
        provider_id=PROVIDER_ID,
        dataset_id=CLOSES,
        record_kind=RecordKind.OBSERVATION,
        record_schema_version=1,
        title="Daily closes of registry-mapped instruments",
        description="Unadjusted daily closes, re-read each run so later "
        "corrections arrive as new vintages.",
        cadence="weekdays after the US close",
    ),
    ODDS: DatasetDescriptor(
        provider_id=PROVIDER_ID,
        dataset_id=ODDS,
        record_kind=RecordKind.OBSERVATION,
        record_schema_version=1,
        title="Market-implied probabilities for registered hypotheses",
        description="Prediction-market quotes mapped to hypothesis ids by a "
        "user-maintained config; one quote per market per run.",
        cadence="weekdays after the US close",
    ),
}

CloseFetcher = Callable[[Sequence[str]], Mapping[str, Sequence[tuple[date, float]]]]
JsonGetter = Callable[[str], Any]


# -- fetchers (network) -------------------------------------------------------


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("redirect refused; verify the endpoint")


def http_get_json(url: str) -> Any:
    """GET a JSON document with a timeout and no redirects."""
    req = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
    )
    opener = urllib.request.build_opener(_NoRedirect())
    with opener.open(req, timeout=HTTP_TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def yfinance_closes(tickers: Sequence[str]) -> dict[str, list[tuple[date, float]]]:
    """Last five sessions of unadjusted closes per ticker, via yfinance."""
    import yfinance as yf

    out: dict[str, list[tuple[date, float]]] = {}
    for ticker in tickers:
        hist = yf.Ticker(ticker).history(period="5d", interval="1d", auto_adjust=False)
        rows = []
        for idx, value in hist["Close"].dropna().items():
            rows.append((idx.date(), float(value)))
        out[ticker] = rows
    return out


# -- quote parsing -------------------------------------------------------------


def _cents_or_dollars(market: Mapping[str, Any], name: str) -> float | None:
    """Kalshi prices: ``<name>_dollars`` as a string, or ``<name>`` in cents."""
    dollars = market.get(f"{name}_dollars")
    if dollars not in (None, ""):
        return float(dollars)
    cents = market.get(name)
    if cents in (None, ""):
        return None
    return float(cents) / 100.0


def kalshi_probability(payload: Mapping[str, Any], outcome: str = "yes") -> float:
    """Mid of the yes bid and ask, else the last trade; flipped for 'no'."""
    market = payload.get("market", payload)
    bid = _cents_or_dollars(market, "yes_bid")
    ask = _cents_or_dollars(market, "yes_ask")
    if bid is not None and ask is not None and 0 < bid <= ask < 1:
        p_yes = (bid + ask) / 2
    else:
        last = _cents_or_dollars(market, "last_price")
        if last is None or not 0 < last < 1:
            raise ValueError("kalshi market has no usable two-sided quote or last price")
        p_yes = last
    if outcome.lower() == "yes":
        return p_yes
    if outcome.lower() == "no":
        return 1 - p_yes
    raise ValueError(f"kalshi outcome must be 'yes' or 'no', not {outcome!r}")


def polymarket_probability(payload: Any, outcome: str) -> float:
    """Price of the named outcome from a gamma-api ``/markets?slug=`` reply."""
    if isinstance(payload, list):
        if len(payload) != 1:
            raise ValueError(f"polymarket slug matched {len(payload)} markets, expected 1")
        payload = payload[0]
    market = payload
    if not isinstance(market, dict) or not market:
        raise ValueError("polymarket returned no market for this slug")
    outcomes = market.get("outcomes")
    prices = market.get("outcomePrices")
    if isinstance(outcomes, str):
        outcomes = json.loads(outcomes)
    if isinstance(prices, str):
        prices = json.loads(prices)
    if not outcomes or not prices or len(outcomes) != len(prices):
        raise ValueError("polymarket market lacks matching outcomes and prices")
    wanted = outcome.strip().lower()
    for name, price in zip(outcomes, prices, strict=True):
        if str(name).strip().lower() == wanted:
            p = float(price)
            if not 0 <= p <= 1:
                raise ValueError(f"polymarket price {p} is not a probability")
            return p
    raise ValueError(f"polymarket outcome {outcome!r} not in {outcomes}")


# -- odds config ---------------------------------------------------------------


@dataclass(frozen=True)
class OddsMarket:
    hypothesis_id: str
    venue: str  # "kalshi" or "polymarket"
    market: str  # Kalshi ticker or Polymarket slug
    outcome: str = "yes"

    @property
    def series(self) -> str:
        return f"implied:{self.hypothesis_id}:{self.venue}:{self.market}:{self.outcome.lower()}"


def load_odds_config(path: str | Path) -> list[OddsMarket]:
    """Read the hypothesis-to-market mapping (YAML or JSON)."""
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    entries = raw.get("markets", []) if isinstance(raw, dict) else []
    out: list[OddsMarket] = []
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise TypeError(f"odds config entry {i} must be a mapping")
        unknown = set(entry) - {"hypothesis_id", "venue", "market", "outcome"}
        if unknown:
            raise ValueError(f"odds config entry {i} has unknown keys {sorted(unknown)}")
        venue = str(entry.get("venue", "")).lower()
        if venue not in {"kalshi", "polymarket"}:
            raise ValueError(f"odds config entry {i}: venue must be kalshi or polymarket")
        hyp, market = str(entry.get("hypothesis_id", "")), str(entry.get("market", ""))
        if not hyp.strip() or not market.strip():
            raise ValueError(f"odds config entry {i} needs hypothesis_id and market")
        out.append(OddsMarket(hyp, venue, market, str(entry.get("outcome", "yes"))))
    return out


def quote_market(market: OddsMarket, get_json: JsonGetter = http_get_json) -> float:
    if market.venue == "kalshi":
        url = KALSHI_MARKET_URL.format(ticker=urllib.parse.quote(market.market, safe=""))
        return kalshi_probability(get_json(url), market.outcome)
    url = POLYMARKET_MARKETS_URL.format(slug=urllib.parse.quote(market.market, safe=""))
    return polymarket_probability(get_json(url), market.outcome)


# -- records ---------------------------------------------------------------------


@dataclass
class Collected:
    dataset_id: str
    records: list[VintageValue] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)


def snapshot_id_for(dataset_id: str, generated_at: datetime) -> str:
    return f"{dataset_id}_{generated_at.astimezone(UTC):%Y%m%d%H%M%S}"


def close_records(
    closes: Mapping[str, Sequence[tuple[date, float]]],
    *,
    fetched_at: datetime,
    revision_ref: str,
    source: str = "yfinance",
) -> list[VintageValue]:
    """One record per ticker and finished session; unfinished sessions dropped."""
    out = []
    for ticker in sorted(closes):
        for session, value in sorted(closes[ticker]):
            stamp = datetime.combine(session, CLOSE_STAMP_UTC, tzinfo=UTC)
            if stamp > fetched_at:
                continue  # today's session has not closed yet
            out.append(
                VintageValue(
                    kind="market",
                    source=source,
                    series=f"{ticker}.close",
                    observation_time=stamp,
                    published_at=stamp,
                    fetched_at=fetched_at,
                    value=float(value),
                    revision_ref=revision_ref,
                    unit="USD",
                    adjustment="raw_unadjusted",
                )
            )
    return out


def collect_closes(
    tickers: Sequence[str], *, now: datetime, fetch: CloseFetcher = yfinance_closes
) -> Collected:
    result = Collected(CLOSES)
    try:
        closes = dict(fetch(tickers))
    except Exception as exc:  # noqa: BLE001 - one failed vendor call fails the run
        result.failed = {t: f"{type(exc).__name__}: {exc}" for t in tickers}
        return result
    for t in tickers:
        if not closes.get(t):
            result.failed[t] = "no closes returned"
            closes.pop(t, None)
    result.records = close_records(
        closes, fetched_at=now, revision_ref=snapshot_id_for(CLOSES, now)
    )
    return result


def collect_odds(
    markets: Iterable[OddsMarket], *, now: datetime, get_json: JsonGetter = http_get_json
) -> Collected:
    result = Collected(ODDS)
    rev = snapshot_id_for(ODDS, now)
    for m in markets:
        try:
            p = quote_market(m, get_json)
        except Exception as exc:  # noqa: BLE001 - record the failure, keep going
            result.failed[m.series] = f"{type(exc).__name__}: {exc}"
            continue
        result.records.append(
            VintageValue(
                kind="market",
                source=m.venue,
                series=m.series,
                observation_time=now,
                published_at=now,
                fetched_at=now,
                value=p,
                revision_ref=rev,
                unit="probability",
                adjustment="raw_unadjusted",
            )
        )
    return result


# -- files ---------------------------------------------------------------------


def records_sha256(records: Sequence[VintageValue]) -> str:
    body = json.dumps(
        [r.model_dump(mode="json") for r in records], sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def snapshot_path(root: str | Path, dataset_id: str, generated_at: datetime) -> Path:
    g = generated_at.astimezone(UTC)
    return (
        Path(root) / "data" / f"{g:%Y}" / f"{g:%m}" / f"{g:%d}"
        / f"{snapshot_id_for(dataset_id, g)}.json"
    )


def write_snapshot(root: str | Path, collected: Collected, *, generated_at: datetime) -> Path:
    """Seal one run as an immutable file; refuse to overwrite an existing one."""
    records = collected.records
    if not records:
        status = SnapshotStatus.EMPTY
    elif collected.failed:
        status = SnapshotStatus.PARTIAL
    else:
        status = SnapshotStatus.COMPLETE
    manifest = SnapshotManifest(
        provider_id=PROVIDER_ID,
        dataset_id=collected.dataset_id,
        snapshot_id=snapshot_id_for(collected.dataset_id, generated_at),
        generated_at=generated_at,
        status=status,
        native_status=status.value,
        record_count=len(records),
        content_sha256=records_sha256(records),
        source_status={"failed": dict(sorted(collected.failed.items()))},
        limitations=(
            "closes stamped 21:00 UTC, never earlier than the real US close",
            "private vendor data; not redistributable",
        ),
    )
    # Validate the whole snapshot before anything touches disk.
    Snapshot(descriptor=DESCRIPTORS[collected.dataset_id], manifest=manifest,
             records=tuple(records))
    path = snapshot_path(root, collected.dataset_id, generated_at)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": SNAPSHOT_FORMAT,
        "manifest": manifest.model_dump(mode="json"),
        "records": [r.model_dump(mode="json") for r in records],
    }
    with path.open("x", encoding="utf-8") as fh:  # "x": never overwrite
        json.dump(payload, fh, sort_keys=True, indent=1)
        fh.write("\n")
    return path


class MarketSnapshotDirectoryProvider:
    """Read-only provider over a directory written by :func:`write_snapshot`."""

    provider_id = PROVIDER_ID

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def datasets(self) -> Sequence[DatasetDescriptor]:
        return tuple(DESCRIPTORS.values())

    def _files(self, dataset_id: str) -> list[Path]:
        if dataset_id not in DESCRIPTORS:
            raise ProviderError(f"unknown dataset {dataset_id!r}")
        return sorted(self.root.glob(f"data/*/*/*/{dataset_id}_*.json"))

    @staticmethod
    def _load(path: Path) -> dict[str, Any]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProviderError(f"cannot read snapshot {path}: {exc}") from exc
        if payload.get("format") != SNAPSHOT_FORMAT:
            raise ProviderError(f"{path} is not a {SNAPSHOT_FORMAT} file")
        return payload

    def list_snapshots(self, dataset_id, *, since=None, until=None):
        out = []
        for path in self._files(dataset_id):
            try:
                m = SnapshotManifest.model_validate(self._load(path)["manifest"])
            except ValidationError as exc:
                raise ProviderError(f"invalid manifest in {path}: {exc}") from exc
            if since is not None and m.generated_at < _as_utc(since):
                continue
            if until is not None and m.generated_at > _as_utc(until):
                continue
            out.append(m)
        return out

    def read_snapshot(self, dataset_id: str, snapshot_id: str) -> Snapshot:
        for path in self._files(dataset_id):
            if path.stem != snapshot_id:
                continue
            payload = self._load(path)
            try:
                manifest = SnapshotManifest.model_validate(payload["manifest"])
                records = tuple(VintageValue.model_validate(r) for r in payload["records"])
            except (KeyError, ValidationError) as exc:
                raise ProviderError(f"invalid snapshot {path}: {exc}") from exc
            if manifest.snapshot_id != snapshot_id:
                raise ProviderError(f"{path} declares snapshot {manifest.snapshot_id!r}")
            if records_sha256(records) != manifest.content_sha256:
                raise ProviderError(f"{path} records do not match their digest")
            try:
                return Snapshot(descriptor=DESCRIPTORS[dataset_id], manifest=manifest,
                                records=records)
            except ValidationError as exc:
                raise ProviderError(f"inconsistent snapshot {path}: {exc}") from exc
        raise ProviderError(f"no snapshot {snapshot_id!r} in dataset {dataset_id!r}")


def _as_utc(value: datetime | str) -> datetime:
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if value.tzinfo is None:
        raise ValueError("time filters must be timezone-aware")
    return value.astimezone(UTC)


# -- CLI -----------------------------------------------------------------------


def collect(
    root: str | Path,
    *,
    tickers: Sequence[str] = DEFAULT_INSTRUMENTS,
    odds_config: str | Path | None = None,
    now: datetime | None = None,
    fetch_closes: CloseFetcher = yfinance_closes,
    get_json: JsonGetter = http_get_json,
) -> list[tuple[Path, Collected]]:
    now = (now or datetime.now(UTC)).astimezone(UTC).replace(microsecond=0)
    runs = [collect_closes(tickers, now=now, fetch=fetch_closes)] if tickers else []
    markets = load_odds_config(odds_config) if odds_config is not None else []
    if markets:  # an empty mapping saves nothing rather than an empty file a day
        runs.append(collect_odds(markets, now=now, get_json=get_json))
    return [(write_snapshot(root, c, generated_at=now), c) for c in runs]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m data_loader.market_snapshots")
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="fetch today's closes and odds into ROOT")
    c.add_argument("--root", required=True)
    c.add_argument("--tickers", nargs="*", default=list(DEFAULT_INSTRUMENTS))
    c.add_argument("--odds-config", default=None)
    k = sub.add_parser("check", help="run the provider conformance check on ROOT")
    k.add_argument("--root", required=True)
    args = parser.parse_args(argv)

    if args.cmd == "collect":
        failed_any = False
        for path, run in collect(args.root, tickers=args.tickers,
                                 odds_config=args.odds_config):
            print(f"{run.dataset_id}: {len(run.records)} records, "
                  f"{len(run.failed)} failed -> {path}")
            for key, why in sorted(run.failed.items()):
                print(f"  failed {key}: {why}")
            failed_any = failed_any or not run.records
        return 1 if failed_any else 0
    report = check_provider_conformance(
        MarketSnapshotDirectoryProvider(args.root), max_snapshots_per_dataset=None
    )
    print(report.summary())
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
