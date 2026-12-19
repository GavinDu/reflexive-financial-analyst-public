# Market snapshots: daily closes and market-implied odds

The public-belief track needs two series that can only be collected going
forward: real daily closes for the instruments the hypothesis registry maps
to, and market-implied probabilities (Π) for the registered hypotheses.
`data_loader/market_snapshots.py` collects both once a day and seals each run
as an immutable, private snapshot file.

## What is saved

| Dataset | Records | Source | Notes |
|---|---|---|---|
| `daily-closes` | `VintageValue`, series `<TICKER>.close`, unit USD | yfinance, unadjusted | Last five sessions re-read each run, so corrections arrive as new vintages. Sessions are stamped 21:00 UTC and dropped until that time has passed. |
| `implied-odds` | `VintageValue`, series `implied:<hypothesis>:<venue>:<market>:<outcome>`, unit probability | Kalshi or Polymarket public read APIs | Kalshi: mid of yes bid and ask, else last trade. Polymarket: the named outcome's price. Only markets listed in `config/implied-odds-markets.yaml`. |

Default instruments: TLT, HYG, QQQ, SPY, SMH, NVDA, XLE, GLD, IBIT, EEM, FXY.

A run with a missing ticker or market is `partial` and names what failed in
`source_status`; a run with no records is `empty`. Nothing is ever
overwritten. The files are private and not redistributable: keep them in a
private location, never in this repository (`/market-data/` is ignored).

## Running it

```bash
python -m data_loader.market_snapshots collect --root ~/rfa-market-data \
    --odds-config config/implied-odds-markets.yaml
python -m data_loader.market_snapshots check --root ~/rfa-market-data
```

Reading the files back goes through the provider contract:

```python
from data_loader.market_snapshots import MarketSnapshotDirectoryProvider
from data_loader.providers.observation_sync import sync_observations_to_store

provider = MarketSnapshotDirectoryProvider("~/rfa-market-data")
sync_observations_to_store(provider, "daily-closes", store)
```

## Scheduled collection

`.github/workflows/market-snapshots.yml` runs on weekdays at 22:30 UTC and
pushes new files to a private data repository. It refuses to run until the
repository variable `MARKET_DATA_REPO` and secret `MARKET_DATA_TOKEN` (a
fine-grained token with contents write on that one repository) are set, and
it never uploads artifacts, because artifacts of a public repository are
visible to others. GitHub runs scheduled workflows only from the default
branch, so collection starts once this file is on `main`.

## Choosing odds markets

Copy `examples/implied-odds-markets.example.yaml` to
`config/implied-odds-markets.yaml` and add only markets whose resolution
matches a hypothesis's statement and window closely. A loose match makes the
belief gap meaningless. The live API shapes were written from the venues'
public documentation and are covered by offline tests with fake replies; the
first real run is the check that they still match.

## Limits

- Market-implied odds cannot be rebuilt for past days from free sources, so
  every day without a run is lost for the belief-gap and truth-gap tests.
- yfinance is unofficial; a vendor change shows up as `partial` or `empty`
  runs and a failed workflow.
- Nothing here ranks, predicts or trades.
