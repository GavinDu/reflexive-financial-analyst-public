# Optional crypto-network research plugin

## Purpose

This plugin turns pre-reaction crypto-network signals into research evidence for the existing RFA workflow:

```text
network / exchange signals
        |
        v
rfa-crypto-network
        |
        v
news + market context
        |
        v
LLM competing hypotheses
        |
        v
rfa-hypotheses -> rfa-bayes
        |
        v
RFA constraints and human review
```

It is **opt-in**. It is not attached to the default daily state builder, does not fetch a chain provider, does not place trades, and does not change the normal portfolio pipeline unless the operator explicitly pipes its output into the RFA document flow.

## Research case represented

The Binance event in the attached research is a useful stress case because it contains multiple signal families:

- exploit/drain across multiple chains;
- stablecoin issuer freezes;
- exchange withdrawal halt and reopening;
- large net withdrawal flow;
- forced liquidation of leveraged longs;
- contagion into crypto-linked equities and broader risk assets;
- proof-of-reserves and asset-replenishment updates.

The plugin treats these as separate, timestamped observations. It does not collapse them into a single “crash prediction” score.

## Signal contract

Input is a JSON list or `{ "signals": [...] }`:

```json
{
  "signals": [
    {
      "id": "binance-hack-20261029",
      "observed_at": "2026-10-29T20:05:00Z",
      "available_at": "2026-10-29T20:06:00Z",
      "network": "binance",
      "product": "BTC",
      "signal_type": "exploit_drain",
      "value": 6.3,
      "unit": "billion_usd",
      "risk_score": 1.0,
      "source": "verified-source-bundle",
      "reliability": 0.95,
      "hypothesis_results": {
        "H1": "support",
        "H2": "contradict"
      }
    }
  ]
}
```

Supported signal types are:

- `exchange_net_flow`
- `withdrawal_halt`
- `stablecoin_freeze`
- `exploit_drain`
- `liquidation`
- `proof_of_reserves`
- `large_wallet_transfer`
- `bridge_or_protocol_stress`

`risk_score` is a signed research input in `[-1, 1]`. Positive values indicate stress/risk increase; negative values indicate relief or liquidity improvement. The sign does not automatically mean bullish or bearish for BTC. For example, exchange outflows can mean reserve stress in one context and asset accumulation in another, so the LLM/Bayesian case must retain the mechanism and alternative explanations.

## Point-in-time behavior

Only signals satisfying:

```text
available_at <= reaction_start
```

are eligible for the pre-reaction analysis. Signals observed earlier but published later are excluded from the earlier decision. Signals after the reaction start are returned under `excluded_after_reaction_start` and cannot leak into the prediction context.

This allows the same plugin to be used in two modes:

1. **Research replay:** evaluate whether signals available before the historical market reaction would have changed beliefs.
2. **Live paper monitoring:** evaluate only signals available at the current decision timestamp.

## Anomaly scoring

For each `(network, signal_type)` pair, the plugin uses a trailing baseline of up to 20 earlier observations:

```text
z = (current_value - historical_mean) / historical_population_std
```

With fewer than three prior observations, the signal is marked `insufficient_history`. High-severity one-off events such as a verified exploit or withdrawal halt can still be marked `critical` when their explicit risk score is high.

The plugin emits:

- `normal`
- `elevated`
- `critical`
- `insufficient_history`

These are research alerts, not execution instructions.

## RFA evidence output

The plugin appends observations to the existing evidence contract:

```json
{
  "id": "crypto:binance-hack-20261029",
  "family": "crypto_network",
  "observed": true,
  "signal_type": "exploit_drain",
  "network": "binance",
  "product": "BTC",
  "z_score": null,
  "risk_score": 1.0,
  "likelihood_ratio": 1.419068,
  "reliability": 0.95,
  "hypothesis_results": {
    "H1": "support",
    "H2": "contradict"
  },
  "source_ref": "crypto-network://binance-hack-20261029"
}
```

The plugin may supply `hypothesis_results` when a deterministic research adapter has already mapped a signal to a predeclared hypothesis. Otherwise, it leaves the mapping empty. The LLM can propose hypotheses, but it must not rewrite observed data or set posterior probabilities.

## Command usage

Standalone research output:

```bash
scripts/rfa-crypto-network \
  --input examples/crypto_network_binance_case.json \
  --asof 2026-10-29T20:20:00Z \
  --reaction-start 2026-10-29T20:20:00Z
```

To preserve the Unix-style `rfa/1` document pipeline, pass an existing RFA
document with `--in`; the command then appends `crypto_network` and merges its
observations into `evidence`:

```bash
scripts/rfa-crypto-network \
  --input examples/crypto_network_binance_case.json \
  --in context.json \
  --asof 2026-10-29T20:20:00Z \
  --reaction-start 2026-10-29T20:20:00Z \
  | scripts/rfa-hypotheses --proposal hypotheses.json \
  | scripts/rfa-bayes
```

Attach to an RFA document in Python:

```python
from data_loader.crypto_network import apply_to_rfa, load_signals

doc = apply_to_rfa(
    doc,
    load_signals("examples/crypto_network_binance_case.json"),
    asof="2026-10-29T20:20:00Z",
    reaction_start="2026-10-29T20:20:00Z",
)
```

Then use the existing hypothesis and Bayesian tools:

```bash
cat context-with-crypto-evidence.json \
  | scripts/rfa-hypotheses --proposal hypotheses.json \
  | scripts/rfa-bayes
```

## Intended hypotheses for the Binance case

A reasonable LLM proposal should include competing explanations such as:

1. **Persistent exchange-confidence shock:** the exploit and withdrawal stress cause a durable BTC/ETH/BNB risk-premium repricing.
2. **Contained exchange-specific shock:** issuer freezes, SAFU coverage, asset replacement, and orderly reopening contain the event; the initial liquidation is temporary.
3. **Broader crypto leverage unwind:** liquidations and ETF outflows dominate, so the market reaction is driven more by positioning than by Binance fundamentals.

The Bayesian evaluator should use the crypto-network signals together with price truth, liquidation data, ETF flows, cross-asset contagion, and subsequent recovery/reversal observations. It should report which hypothesis is best supported under the supplied model, not claim that the network signal caused the crash.

## Safety and promotion boundary

The plugin remains research-only until:

- signal timestamps and source provenance are reproducible;
- historical data is available before each reaction window;
- exchange-specific and market-wide hypotheses are compared;
- price, volume, liquidation, and network observations are dependency-adjusted;
- chronological walk-forward tests beat the Phase 1 baseline after costs;
- false positives and missed shocks are reported;
- paper trading passes human review and kill-switch checks.

A critical network alert may block additional risk or request investigation. It cannot independently increase or decrease a live portfolio allocation.
