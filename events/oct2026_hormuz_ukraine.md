# Case study: Oct 2026 Hormuz / Ukraine energy shock

A labeled template for the framework's energy-shock detector
(`detect_energy_shock`, `decompose_gold_move`, `liquidation_signature`).

## What happened

**Strait of Hormuz (early–mid Oct 2026).** A record campaign of attacks on
commercial shipping: 10 tankers struck between Sep 28 and Oct 4 (Kpler),
tanker transits fell to 7 on Oct 7 — less than half the 7-day average and a
two-month low. Brent spiked ~5% intraday to $105 on Oct 8, then touched $110
on Oct 16–17 as Iran widened the campaign; it closed the week of Oct 16 at
$105.92 (+0.44% w/w) while WTI surged 5.81% w/w to $97.97. Brent is up more
than 70% year-to-date on the US–Iran war.

**Ukraine grid (Oct 16–17).** Russia opened a massive strike campaign on
Ukrainian energy infrastructure: 320+ Shahed drones, cruise and ballistic
missles between the evening of Oct 16 and morning of Oct 17, hitting 15+
power generation/transmission facilities across 10 oblasts; power cut to
over 1 million consumers. Ukraine vowed retaliatory long-range strikes on
Russian refineries.

**Gold "暗盘" (off-hours).** With COMEX/SGE shut over the weekend, 24/7
PAX Gold (PAXG, quoted in CNY as PAXGCNY) printed the only continuous gold
price — and it *fell* 0.04%–0.38% instead of rallying on the escalation.

## The channel conflict (the tradeable read)

Textbook inter-market logic says: escalation → oil → inflation expectations →
hawkish Fed repricing → higher real yields/USD → gold falls (cost of carry).
That chain is coherent — but it glosses over the tension: geopolitical
escalation normally *lifts* gold through the safe-haven channel. For gold to
fall while tankers burned, the expectations channel (Factor 4) had to
overpower the safe-haven flow channel (Factor 5).

In framework terms this is `decompose_gold_move` territory: attribute the
shock-day gold move to rates (real yield + USD) vs haven (VIX) vs energy
(oil). Whichever channel dominates is the signal — the shock alone is not.

**Alternative channel — liquidation (Factor 10).** A 5% oil spike creates
margin stress; gold is what gets sold to meet it. Forced selling and hawkish
repricing look identical on price but have different decay signatures:
liquidation reverses fast (`absorb`), repricing persists (`persist`). The
`liquidation_signature` + shock/decay classifier separates them.

## Caveats

- The 0.04%–0.38% gold move is noise, not a "dive" — media dramatization.
- "暗盘" in Chinese retail usage most often means IPO grey-market trading,
  not dark pools; the off-hours/OTC reading applies here specifically because
  the venue (crypto spot) trades while futures sleep.
- PAXG tracks spot gold with small crypto-market microstructure noise;
  treat weekend drift as sentiment, not as a futures-price forecast.

## Framework mapping

| Observation | Factor |
|---|---|
| Brent +5% intraday, $110 high | 1 fundamental (supply shock), 3 trend |
| PAXG weekend drift | 4 expectations (24/7 sentiment feed) |
| Haven bid vs hawkish repricing | channel conflict: 4 vs 5 |
| Gold sold into oil spike | 10 fragility (liquidation signature) |
| Real yields / USD response | 8 financial conditions |
| WTI +5.81% w/w, tanker rates at records | 6 liquidity (freight as transport liquidity) |
