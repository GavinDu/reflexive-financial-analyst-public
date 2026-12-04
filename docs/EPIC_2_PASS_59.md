# EPIC #2 — P59 principal quant-architecture challenger: native fill identity and EOD clock integrity

Date: 2026-11-13. **Python 3.12 only.** Issues #8/#9/#10/#12.

## Defects and scope

- The prior Nautilus order-to-NAV reconstructor validated ticker after splitting the text at the first dot, so **SPY.OTHER** or **SPY.SIM.FORGED** was silently booked as **SPY.SIM**. It also accepted duplicate order identifiers (which double counts fills), fractional total shares, and initially attempted to reject sub-cent weighted order-average prices. **Challenger correction:** weighted averages of cent-tick partial executions can legitimately be sub-cent; aggregate order reports cannot certify underlying execution tick conformance.
- The optional VectorBT EOD adapter accepted non-datetime indexes and multiple different intraday timestamps on the same UTC session as independent EOD closes. The public RFA CSV adapter similarly allowed a second time on the same day to compress the investment horizon.

## Corrective engineering

- The Nautilus final-order evidence check now requires a unique order index (plus unique explicit client_order_id if supplied), an exact instrument `<equity>.SIM` qualified ID, integral final-order quantities, without incorrectly imposing per-execution tick rules on weighted aggregate average prices. All checks run **before** cash, position, fees, and NAV reconstruction. This is local identity/precision validation, **not** source-signed venue identity or evidence of individual execution chronology.
- The VectorBT adapter now requires a DatetimeIndex and one observation per UTC day. The RFA CSV panel reader also forbids duplicate UTC-session observations for every engine, preventing false daily frequency or extra horizon exposure. These checks are software controls, not proof of original exchange close availability.
- Negative tests inject duplicated native final reports (index and explicit ID), spoofed SIM/other venue IDs, sub-lot final quantities and legal sub-tick aggregate averages, integer-period VectorBT indexes, duplicate UTC-day price bars and CLI CSV dual intraday observations.

## Skeptical architecture review

**Covered:** deterministic reject-on-invalid contracts, synthetic adversarial tests, read-only research validation, and one Python 3.12 installation of each pinned native engine.

**Still missing:** authenticated/immutable vendor market and venue data, source-bound first-received event IDs, original per-fill signed order and revision messages, exchange sequence counters, cash settlement and account custody, conservative market impact measured from quotes, real OOS after-cost superiority, operational kill switches and external human model/security/risk approvals.

**Decision:** engineering P59 is a **partial** improvement to #8/#9/#10/#12, not closure. Epic #2 stays OPEN; PR #1 stays DRAFT and unmerged; no risk-increasing paper or live broker order permission. Green synthetic CI is not production evidence.

## Native CI challenger correction

The first pinned-engine CI uncovered five native failures: four related to rejecting valid weighted aggregate average fill prices and one due to a changed public CSV validation error. The revised contract preserves strict funding and lot checks but **does not assert tick-by-tick validation without underlying execution receipts**. The public invalid-calendar test now expects the earlier fail-closed CSV guard. Do not count the failed intermediate CI as successful evidence.
