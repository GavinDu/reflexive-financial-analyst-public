# Epic #2 atomic #97 — standalone paper planner must not erase malformed pending orders

## Independently reproduced planner risk gap

The independent last-hop execution gate (#75) already denies malformed or overlarge existing order inventories. Yet direct `rfa.orders.apply` used `for pending in doc.get("open_orders") or []`. Explicit `open_orders={}`, `None`, `False`, `""` or `0` silently became an empty iterable, allowing an optimistic `candidate_paper_only` plan to be emitted *before* the last-hop gate. An oversized list could also be iterated past the independent 1,000-order cap. A user of the standalone planner API/CLI should receive the same syntactic inventory safety bound.

## Scoped fix

If `open_orders` is absent, a no-orders research assumption remains; an explicitly empty **list** is valid. When present, pending order inventory must be a list of at most 1,000 entries. Unknown/CASH holdings, invalid strictly typed quantities/prices, and ambiguous supplied `order_id` values or duplicate IDs cause `not_ready` with deterministic `malformed_existing_open_order`, zero new candidate orders and all authorization flags false. A valid pending BUY still reserves cash before new research intents and an outstanding same-symbol order still blocks overlap. The independent last-hop gate remains mandatory and supplies the additional existing+new SELL and cash checks from #75.

Direct planner API and real installed `rfa-orders` CLI adversarial tests cover explicit falsey malformed inventory, unknown symbols, oversized lists, duplicate IDs, input nonmutation, valid empty list parity, and valid pending cash budgeting. No broker call. Python 3.12 only.

## Skeptical principal quant limitations

A syntactically valid pending-order list is still caller-declared, **not** an original authenticated broker ACK/cancel/replace/fill stream. Zero stated orders does not prove the broker has no outstanding orders. Per-account positions, cash reservations, shared accounts, fees, settlement and source time remain external #26/#25; signed human release is #27. Standalone candidate planning is not authorization even if numeric paper checks pass. Parent #17/#6/#10 and Epic #2 remain OPEN.
