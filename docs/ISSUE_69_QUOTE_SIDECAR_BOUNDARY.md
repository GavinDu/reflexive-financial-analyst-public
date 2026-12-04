# Epic #2 atomic #69 — strict quote sidecar parsing

## Verified gap

Atomic #63 protected the main `rfa/1` document pipeline. However, the
installed `rfa-orders --quotes <file>` sidecar was still parsed with Python's
default `json.loads(Path(...).read_text())`: duplicate keys at any depth silently
used the last value; NaN, Infinity and overflowed `1e999` were accepted;
the entire untrusted file was read with no input bound. A later "asof" or
bid/ask overwrite could replace a historical quote before the last-hop
risk check. This is a reproducibility/ingress bug, **not a confirmed broker
execution path**.

## Independent acceptance evidence

The shared `rfa.io.load_json_object` now applies #63's bounded JSON parsing,
including nested duplicate-key and finite-number checks, to any JSON object
without assuming it is an `rfa/1` document. A `Path` explicitly means a
file; an 8 MiB cap applies to raw bytes *before* UTF-8 decoding. The installed
`rfa-orders --quotes` uses it. Existing main-document `load_doc` delegates
to the same parser and retains its previous schema checks. Direct and actual
installed CLI tests exercise repeated ticker/bid/ask/asof, NaN/Infinity/
overflow, non-object, corrupt UTF-8, oversized input and valid CLI/API
parity with independently recomputed non-authorizing paper screen.

## Skeptical principal quant review limitations

This parser establishes only **local syntactic integrity**. It does not
attest that quote timestamps are first-known, that a quote originated with
the named vendor, that a quote reflects the venue spread/order book, or
that source custody is immutable. It does not prove independent policy
approval, calendar marketability, observed fills or economic value.
A syntactically valid forged price remains possible; downstream final-target
`rfa.gate`, `rfa.orders` and `rfa.execution_gate` must still enforce
numeric and temporal checks. Vendor source and original quote receipts #25,
execution/fill records #26 and human risk/security approval #27 remain
OPEN; parent #4/#6/#12 and Epic #2 remain OPEN. No broker or risk-on
paper submission is added.
