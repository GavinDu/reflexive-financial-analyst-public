# Epic #2 atomic #119 — statically reviewed, source-hashed public RFA console routes

## Identified platform governance gap

The package publishes 21 `[project.scripts]` console commands, including local analytics, read/write filesystem research stages and external data/LLM research network paths. Without a frozen inventory, a newly published command or changed import/callable target can expand reachable effects without an explicit review record. Existing no-trade screens inside RFA domain functions do **not** automatically cover every direct API, optional SDK and dynamically dispatched job.

## Independently testable static inventory

A checked-in registry `rfa.entrypoint_inventory.REVIEWED_ROUTES` enumerates exactly all published console names, module+function targets and broad **declared** effect tiers: `LOCAL_RESEARCH_IO`, `EXTERNAL_RESEARCH_NETWORK` or `LOCAL_RESEARCH_JOB`. A Python-3.12-only read-only API `audit_published_routes(root)` parses the actual source `pyproject.toml` with built-in `tomllib`, refuses any unreviewed route addition/deletion/target change, and statically parses each module's AST to verify the top-level callable really exists. It returns the exact module source SHA256, packaging SHA256, stable report SHA256 and an explicit false `broker_order_write_authorized` for each route. This API does not import or execute any entrypoint while inspecting it.

Core CI calls the audit in an exact-set regression so every new published CLI must be registered and reviewed in the same change. Tests mutate fixture manifests to simulate adding a broker-write CLI, removing or retargeting an existing route, missing a callable or changing source bytes; all fail or produce a changed SHA rather than silently certifying execution. Valid 21-route audit is deterministic.

## Scope limit and next P0 work under parent #13

This is an **AST/packaging static snapshot**, not a graph of indirect calls, Python reflection, imported plug-ins, subprocess invocation, SDK calls, sourced secrets or active cron/cloud jobs. Declared `LOCAL_RESEARCH_IO` is an intent tier, not proof no external network side effect exists. The report explicitly sets `dynamic_imports_network_and_sdk_effects_attested=false` and `external_approval_attested=false`. A skeptical next slice must run all registered entrypoints and direct exported `apply` APIs in credential-free effect-intercepting subprocess sandboxes; static parsing alone cannot certify no runtime broker writes. Track imported module/registered job inventory and blocked attempted side effects with exact process, source/tree SHA and permissions.

External first-known PIT #25, original broker/custodian ACK/fill/cash #26, separately signed human quant/risk/security release #27 and fully governed run/source-use manifest #18 remain OPEN. No new broker call or live/paper-risk authorization.
