---
name: org-brain-generator
description: Pure-stdlib generator and companion skill for producing self-contained, tenant-isolated Org Brain workspaces across 6 composable architecture axes and 7 built-in presets with executable 6-case adversarial smoke tests.
---

# org-brain-generator

Use this skill when generating a standalone Org Brain workspace from a declarative JSON blueprint (`universal.org_brain_blueprint.v1`) or one of the 7 built-in presets, mixing and matching storage/graph/embedding/inference/queue/auth adapters, validating cloud-first no-local-fallback and tenant isolation policies, or running end-to-end adversarial smoke verification.

## Scope and Guarantees

- Pure Python 3.10+ standard library only: zero third-party dependencies, zero local model daemon calls, zero loopback inference fallbacks, and zero network calls.
- All tunable limits, chunk sizes, ports, TTLs, retry counts, namespace caps, vector dimensions, compatibility matrices, adapter env-var slot maps, presets, and SHA-256 banned-token digests live in `config/generator_grid.json` (override via `ORG_BRAIN_GEN_GRID_PATH`).
- Supported grid regimes: `default`, `strict_enterprise`, and `minimal_local`.
- `GridLedger` enforces step-by-step lifecycle progression: `represented -> applicable -> proposed -> dispatched -> evaluated -> verified -> promoted`.
- Both `embedding_slot.local_inference_fallback` and `inference.local_inference_fallback` must be `false`, and `inference.fallback_on_missing_token` must be `deterministic_zero_llm`.
- Generated workspaces include `plugin_manifest.json` (`universal.plugin_manifest.v1`), `handshake_contract.json`, `PROVIDER_ADAPTERS.md`, `mcp_tools.json`, `brain_runtime.py`, `runtime_config.json`, `schema.sql` (plus `local_smoke.sql` for non-SQLite targets), `queries.sql`, `SKILL.md`, `AGENTS.md`, and `README.md`.

## Composable Axes

- `storage_backend`: `sqlite_fts5_local`, `edge_sql_object_kv`, `postgres_pgvector`, `libsql_turso`, `qdrant_plus_sql`.
- `graph_backend`: `sqlite_recursive_cte`, `edge_sql_recursive_cte`, `postgres_recursive_cte`, `embedded_property_graph`, `external_graph_db`.
- `embedding_backend`: `deterministic_lexical_only`, `edge_managed_embed`, `cloud_api_embed`, `managed_cloud_bedrock_slot`, `precomputed_vector_import`.
- `inference_provider`: `deterministic_zero_llm`, `edge_managed_ai`, `cloud_frontier_api_slot`, `cloud_managed_bedrock_slot`, `openai_compat_https_slot`.
- `queue_backend`: `inline_sync`, `sqlite_poll_queue`, `edge_async_queue_dlq`, `external_broker_slot`.
- `handshake_and_auth`: `none_loopback`, `scoped_api_key_slots`, `tenant_handshake_v1`.

## Built-In Presets (7)

1. `solo_local_sqlite`: zero-cloud local SQLite FTS5 + recursive CTE + deterministic zero-LLM + loopback auth.
2. `edge_serverless_stack`: edge SQL/object/KV + edge recursive CTE + edge managed embed/AI + async queue DLQ + `tenant_handshake_v1` + `wrangler_template.jsonc` + `worker.ts`.
3. `self_hosted_sovereign`: Postgres + pgvector RLS + Postgres recursive CTE + cloud embed + HTTPS inference slot + external broker slot + env-var-only `docker-compose.yml` + `backup.sh`.
4. `multi_tenant_agency_fleet`: `libsql_turso` replica partitions + read-only `commons` + managed cloud Bedrock slots + `sqlite_poll_queue` + `tenant_handshake_v1` + CRDT event log spec + names-only API key manifest.
5. `research_verification_brain`: `qdrant_plus_sql` + embedded property graph + precomputed vector import + bitemporal `claims`, `source_lineage`, `cannot_link`, and `discrepancy_query.sql`.
6. `hybrid_local_plus_edge_sync`: local SQLite mirror + edge SQL/object/KV hub + async queue DLQ + CRDT Lamport sync + `tenant_handshake_v1` + `hybrid_sync_manifest.json`.
7. `zero_llm_airgapped_catalog`: offline air-gapped SQLite FTS5 catalog with zero outbound network, zero API key slots, deterministic zero-LLM, and `airgap_policy.json`.

## CLI Workflows

```bash
# List all 7 presets and check active regime compatibility
org-brain-generator list-presets --regime default

# Explore composable axis space plus valid and rejected combos
org-brain-generator matrix-combos --regime default

# Validate a blueprint JSON file fail-closed against a grid regime
org-brain-generator validate-blueprint examples/blueprints/multi_tenant_agency_fleet.json --regime default

# Generate a runnable workspace from a preset or with axis overrides
org-brain-generator generate --preset solo_local_sqlite --out-dir /tmp/org-brain-solo --regime default
org-brain-generator generate --preset solo_local_sqlite --out-dir /tmp/org-brain-mix --storage libsql_turso --graph sqlite_recursive_cte --embedding managed_cloud_bedrock_slot --inference cloud_managed_bedrock_slot --queue sqlite_poll_queue --auth tenant_handshake_v1

# Execute all 6 adversarial smoke tests against the generated workspace
org-brain-generator smoke-test /tmp/org-brain-solo --out /tmp/org-brain-solo-smoke.json

# Inspect active grid values, bounds, constraints, and ledger snapshot
org-brain-generator grid-status --regime default
```

## Adversarial Smoke Suite (6 Cases)

1. `multi_namespace_fts_recall`: verifies exact, prefix wildcard, and synonym recall in the target tenant namespace.
2. `cross_tenant_isolation_and_commons`: verifies `0` cross-tenant hits for a `tenant_beta` sentinel queried from `tenant_alpha`, read-only `commons` write denial, and `commons` read visibility across both tenants.
3. `secret_firewall_fail_closed`: verifies dynamically assembled fake credential token ingestion fails closed.
4. `scd2_history_revision`: verifies entity update closes the prior row (`is_current=0`, `effective_to` set), activates the new row (`is_current=1`), and retains `2` total rows.
5. `recursive_cte_graph_and_cycle_safety`: verifies `A -> B -> C` (`2` hops) traversal and clean termination when cycle edge `B -> A` exists.
6. `crdt_lamport_multi_writer_merge`: verifies monotonic Lamport clocks per writer, order-independent deterministic merge, and zero lost events.

## Conformance Verification

```bash
PYTHONPATH=src python3 -m pytest -q
skill-meta-linter lint . --regime strict
```
