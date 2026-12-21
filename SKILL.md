---
name: org-brain-generator
description: Pure-stdlib generator for self-contained, tenant-isolated Org Brain workspaces across 6 composable axes and 7 presets, plus continuous 0-100 analog epistemic confidence grading (70% default usable confidence floor), 384-d hybrid vector + property graph portfolio Org Brains, 120.8B-context question-set catalogs, bi-temporal episode ingestion, analog entity extraction, RFC 8785 delta sync, Computer-Use startup-to-finish visual journeys, and Obsidian vault sync.
---

# org-brain-generator

Use this skill when generating a standalone Org Brain workspace from a declarative JSON blueprint (`universal.org_brain_blueprint.v1`) or one of 7 built-in presets, grading every organizational signal and retrieval result on continuous `0-100` analog confidence levels (`default_usable_confidence_0_100 = 70`, i.e., `70%` / `70/100` default usable confidence floor, continuously configurable `0-100`), building and querying a `384-d` SQLite hybrid vector + typed property graph portfolio Org Brain across public repositories/files/use-cases, synthesizing or searching `200,000+` multi-probe question sets across `120.8B` organizational contexts, ingesting Markdown/CSV/TSV/HTML tables and prose episodes into bi-temporal `0-100` provenance atoms, extracting typed `0-100` analog entities and cross-span threshold contention graphs, diffing multi-workspace RFC 8785 delta chains, or exporting a `universal.edge_vault_upsert_bundle.v1` JSON payload for bulk upsert into a `hosted_edge_vault`.

## Scope and Guarantees

- Pure Python 3.10+ standard library only: zero third-party dependencies, zero local model daemon calls, zero loopback inference fallbacks, and zero network calls.
- Continuous `0-100` Analog Epistemic Grading (`0-100 Analog Confidence & Contention Grader`): every repository, file, use case, entity, contention, and retrieval result carries continuous `0-100` analog levels (`confidence_0_100`, `semantic_affinity_0_100`, `lexical_affinity_0_100`, `signal_strength_0_100`, `freshness_0_100`, `contention_0_100`) with **`70%` (`70/100`) Default Usable Confidence** (`default_usable_confidence_0_100: 70` in `config/generator_grid.json` and `config/portfolio_brain_grid.json`, overridable anywhere on `0-100` via grid, CLI `--min-confidence`, or MCP `min_confidence_0_100`).
- All tunable limits, chunk sizes, ports, TTLs, retry counts, namespace caps, vector dimensions, compatibility matrices, adapter env-var slot maps, presets, analog epistemic thresholds, episode ingestion weights, entity extraction patterns, portfolio vector/graph weights, and SHA-256 banned-token digests live in declarative `config/*.json` grids (`ORG_BRAIN_GEN_GRID_PATH` override supported).
- Supported blueprint grid regimes: `default`, `strict_enterprise`, and `minimal_local`. Supported analog epistemic regimes: `default`, `strict_audit`, `fast_triage`, and `exploratory`.
- `GridLedger` enforces step-by-step lifecycle progression: `represented -> applicable -> proposed -> dispatched -> evaluated -> verified -> promoted`.
- Both `embedding_slot.local_inference_fallback` and `inference.local_inference_fallback` must be `false`, and `inference.fallback_on_missing_token` must be `deterministic_zero_llm`.
- Generated workspaces include `plugin_manifest.json` (`universal.plugin_manifest.v1`), `handshake_contract.json`, `PROVIDER_ADAPTERS.md`, `mcp_tools.json`, `brain_runtime.py`, `runtime_config.json`, `schema.sql` (plus `local_smoke.sql` for non-SQLite targets), `queries.sql`, `SKILL.md`, `AGENTS.md`, and `README.md`.

## Composable Axes and Built-In Presets (7)

- `storage_backend`: `sqlite_fts5_local`, `edge_sql_object_kv`, `postgres_pgvector`, `libsql_turso`, `qdrant_plus_sql`.
- `graph_backend`: `sqlite_recursive_cte`, `edge_sql_recursive_cte`, `postgres_recursive_cte`, `embedded_property_graph`, `external_graph_db`.
- `embedding_backend`: `deterministic_lexical_only`, `edge_managed_embed`, `cloud_api_embed`, `managed_cloud_bedrock_slot`, `precomputed_vector_import`.
- `inference_provider`: `deterministic_zero_llm`, `edge_managed_ai`, `cloud_frontier_api_slot`, `cloud_managed_bedrock_slot`, `openai_compat_https_slot`.
- `queue_backend`: `inline_sync`, `sqlite_poll_queue`, `edge_async_queue_dlq`, `external_broker_slot`.
- `handshake_and_auth`: `none_loopback`, `scoped_api_key_slots`, `tenant_handshake_v1`.
- Presets: `solo_local_sqlite`, `edge_serverless_stack`, `self_hosted_sovereign`, `multi_tenant_agency_fleet`, `research_verification_brain`, `hybrid_local_plus_edge_sync`, `zero_llm_airgapped_catalog`.

## Complete 48-Subcommand CLI Reference

### 1. Workspace Blueprint and Adversarial Smoke Commands (`6`)
```bash
org-brain-generator list-presets --regime default
org-brain-generator matrix-combos --regime default --limit 5
org-brain-generator validate-blueprint examples/blueprints/multi_tenant_agency_fleet.json --regime default
org-brain-generator generate --preset solo_local_sqlite --out-dir /tmp/org-brain-solo --regime default
org-brain-generator smoke-test /tmp/org-brain-solo --out /tmp/org-brain-solo-smoke.json
org-brain-generator grid-status --regime default
```

### 2. Analog Epistemic (`0-100`) and Deterministic Tagging Commands (`10`)
```bash
org-brain-generator analog-dimensions
org-brain-generator analog-contention contention_payload.json --regime strict_audit
org-brain-generator analog-question question_payload.json --regime default
org-brain-generator analog-score entity_profile.json --regime default
org-brain-generator analog-rank candidates.json --regime exploratory
org-brain-generator analog-calibrate observations.json --regime default
org-brain-generator analog-question-sets --set-id handoff_and_ownership_clarity
org-brain-generator analog-embed text_payload.json
org-brain-generator analog-tag record_payload.json --regime strict_audit
org-brain-generator analog-route-questions situation_text.json
```

### 3. Situation Matrix (`64 x 16 x 32 x 80 x 32`) Commands (`4`)
```bash
org-brain-generator situation-stats
org-brain-generator situation-generate --count 3600 --sqlite-out /tmp/situations.sqlite
org-brain-generator situation-compare context_pair.json
org-brain-generator situation-prioritize business_profile.json --top-k 10
```

### 4. Multi-Probe `120.8B`-Universe Question-Set Commands (`7`)
```bash
org-brain-generator qset-stats
org-brain-generator qset-build --db /tmp/question_sets_200k.sqlite --count 200000
org-brain-generator qset-search --db /tmp/question_sets_200k.sqlite --query "rollback OR contention" --limit 20
org-brain-generator qset-pack --db /tmp/question_sets_200k.sqlite --org-id demo_org --org-profile developer_tools_vendor --out-dir /tmp/packs
org-brain-generator qset-ingest --db /tmp/question_sets_200k.sqlite answer_event.json
org-brain-generator qset-readiness --db /tmp/question_sets_200k.sqlite --org-id demo_org
org-brain-generator qset-explorer --db /tmp/question_sets_200k.sqlite --out-html /tmp/QUESTION_SET_EXPLORER.html
```

### 5. Virtual Fleet, Canonical Onboarding, Episode Ingest, Screen Harvesting, Multi-Source Vault Sweeping, Synthetic Persona QA, Pre-Action Co-Pilot, Entity Extraction, Delta Sync, Portfolio Vector+Graph Brain, Computer-Use Journeys, Obsidian Vault, Edge Export, and MCP Commands (`21`)
```bash
org-brain-generator org-fleet-build --db /tmp/virtual_org_fleet.sqlite --count 1000
org-brain-generator org-fleet-export-tree --db /tmp/virtual_org_fleet.sqlite --org-id org_0 --out-dir /tmp/org_tree
org-brain-generator org-fleet-export-shards --db /tmp/virtual_org_fleet.sqlite --out-dir /tmp/shards --shard-size 100
org-brain-generator org-fleet-bench --db /tmp/virtual_org_fleet.sqlite
org-brain-generator canonical-search --org-db /tmp/org_testbed.sqlite --query "Pittsburgh" --tier real_public_smb
org-brain-generator onboard-canonical-org --org-db /tmp/org_testbed.sqlite --qset-db /tmp/question_sets_200k.sqlite --org-id smb::SAMPLE_01 --out-dir /tmp/onboarded --smoke-test
org-brain-generator export-edge-bundle --org-db /tmp/org_testbed.sqlite --qset-db /tmp/question_sets_200k.sqlite --org-id smb::SAMPLE_01 --out /tmp/edge_bundle.json
org-brain-generator export-vault --records-json /tmp/records.json --out-dir /tmp/obsidian_vault
org-brain-generator import-vault /tmp/obsidian_vault
org-brain-generator ingest-episode /tmp/episode_notes.md --episode-id ep_q4_review --source-ref urn:doc:q4_review --valid-from 2026-10-01T00:00:00Z
org-brain-generator extract-entities /tmp/episode_notes.md --doc-id doc_q4_review --source-ref urn:doc:q4_review --out /tmp/entity_graph.json
org-brain-generator diff-snapshots --base /tmp/snap_v1.json --target /tmp/snap_v2.json --out /tmp/delta_001.json
org-brain-generator diff-snapshots --verify-chain /tmp/delta_001.json /tmp/delta_002.json
org-brain-generator build-portfolio-brain --manifest /tmp/public_repos.json --db /tmp/portfolio_brain.sqlite
org-brain-generator query-portfolio-brain --db /tmp/portfolio_brain.sqlite --query "hybrid vector graph mcp memory" --top-k 5 --min-confidence 70
org-brain-generator plan-computer-use-journey --viewport desktop --usable-confidence 70 --out /tmp/cu_plan.json
org-brain-generator run-computer-use-journey --plan /tmp/cu_plan.json --out-dir /tmp/cu_run --mode http_and_cli_probe
org-brain-generator harvest-screen-episode --input /tmp/screen_dump.txt --capture-id cap_01 --source-ref urn:capture:window_01 --fencing-token 1 --usable-confidence 70 --out /tmp/screen_receipt.json
org-brain-generator evaluate-pre-action --action "Click Send $129 Priority Dispatch Quote (2 hours)" --screen-text "Line item: $129" --governing-text "Priority dispatch fee is $129 within 2 hours." --usable-confidence 70 --out /tmp/pre_action.json
org-brain-generator sweep-computer-use-vault --manifest /tmp/vault_manifest.json --usable-confidence 70 --out /tmp/vault_sweep_receipt.json
org-brain-generator evaluate-persona-qa --target-surface urn:surface:onboarding --personas-json /tmp/persona_runs.json --usable-confidence 70 --out /tmp/persona_qa_receipt.json
org-brain-generator serve-mcp --transport stdio
org-brain-generator serve-mcp --transport http --host 127.0.0.1 --port 8765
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
