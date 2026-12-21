# org-brain-generator

Pure-stdlib, MIT-licensed, domain-agnostic Python package that turns a single declarative blueprint JSON (`universal.org_brain_blueprint.v1`) into a complete, self-contained Org Brain workspace across 6 composable architecture axes (from full-local air-gapped SQLite to edge-serverless to sovereign self-hosted), plus an executable 6-case adversarial smoke-test harness.

## Guarantees

- Pure Python 3.10+ standard library only: zero third-party dependencies, zero local model daemon calls, zero loopback inference endpoint fallbacks, and zero network calls.
- Configuration Settings Grid (`config/generator_grid.json`) governs all numeric limits, default ports, chunk sizes, TTLs, retry counts, namespace limits, vector dimensions, composable axis rules, presets, and SHA-256 banned-token digests (`ORG_BRAIN_GEN_GRID_PATH` override supported).
- Three validated grid regimes: `default`, `strict_enterprise`, and `minimal_local`.
- Six static conformance gates (`ZeroHardcodedValuesAstGate`, `DomainAgnosticNamingGate`, `ZeroEmDashGate`, `AbsoluteHomePathGate`, `StdlibOnlyImportGate`, and `SecretFirewallGate`).
- Emits `plugin_manifest.json` (`universal.plugin_manifest.v1`), `handshake_contract.json`, and `PROVIDER_ADAPTERS.md` (env-var slot names only, zero values, cloud-first routing with deterministic zero-LLM fallback).

## Composable Architecture Axes

| Axis | Supported Choices |
| --- | --- |
| `storage_backend` | `sqlite_fts5_local`, `edge_sql_object_kv`, `postgres_pgvector`, `libsql_turso`, `qdrant_plus_sql` |
| `graph_backend` | `sqlite_recursive_cte`, `edge_sql_recursive_cte`, `postgres_recursive_cte`, `embedded_property_graph`, `external_graph_db` |
| `embedding_backend` | `deterministic_lexical_only`, `edge_managed_embed`, `cloud_api_embed`, `managed_cloud_bedrock_slot`, `precomputed_vector_import` |
| `inference_provider` | `deterministic_zero_llm`, `edge_managed_ai`, `cloud_frontier_api_slot`, `cloud_managed_bedrock_slot`, `openai_compat_https_slot` |
| `queue_backend` | `inline_sync`, `sqlite_poll_queue`, `edge_async_queue_dlq`, `external_broker_slot` |
| `handshake_and_auth` | `none_loopback`, `scoped_api_key_slots`, `tenant_handshake_v1` |

## Built-In Presets (7)

| Preset | Storage | Inference | Auth |
| --- | --- | --- | --- |
| `solo_local_sqlite` | `sqlite_fts5_local` | `deterministic_zero_llm` | `none_loopback` |
| `edge_serverless_stack` | `edge_sql_object_kv` | `edge_managed_ai` | `tenant_handshake_v1` |
| `self_hosted_sovereign` | `postgres_pgvector` | `openai_compat_https_slot` | `scoped_api_key_slots` |
| `multi_tenant_agency_fleet` | `libsql_turso` | `cloud_managed_bedrock_slot` | `tenant_handshake_v1` |
| `research_verification_brain` | `qdrant_plus_sql` | `cloud_frontier_api_slot` | `scoped_api_key_slots` |
| `hybrid_local_plus_edge_sync` | `edge_sql_object_kv` | `edge_managed_ai` | `tenant_handshake_v1` |
| `zero_llm_airgapped_catalog` | `sqlite_fts5_local` | `deterministic_zero_llm` | `none_loopback` |

## CLI Usage

```bash
# List all 7 built-in preset blueprints and regime compatibility
org-brain-generator list-presets --regime default

# Explore composable axes plus valid and rejected sample combinations
org-brain-generator matrix-combos --regime default

# Validate a declarative blueprint JSON file
org-brain-generator validate-blueprint examples/blueprints/solo_local_sqlite.json --regime default

# Generate a runnable workspace with optional mix-and-match axis overrides
org-brain-generator generate --preset edge_serverless_stack --out-dir ./out-edge --regime default
org-brain-generator generate --preset solo_local_sqlite --out-dir ./out-mix --storage postgres_pgvector --graph postgres_recursive_cte --embedding cloud_api_embed --inference cloud_frontier_api_slot --queue external_broker_slot --auth scoped_api_key_slots

# Execute all 6 adversarial smoke tests against any generated workspace
org-brain-generator smoke-test ./out-edge --out ./out-edge-smoke.json

# Inspect active grid parameters, constraints, and ledger state
org-brain-generator grid-status --regime strict_enterprise
```

## Adversarial Smoke Suite

Running `org-brain-generator smoke-test <generated_dir>` executes the generated `brain_runtime.py` against a temporary SQLite database and verifies:

1. Multi-namespace ingest and lexical FTS5 recall (exact phrase, prefix wildcard, and bidirectional synonym expansion).
2. Cross-tenant isolation leak check (unique sentinel in `tenant_beta` yields `0` hits from `tenant_alpha`), read-only `commons` write denial, and shared `commons` read visibility.
3. Secret firewall fail-closed rejection of a dynamically assembled synthetic token pattern.
4. SCD2 history revision closing the prior active row (`is_current=0`, `effective_to` populated) while leaving `2` total rows.
5. Multi-hop recursive CTE graph traversal (`A -> B -> C` in `2` hops) with cycle safety (`A -> B -> A` terminates cleanly).
6. CRDT Lamport multi-writer monotonicity and order-independent deterministic merge with zero lost events.

## Analog Epistemic Layer (0-100, Non-Binary Reasoning)

Alongside hard fail-closed structural invariants (secret firewall, tenant partition isolation, `cannot_link` identity fence, and AST literal gates), `org-brain-generator` ships a pure-stdlib analog epistemic engine (`analog_epistemic.py` + `analog_tagging.py`):

- **`config/analog_epistemic_grid.json`** (`20` dimension sets, `140` axes, `4` regimes: `default`, `strict_audit`, `fast_triage`, `exploratory`): dual-channel `support` vs. `refutation` contentions (`0 vs 0` ignorance never collapses with `90 vs 90` conflict), echo-collapsed mention lineage, author-decayed comment aggregation, `0-100` question readiness, uncertainty intervals, anti-gaming ceilings, overlapping dominance bands, Pareto frontiers, and Brier/ECE calibration.
- **`config/analog_question_sets.json`** (`12` reusable organizational situation sets, `96` graded `0-100` questions with falsification checks, contention probes, and dependency chains).
- **`config/analog_label_taxonomy.json`** (`24` universal multi-label tags across `5` orthogonal facets carrying both `positive_terms` and `contradicting_terms`).
- **`config/embedding_router_grid.json`** (zero-dependency deterministic Blake2b `256`-dim feature-hashing embeddings offline plus swappable cloud embedding env-var slots with zero lock-in).
- **Open-Core Model & Attribution:** See [OPEN_CORE_MODEL.md](OPEN_CORE_MODEL.md) (100% free MIT self-hosted core + free hosted sandbox options), [ATTRIBUTION_AND_PRIOR_ART.md](ATTRIBUTION_AND_PRIOR_ART.md) (full prior-art and academic citations), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Combinatorial Situation, Role-Personality & Business-Fit Matrix (`situation_matrix.py`):** `64` job positions, `16` cognitive/working-style archetypes, `32` technology stacks, `80` operational situations, and `32` org profiles (`83,886,080` 5-axis contexts; stratified export builds SQLite FTS5 catalogs of paired explicit + implicit `0-100` questions), plus analog context diffs and business-fit prioritization blending modeled priors with measured outcome feedback.
- **120.8B-Context Multi-Probe Question-Set Factory & Closed-Loop Adaptation Engine (`question_set_engine.py`):** Extends the 5 core axes with `10` universal question families (`epistemic_baseline`, `incentive_and_conflict`, `dependency_and_blast_radius`, `measurement_and_falsifier`, `constraint_and_reversibility`, `execution_and_owner_clarity`, `external_and_compliance_shift`, `adaptation_and_learning_loop`, `resilience_and_recovery_time`, `handoff_and_interface_contract`), `12` lifecycle stages, and `12` system topologies (`120,795,955,200` addressable question-set contexts via collision-free coprime mixed-radix bijection; default stratified catalog builds `200,000` uniquely hashed question sets and `600,000` explicit + implicit + falsifier probes in SQLite FTS5). Closes the Ask -> Answer -> Contention -> Follow-Up -> Readiness loop with immutable append-only `0-100` answer events, inter-role disagreement detection, expected-information-gain batch selection, round-trip JSON/Markdown interview packs, and an offline interactive HTML explorer.
- **Virtual Organization Fleet & Canonical Multi-Tier Onboarding Bridge (`virtual_org_factory.py` + `canonical_bridge.py`):** Generates synthetic multi-department enterprise fleets (`5,000+` organizations, workstations, virtual drives, SaaS snapshots, and seeded inter-role contradictions with `100%` recall/precision benchmark verification) and onboards any `canonical_org_id` from multi-tier organization catalogs into a validated 6-axis workspace, separated `universal.tenant_context_envelope.v1` metadata envelope, and tailored `qset-pack` interview pack.
- **Hosted Edge Vault Bulk-Upsert Upgrade Pipe (`edge_exporter.py`):** Exports any local `canonical_org_id` (with optional `qset-db` adaptive interrogatories) or generated Org Brain workspace into a `POST /api/v1/scoped-records/bulk-upsert`-compatible JSON bundle (`universal.edge_vault_upsert_bundle.v1`). Baseline facts and verified architecture controls export as `approved`, while seeded contradictions, bitemporal claim discrepancies, and pending interrogatory probes export as `draft` so `HOLD_PENDING_DRAFT` activates immediately inside a `hosted_edge_vault`, paired with grid-governed `tier_fit_recommendation` (`free_sandbox`, `pro`, `team_ops`, `agency`) and env-var-only upload instructions (`MANAGED_EDGE_ENDPOINT_URL`, `TELEION_API_KEY`).

```bash
org-brain-generator analog-dimensions
org-brain-generator analog-question-sets
org-brain-generator analog-tag record.json --regime strict_audit
org-brain-generator analog-rank candidates.json --regime exploratory
org-brain-generator situation-stats
org-brain-generator situation-generate --count 3600 --sqlite-out ./situations.sqlite
org-brain-generator situation-prioritize business_profile.json --top-k 10
org-brain-generator qset-stats
org-brain-generator qset-build --db ./question_sets_200k.sqlite --count 200000
org-brain-generator qset-search --db ./question_sets_200k.sqlite --query "rollback OR contention"
org-brain-generator qset-pack --db ./question_sets_200k.sqlite --org-id my_org --org-profile developer_tools_vendor --stage rapid_scale --topology multi_tenant_saas_core --out-dir ./packs
org-brain-generator qset-ingest --db ./question_sets_200k.sqlite answer_event.json
org-brain-generator qset-readiness --db ./question_sets_200k.sqlite --org-id my_org
org-brain-generator qset-explorer --db ./question_sets_200k.sqlite --out-html ./QUESTION_SET_EXPLORER_200K.html
org-brain-generator org-fleet-build --db ./virtual_org_fleet_5000.sqlite --count 5000
org-brain-generator org-fleet-export-tree --db ./virtual_org_fleet_5000.sqlite --org-id org_0 --out-dir ./tree_out
org-brain-generator org-fleet-export-shards --db ./virtual_org_fleet_5000.sqlite --out-dir ./shards --shard-size 100
org-brain-generator org-fleet-bench --db ./virtual_org_fleet_5000.sqlite
org-brain-generator canonical-search --org-db ./org_testbed.sqlite --query "Pittsburgh" --limit 10
org-brain-generator onboard-canonical-org --org-db ./org_testbed.sqlite --qset-db ./question_sets_200k.sqlite --org-id smb::SAMPLE_01 --out-dir ./onboarded --smoke-test
org-brain-generator export-edge-bundle --org-db ./org_testbed.sqlite --qset-db ./question_sets_200k.sqlite --org-id smb::SAMPLE_01 --out ./edge_bundle.json
org-brain-generator export-edge-bundle --workspace-dir ./out-edge --out ./workspace_edge_bundle.json
org-brain-generator export-vault --records-json ./signals.json --out-dir ./obsidian_vault --title "Ops Analog Vault"
org-brain-generator import-vault ./obsidian_vault
org-brain-generator ingest-episode ./episode_notes.md --episode-id ep_q4_review --source-ref urn:doc:q4_review --valid-from 2026-10-01T00:00:00Z
org-brain-generator extract-entities ./episode_notes.md --doc-id doc_q4_review --source-ref urn:doc:q4_review --out ./entity_graph.json
org-brain-generator diff-snapshots --base ./snap_v1.json --target ./snap_v2.json --out ./delta_001.json
org-brain-generator diff-snapshots --verify-chain ./delta_001.json ./delta_002.json
org-brain-generator build-portfolio-brain --manifest ./public_repos.json --db ./portfolio_brain.sqlite
org-brain-generator query-portfolio-brain --db ./portfolio_brain.sqlite --query "hybrid vector graph mcp memory" --top-k 5 --min-confidence 70
org-brain-generator plan-computer-use-journey --viewport desktop --usable-confidence 70 --out ./journey_plan.json
org-brain-generator run-computer-use-journey --plan ./journey_plan.json --out-dir ./cu_artifacts --mode http_and_cli_probe
org-brain-generator harvest-screen-episode --input ./screen_dump.txt --capture-id cap_01 --source-ref urn:capture:window_01 --fencing-token 1 --usable-confidence 70 --out ./screen_receipt.json
org-brain-generator evaluate-pre-action --action "Click Send $129 Priority Dispatch Quote (2 hours)" --screen-text "Line item: $129" --governing-text "Priority dispatch fee is $129 within 2 hours." --usable-confidence 70 --out ./pre_action.json
org-brain-generator serve-mcp
```

## Bidirectional Markdown and Obsidian Vault Sync

`obsidian_vault.py` and `config/obsidian_vault_grid.json` export and re-import organizational context records as plain Markdown notes (`notes/*.md`, `INDEX.md`, `VAULT_RECEIPT.json`) preserving 0-100 analog frontmatter (`confidence_0_100`, `strength_0_100`, `freshness_0_100`, `authority_0_100`, `contention_0_100`), Obsidian `[[wikilink]]` graph edges, fail-closed `SecretFirewallGate` scrubbing, and per-file SHA-256 tamper verification.

## Bi-Temporal Episode Provenance and Structured Table Ingest

`episode_ingest.py` and `config/episode_ingest_grid.json` deterministically extract Markdown pipe tables, CSV/TSV blocks, HTML `<table><tr><th>/<td>` blocks (with provenance spans and column alias mapping), and prose statements into bi-temporal `0-100` episode atoms (`valid_from`, `valid_to`, `recorded_at`, `confidence_0_100`, `signal_strength_0_100`, `freshness_0_100`, `structured_fields`, `atom_sha256`) guarded by `SecretFirewallGate` and sealed with an immutable `episode_sha256` receipt (`universal.bitemporal_episode_receipt.v1`).

## Analog Entity, Threshold, and Cross-Span Contention Graph Extractor

`entity_extractor.py` and `config/entity_extraction_grid.json` extract typed `0-100` analog entities (`metric_threshold`, `currency_amount`, `duration_sla`, `iso_date`, `actor_role`, `system_component`, `reference_link`), build typed subject-metric and reference edges (`governs_threshold`, `references_target`, `contradicts_threshold`), score cross-span numeric and temporal contentions (`contention_0_100`), enforce fail-closed cloud-only HTTPS endpoint guards blocking local loopback inference daemons, and seal RFC 8785 JCS `extraction_sha256` receipts (`universal.analog_entity_graph_receipt.v1`).

## Multi-Workspace Incremental Delta Sync and RFC 8785 Hash Chains

`delta_sync.py` and `config/delta_sync_grid.json` diff multi-workspace organizational snapshots into minimal, tamper-evident incremental delta packs (`universal.workspace_delta_pack.v1`) with per-axis `0-100` analog drift alerts (`analog_drift_alert_threshold_0_100`), fail-closed `SecretFirewallGate` scrubbing, deterministic `apply_delta_pack` verification, and multi-hop RFC 8785 JCS SHA-256 chain validation (`verify_delta_chain`, `diff-snapshots`, and MCP tool `diff_workspace_snapshots`).

## 384-d Hybrid Vector DB and Typed Property Graph Portfolio Org Brain (70% Default Usable Confidence)

`portfolio_brain.py` and `config/portfolio_brain_grid.json` build and query a pure-stdlib SQLite `384-d` dense Vector DB (`portfolio_vectors`), FTS5 BM25 lexical index (`portfolio_fts`), and Typed Property Graph DB (`portfolio_graph_nodes` across `repository`, `file_artifact`, `use_case`, `domain_cluster`, `surface_primitive`; `portfolio_graph_edges` across `contains_file`, `solves_use_case`, `has_domain_affinity`, `exposes_surface`, `composes_with_repo` [`synergy_0_100`], and `overlaps_scope_contention` [`contention_0_100`]). Every node, edge, and Reciprocal Rank Fusion + 1-hop graph query result emits a continuous `0-100` analog confidence vector (`confidence_0_100`, `semantic_affinity_0_100`, `lexical_affinity_0_100`, `signal_strength_0_100`, `freshness_0_100`, `contention_0_100`) with zero binary epistemic verdict booleans and a **`70%` (`70/100`) Default Usable Confidence** floor (`default_usable_confidence_0_100: 70` in `config/generator_grid.json` and `config/portfolio_brain_grid.json`, continuously configurable `0-100`).

## Computer-Use Visual and Startup-to-Finish Journey Engine

`computer_use_harness.py` and `config/computer_use_grid.json` compile and execute end-to-end Startup-to-Finish journeys across CLI cold-start generation, adversarial smoke verification, loopback Streamable HTTP `/mcp/v1` JSON-RPC 2.0 handshakes, and visual browser Computer-Use interactions (`dry_run_plan`, `http_and_cli_probe`, and `live_playwright` subprocess execution with Set-of-Mark `[1..N]` bounding-box overlays, cursor crosshairs, `(x, y)` clicks, `70%` usable-confidence range-slider drags, DOM horizontal-overflow telemetry, and JS console-error tracking). Every step and journey emits continuous `0-100` analog confidence vectors (`default_usable_confidence_0_100: 70`), hash-chained RFC 8785 JCS `computer_use_tape.jsonl` step tapes, and fail-closed `human_handoff_required` halts whenever any CAPTCHA, Turnstile, hCaptcha, reCAPTCHA, or MFA challenge is detected.

## Zero-API Computer-Use Screen, DOM, and Table Harvester

`screen_harvester.py` and `config/screen_harvester_grid.json` (`harvest-screen-episode` CLI and `harvest_screen_episode` MCP tool) transform noisy desktop, browser, OCR, and clipboard captures into PII-scrubbed (`OS-14` credential, email, national ID, and Luhn account-number redaction), bi-temporally anchored `0-100` analog Org Brain signals. Signals are partitioned continuously around the `70%` (`70/100`) Default Usable Confidence floor (`usable_signals` vs `manifold_retained_signals` with prompt-injection hazard penalties and fail-closed `human_handoff_required` pauses on authentication/challenge screens) and sealed with canonical RFC 8785 JCS SHA-256 receipts (`universal.computer_use_screen_harvest_receipt.v1`).

## Pre-Action 70% Analog Confidence Co-Pilot Gate

`pre_action_copilot.py` and `config/pre_action_copilot_grid.json` (`evaluate-pre-action` CLI and `evaluate_pre_action` MCP tool) evaluate a proposed Computer-Use UI action and captured on-screen modal/DOM text against governing Org Brain context signals before an autonomous click executes. The gate computes continuous `0-100` `signal_alignment_0_100`, `contention_0_100` (quantitative `$USD`/duration/threshold clashes plus restrictive-vs-permissive polarity clashes), `screen_hygiene_0_100` (prompt-injection hazard and OS-14 secret redaction penalties), and `pre_action_confidence_0_100` relative to the `70%` (`70/100`) Default Usable Confidence floor, sealing canonical RFC 8785 JCS SHA-256 receipts (`universal.computer_use_pre_action_receipt.v1`).

## Public-Footprint Digital Clone Synthesizer, Explicit Transition Table, and Analog Artifact Classifier (v0.13.0)

`public_footprint_clone.py` and `config/public_footprint_clone_grid.json` (`synthesize-public-clone`, `classify-org-artifact`, `run-clone-trial` CLI commands and `synthesize_public_clone`, `classify_org_artifact`, `evaluate_explicit_transition` MCP tools) build a skeletal `0-100` analog Org Brain from public web footprints (HTML, HTTP headers, JSON-LD) and public registry records, route paired explicit discovery questions (ranked by Expected Information Gain) and implicit background classification questions across `edge_agent_loop`, `managed_cloud_loop`, or `hybrid_dual_loop`, classify both full files and metadata-only stubs across `8` universal artifact classes with continuous `canonical_vs_draft_0_100` scoring, and govern all onboarding transitions (`adopt_existing_clone`, `start_from_template`, `crawl_public_footprint`) via an explicit declarative transition table with RFC 8785 JCS SHA-256 receipts (zero implicit state machines).

## Non-Linear Persistent Discovery Pool, 6-Axis Assertions, and Deterministic Security (v0.14.0)

`discovery_pool.py` and `config/non_linear_discovery_pool_grid.json` (`plan-discovery-pool`, `reconcile-assertions` CLI commands and `plan_non_linear_discovery_pool`, `reconcile_competing_assertions` MCP tools) replace rigid linear workflows with an independently executable concurrent discovery pool prioritized via `P(q) = (V(q) * I(q) * R(q) * U(q)) / (C(q) + eps)` across `12` formal question families and `8` recursive signal-triggered discovery rules. Every assertion carries `6` continuous `0-100` uncertainty axes (`confidence`, `source_authority`, `freshness`, `independent_corroboration`, `entity_resolution`, `operational_relevance`), explicit `unknown_unobserved` separation from `0`, non-destructive competing-assertion preservation, `5` customer-controlled document retention modes (`reference_only` through `full_document`), Brier/ECE calibration metrics, and fail-closed deterministic authorization scope gates.

## Verification

```bash
PYTHONPATH=src python3 -m pytest -q
skill-meta-linter lint . --regime strict
```

## License

MIT License. See [LICENSE](LICENSE).
