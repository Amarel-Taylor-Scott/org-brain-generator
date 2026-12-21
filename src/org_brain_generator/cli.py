"""Command-line interface for org-brain-generator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .analog_epistemic import (
    AnalogConfigError,
    evaluate_calibration,
    evaluate_contention,
    list_dimension_sets,
    load_analog_grid,
    rank_candidates,
    score_profile,
    score_question,
    validate_analog_payload,
)
from .analog_tagging import (
    build_embedding_slot_plan,
    embed_text_deterministic,
    list_question_sets,
    load_embedding_router_grid,
    load_label_taxonomy,
    load_question_sets,
    select_question_sets_for_text,
    tag_and_label_analog,
)
from .blueprint import (
    BlueprintValidationError,
    apply_blueprint_overrides,
    list_matrix_combos,
    list_presets,
    load_blueprint,
    load_preset_raw,
    validate_blueprint,
)
from .generator import generate_workspace
from .grid_runtime import GridValidationError, load_config, load_grid
from .mcp_server import serve_http, serve_stdio
from .question_set_engine import (
    build_question_set_catalog,
    compute_org_readiness_profile,
    compute_universe_summary,
    export_explorer_html,
    export_interview_pack,
    ingest_analog_answer,
    search_question_sets,
)
from .situation_matrix import (
    compare_contexts,
    describe_matrix_universe,
    export_catalog_sqlite,
    generate_situation_catalog,
    prioritize_for_business,
)
from .smoke_tester import run_smoke_test, write_smoke_report
from .virtual_org_factory import (
    build_virtual_org_fleet,
    export_sharded_drive_packs,
    export_virtual_drive_tree,
    run_contention_benchmark,
)
from .canonical_bridge import (
    onboard_canonical_org,
    search_canonical_orgs,
)
from .delta_sync import (
    apply_delta_pack,
    diff_workspace_snapshots,
    load_delta_sync_grid,
    verify_delta_chain,
)
from .edge_exporter import export_edge_bundle
from .entity_extractor import extract_analog_entities_and_edges, load_entity_extraction_grid
from .episode_ingest import ingest_bitemporal_episode, load_episode_ingest_grid
from .obsidian_vault import export_obsidian_vault, import_obsidian_vault
from .portfolio_brain import (
    build_portfolio_org_brain,
    load_portfolio_brain_grid,
    query_portfolio_org_brain,
)
from .computer_use_harness import (
    compile_startup_to_finish_journey,
    load_computer_use_grid,
    run_computer_use_journey,
)
from .screen_harvester import (
    harvest_screen_capture,
    load_screen_harvester_grid,
)
from .pre_action_copilot import (
    evaluate_pre_action_confidence,
    load_pre_action_copilot_grid,
)
from .vault_sweeper import (
    evaluate_synthetic_qa_personas,
    load_vault_sweeper_grid,
    sweep_computer_use_vault,
)
from .public_footprint_clone import (
    classify_org_artifact,
    evaluate_explicit_transition,
    load_public_clone_grid,
    run_clone_refinement_trial,
    synthesize_public_clone,
)
from .discovery_pool import (
    load_discovery_pool_grid,
    plan_non_linear_discovery_pool,
    reconcile_competing_assertions,
)


def _emit_json(payload: object, indent: int) -> None:
    print(json.dumps(payload, indent=indent))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="org-brain-generator",
        description="Generate self-contained, tenant-isolated Org Brain workspaces from declarative blueprints.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-presets", help="List built-in preset blueprints.")
    p_list.add_argument("--regime", default=None, help="Grid regime override.")

    p_matrix = sub.add_parser(
        "matrix-combos",
        help="List composable stack axes plus sample valid and rejected combinations.",
    )
    p_matrix.add_argument("--regime", default=None, help="Grid regime override.")
    p_matrix.add_argument("--limit", type=int, default=None, help="Max sample entries per bucket.")

    p_val = sub.add_parser("validate-blueprint", help="Validate a blueprint JSON file.")
    p_val.add_argument("blueprint", help="Path to blueprint JSON file.")
    p_val.add_argument("--regime", default=None, help="Grid regime override.")

    p_gen = sub.add_parser("generate", help="Generate a runnable Org Brain workspace.")
    src_group = p_gen.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--preset", help="Built-in preset name.")
    src_group.add_argument("--blueprint", help="Path to declarative blueprint JSON file.")
    p_gen.add_argument("--out-dir", required=True, help="Output directory for generated workspace.")
    p_gen.add_argument("--regime", default=None, help="Grid regime override.")
    p_gen.add_argument("--storage", default=None, help="Override storage_backend axis.")
    p_gen.add_argument("--graph", default=None, help="Override graph_backend axis.")
    p_gen.add_argument("--embedding", default=None, help="Override embedding_backend axis.")
    p_gen.add_argument("--inference", default=None, help="Override inference_provider axis.")
    p_gen.add_argument("--queue", default=None, help="Override queue_backend axis.")
    p_gen.add_argument("--auth", default=None, help="Override handshake_and_auth axis.")

    p_smoke = sub.add_parser("smoke-test", help="Run adversarial smoke tests on a generated directory.")
    p_smoke.add_argument("generated_dir", help="Path to generated workspace directory.")
    p_smoke.add_argument("--out", default=None, help="Optional JSON report output path.")
    p_smoke.add_argument("--regime", default=None, help="Grid regime override.")

    p_grid = sub.add_parser("grid-status", help="Inspect active configuration settings grid.")
    p_grid.add_argument("--regime", default=None, help="Grid regime override.")

    p_dims = sub.add_parser("analog-dimensions", help="List declared 0-100 analog dimension sets.")
    p_dims.add_argument("--analog-grid", default=None, help="Optional analog grid JSON path.")

    p_cont = sub.add_parser("analog-contention", help="Evaluate dual-channel contention JSON.")
    p_cont.add_argument("input_json", help="Path to contention payload JSON.")
    p_cont.add_argument("--regime", default=None, help="Analog regime override.")
    p_cont.add_argument("--analog-grid", default=None, help="Optional analog grid JSON path.")

    p_q = sub.add_parser("analog-question", help="Score an interrogatory question analogly.")
    p_q.add_argument("input_json", help="Path to question payload JSON.")
    p_q.add_argument("--regime", default=None, help="Analog regime override.")
    p_q.add_argument("--analog-grid", default=None, help="Optional analog grid JSON path.")

    p_score = sub.add_parser("analog-score", help="Score a single entity profile analogly.")
    p_score.add_argument("input_json", help="Path to entity profile JSON.")
    p_score.add_argument("--regime", default=None, help="Analog regime override.")
    p_score.add_argument("--analog-grid", default=None, help="Optional analog grid JSON path.")

    p_rank = sub.add_parser("analog-rank", help="Rank candidates with intervals and Pareto frontier.")
    p_rank.add_argument("input_json", help="Path to candidates JSON.")
    p_rank.add_argument("--regime", default=None, help="Analog regime override.")
    p_rank.add_argument("--analog-grid", default=None, help="Optional analog grid JSON path.")

    p_cal = sub.add_parser("analog-calibrate", help="Compute Brier Skill, ECE, and sharpness.")
    p_cal.add_argument("input_json", help="Path to calibration observations JSON.")
    p_cal.add_argument("--regime", default=None, help="Analog regime override.")
    p_cal.add_argument("--analog-grid", default=None, help="Optional analog grid JSON path.")

    p_qsets = sub.add_parser("analog-question-sets", help="List or inspect reusable 0-100 question sets.")
    p_qsets.add_argument("--set-id", default=None, help="Optional question set ID for full detail.")

    p_emb = sub.add_parser("analog-embed", help="Compute offline deterministic vector and embedding slot info.")
    p_emb.add_argument("input_json", help="Path to JSON containing 'text' and optional 'backend_id'.")

    p_tag = sub.add_parser("analog-tag", help="Assign dual-channel 0-100 analog labels and question routes.")
    p_tag.add_argument("input_json", help="Path to JSON containing 'record_id', 'text', optional 'existing_tags'.")
    p_tag.add_argument("--regime", default=None, help="Analog regime override.")

    p_route = sub.add_parser("analog-route-questions", help="Route free-text situation to top-k question sets.")
    p_route.add_argument("input_json", help="Path to JSON containing 'text' and optional 'top_k'.")

    sub.add_parser("situation-stats", help="Show role/personality/stack/situation combinatorial universe size.")

    p_sgen = sub.add_parser("situation-generate", help="Generate stratified situations and explicit/implicit questions.")
    p_sgen.add_argument("--count", type=int, default=None, help="Target situation count (2 questions each).")
    p_sgen.add_argument("--sqlite-out", default=None, help="Optional SQLite FTS5 export path.")
    p_sgen.add_argument("--json-out", default=None, help="Optional JSON catalog export path.")

    p_scmp = sub.add_parser("situation-compare", help="Compute analog deltas and friction between two contexts.")
    p_scmp.add_argument("input_json", help="Path to JSON containing 'context_a' and 'context_b'.")

    p_spri = sub.add_parser("situation-prioritize", help="Prioritize situations and questions for a business profile.")
    p_spri.add_argument("input_json", help="Path to JSON business profile and optional 'outcome_feedback'.")
    p_spri.add_argument("--top-k", type=int, default=None, help="Maximum prioritized items to return.")

    sub.add_parser("qset-stats", help="Show multi-probe question-set addressable universe.")

    p_qb = sub.add_parser("qset-build", help="Build a 100K+ SQLite FTS5 multi-probe question-set catalog.")
    p_qb.add_argument("--db", required=True, help="Output SQLite FTS5 path.")
    p_qb.add_argument("--count", type=int, default=None, help="Target question sets (default from grid).")

    p_qs = sub.add_parser("qset-search", help="Search the question-set FTS5 catalog.")
    p_qs.add_argument("--db", required=True, help="SQLite FTS5 catalog path.")
    p_qs.add_argument("--query", required=True, help="FTS5 query string.")
    p_qs.add_argument("--org-profile", default=None, help="Optional org_profile_id filter.")
    p_qs.add_argument("--family", default=None, help="Optional family_id filter.")
    p_qs.add_argument("--stage", default=None, help="Optional stage_id filter.")
    p_qs.add_argument("--limit", type=int, default=None, help="Max results.")

    p_qi = sub.add_parser("qset-ingest", help="Ingest an analog 0-100 answer event and update contention.")
    p_qi.add_argument("--db", required=True, help="SQLite FTS5 catalog path.")
    p_qi.add_argument("input_json", help="Answer payload JSON path.")

    p_qr = sub.add_parser("qset-readiness", help="Compute 0-100 org readiness profile from answered sets.")
    p_qr.add_argument("--db", required=True, help="SQLite FTS5 catalog path.")
    p_qr.add_argument("--org-id", required=True, help="Target org identifier.")

    p_qp = sub.add_parser("qset-pack", help="Export an adaptive round-trip interview pack (JSON + MD).")
    p_qp.add_argument("--db", required=True, help="SQLite FTS5 catalog path.")
    p_qp.add_argument("--org-id", required=True, help="Target org identifier.")
    p_qp.add_argument("--org-profile", required=True, help="Target org_profile_id.")
    p_qp.add_argument("--out-dir", required=True, help="Directory for exported JSON + MD pack.")
    p_qp.add_argument("--stage", default=None, help="Optional lifecycle stage_id.")
    p_qp.add_argument("--topology", default=None, help="Optional system topology_id.")
    p_qp.add_argument("--stacks", default="", help="Comma-separated active stack_ids.")
    p_qp.add_argument("--roles", default="", help="Comma-separated active role_ids.")
    p_qp.add_argument("--budget", type=int, default=None, help="Number of question sets to export.")

    p_qe = sub.add_parser("qset-explorer", help="Export an offline interactive HTML question-set explorer.")
    p_qe.add_argument("--db", required=True, help="SQLite FTS5 catalog path.")
    p_qe.add_argument("--out-html", required=True, help="Output HTML file path.")
    p_qe.add_argument("--samples-per-family", type=int, default=None, help="Samples embedded per family.")

    p_fb = sub.add_parser("org-fleet-build", help="Build a synthetic virtual-enterprise fleet SQLite FTS5 catalog.")
    p_fb.add_argument("--db", required=True, help="Output SQLite FTS5 path.")
    p_fb.add_argument("--count", type=int, default=None, help="Number of synthetic companies (default from grid).")
    p_fb.add_argument("--seed", type=int, default=None, help="Optional deterministic RNG seed.")

    p_ft = sub.add_parser("org-fleet-export-tree", help="Materialize one synthetic company as a browsable Drive folder tree.")
    p_ft.add_argument("--db", required=True, help="Fleet SQLite path.")
    p_ft.add_argument("--org-id", required=True, help="Target org_id.")
    p_ft.add_argument("--out-dir", required=True, help="Output directory.")

    p_fs = sub.add_parser("org-fleet-export-shards", help="Export all companies as compressed .tar.gz virtual-drive shards.")
    p_fs.add_argument("--db", required=True, help="Fleet SQLite path.")
    p_fs.add_argument("--out-dir", required=True, help="Output directory for .tar.gz shards.")
    p_fs.add_argument("--shard-size", type=int, default=None, help="Companies per shard archive.")

    p_fbn = sub.add_parser("org-fleet-bench", help="Evaluate seeded contention recall & precision across the fleet.")
    p_fbn.add_argument("--db", required=True, help="Fleet SQLite path.")

    p_cs = sub.add_parser("canonical-search", help="Search or list organizations in a canonical multi-tier testbed SQLite DB.")
    p_cs.add_argument("--org-db", required=True, help="Canonical org testbed SQLite path.")
    p_cs.add_argument("--query", default=None, help="Optional FTS5 search query.")
    p_cs.add_argument("--tier", default=None, help="Optional source_tier filter.")
    p_cs.add_argument("--limit", type=int, default=None, help="Max results.")

    p_co = sub.add_parser(
        "onboard-canonical-org",
        help="Generate a runnable Org Brain workspace, context envelope, and optional interview pack for a canonical_org_id.",
    )
    p_co.add_argument("--org-db", required=True, help="Canonical org testbed SQLite path.")
    p_co.add_argument("--org-id", required=True, help="Target canonical_org_id (e.g. smb::..., sec::..., syn::...).")
    p_co.add_argument("--out-dir", required=True, help="Output directory.")
    p_co.add_argument("--qset-db", default=None, help="Optional question-set SQLite path for interview pack export.")
    p_co.add_argument("--regime", default=None, help="Optional blueprint grid regime override.")
    p_co.add_argument("--budget", type=int, default=None, help="Optional interview pack question-set count.")
    p_co.add_argument("--smoke-test", action="store_true", help="Run 6-case adversarial smoke verification on output workspace.")

    p_eb = sub.add_parser(
        "export-edge-bundle",
        help="Export a bulk-upsert hosted_edge_vault JSON bundle with draft-gated contradiction holds and tier recommendation.",
    )
    p_eb.add_argument("--org-db", default=None, help="Canonical org testbed SQLite path.")
    p_eb.add_argument("--org-id", default=None, help="Target canonical_org_id when exporting from --org-db.")
    p_eb.add_argument("--qset-db", default=None, help="Optional question-set SQLite path for pending interrogatory drafts.")
    p_eb.add_argument("--workspace-dir", default=None, help="Generated Org Brain workspace directory (alternative to --org-db/--org-id).")
    p_eb.add_argument("--out", required=True, help="Output JSON path for universal.edge_vault_upsert_bundle.v1.")
    p_eb.add_argument("--regime", default=None, help="Optional blueprint grid regime override.")
    p_eb.add_argument("--qset-budget", type=int, default=None, help="Optional pending interrogatory count when --qset-db is used.")
    p_eb.add_argument("--vault-count", type=int, default=None, help="Optional target vault count for multi-vault tier fit.")

    p_mcp = sub.add_parser(
        "serve-mcp",
        help="Run zero-dependency JSON-RPC 2.0 STDIO or loopback Streamable HTTP MCP server.",
    )
    p_mcp.add_argument(
        "--transport",
        choices=("stdio", "http"),
        default="stdio",
        help="MCP transport mode (default: stdio).",
    )
    p_mcp.add_argument("--host", default=None, help="Loopback bind host when --transport http is used.")
    p_mcp.add_argument("--port", type=int, default=None, help="Loopback bind port when --transport http is used.")

    p_ev = sub.add_parser(
        "export-vault",
        help="Export analog 0-100 context records to a Markdown/Obsidian vault with YAML frontmatter and SHA-256 receipt.",
    )
    p_ev.add_argument("--records-json", required=True, help="JSON file containing a list of analog context records.")
    p_ev.add_argument("--out-dir", required=True, help="Destination Obsidian vault directory.")
    p_ev.add_argument("--title", default="Org Brain Vault", help="Vault INDEX.md title.")
    p_ev.add_argument("--vault-grid", default=None, help="Optional obsidian_vault_grid.json path.")

    p_iv = sub.add_parser(
        "import-vault",
        help="Import a Markdown/Obsidian vault back into analog 0-100 records and wikilink edges with SHA-256 verification.",
    )
    p_iv.add_argument("vault_dir", help="Path to Markdown/Obsidian vault directory.")
    p_iv.add_argument("--skip-verify", action="store_true", help="Skip SHA-256 VAULT_RECEIPT.json verification.")
    p_iv.add_argument("--vault-grid", default=None, help="Optional obsidian_vault_grid.json path.")

    p_ie = sub.add_parser(
        "ingest-episode",
        help="Extract structured Markdown/CSV/TSV/HTML tables and prose statements into bi-temporal 0-100 episode atoms.",
    )
    p_ie.add_argument("input_path", nargs="?", default=None, help="Optional path to raw episode file.")
    p_ie.add_argument("--input", dest="input_file", default=None, help="Alternative flag for raw episode file path.")
    p_ie.add_argument("--text", default=None, help="Inline raw episode text (alternative to file path).")
    p_ie.add_argument("--episode-id", required=True, help="Unique episode identifier.")
    p_ie.add_argument("--source-ref", required=True, help="Provenance source reference key or URI.")
    p_ie.add_argument("--recorded-at", default=None, help="Optional bi-temporal recorded_at ISO-8601 UTC timestamp.")
    p_ie.add_argument("--valid-from", default=None, help="Optional bi-temporal valid_from ISO-8601 UTC timestamp.")
    p_ie.add_argument("--valid-to", default=None, help="Optional bi-temporal valid_to ISO-8601 UTC timestamp.")
    p_ie.add_argument(
        "--format",
        dest="fmt",
        default="auto",
        choices=("auto", "markdown", "csv", "tsv", "html", "prose"),
        help="Structured table extraction format (default: auto).",
    )
    p_ie.add_argument("--out", default=None, help="Optional output JSON path for immutable episode receipt.")
    p_ie.add_argument("--episode-grid", default=None, help="Optional episode_ingest_grid.json path.")

    p_ee = sub.add_parser(
        "extract-entities",
        help="Extract typed 0-100 analog entities, governing/reference edges, and cross-span threshold contentions.",
    )
    p_ee.add_argument("input_path", nargs="?", default=None, help="Optional path to raw document file.")
    p_ee.add_argument("--input", dest="input_file", default=None, help="Alternative flag for raw document file path.")
    p_ee.add_argument("--text", default=None, help="Inline raw document text (alternative to file path).")
    p_ee.add_argument("--doc-id", default="doc-1", help="Document identifier (default: doc-1).")
    p_ee.add_argument("--source-ref", default="inline", help="Provenance source reference key or URI (default: inline).")
    p_ee.add_argument(
        "--provider-mode",
        default="deterministic_stdlib",
        help="Extraction provider regime (default: deterministic_stdlib).",
    )
    p_ee.add_argument(
        "--endpoint-url",
        default=None,
        help="Optional HTTPS cloud endpoint URL when using a cloud provider regime.",
    )
    p_ee.add_argument("--out", default=None, help="Optional output JSON path for entity graph receipt.")
    p_ee.add_argument("--extraction-grid", default=None, help="Optional entity_extraction_grid.json path.")

    p_ds = sub.add_parser(
        "diff-snapshots",
        help="Export, apply, or chain-verify multi-workspace RFC 8785 JCS SHA-256 delta packs.",
    )
    p_ds.add_argument("--base", default=None, help="Base multi-workspace snapshot JSON path.")
    p_ds.add_argument("--target", default=None, help="Target multi-workspace snapshot JSON path.")
    p_ds.add_argument("--apply-delta", default=None, help="Delta pack JSON path to verify and apply onto --base.")
    p_ds.add_argument(
        "--verify-chain",
        nargs="+",
        default=None,
        help="One or more delta pack JSON files (or a single JSON array file) to verify as an RFC 8785 hash chain.",
    )
    p_ds.add_argument("--prev-chain-hash", default=None, help="Optional prior chain_sha256 digest (or genesis hash for --verify-chain).")
    p_ds.add_argument("--pack-id", default=None, help="Optional deterministic pack_id override.")
    p_ds.add_argument("--out", default=None, help="Optional output JSON path.")
    p_ds.add_argument("--delta-grid", default=None, help="Optional delta_sync_grid.json path.")

    p_pb = sub.add_parser(
        "build-portfolio-brain",
        help="Build a SQLite 384-d hybrid vector DB, FTS5 BM25 index, and 0-100 typed property graph from a repository portfolio manifest.",
    )
    p_pb.add_argument("--manifest", required=True, help="Path to JSON or JSONL repository portfolio manifest.")
    p_pb.add_argument("--db", required=True, help="Output SQLite portfolio Org Brain database path.")
    p_pb.add_argument("--out", default=None, help="Optional output JSON path for RFC 8785 build receipt.")
    p_pb.add_argument("--portfolio-grid", default=None, help="Optional portfolio_brain_grid.json path.")

    p_pq = sub.add_parser(
        "query-portfolio-brain",
        help="Run hybrid 384-d cosine + FTS5 BM25 RRF search and 1-hop typed property graph expansion against a portfolio Org Brain DB.",
    )
    p_pq.add_argument("--db", required=True, help="SQLite portfolio Org Brain database path.")
    p_pq.add_argument("--query", required=True, help="Natural-language or keyword search query.")
    p_pq.add_argument("--top-k", type=int, default=None, help="Maximum repositories to return.")
    p_pq.add_argument(
        "--min-confidence",
        type=float,
        default=None,
        help="Continuous 0-100 usable confidence floor (defaults to grid default_usable_confidence_0_100 = 70).",
    )
    p_pq.add_argument("--out", default=None, help="Optional output JSON path for query receipt.")
    p_pq.add_argument("--portfolio-grid", default=None, help="Optional portfolio_brain_grid.json path.")

    p_cup = sub.add_parser(
        "plan-computer-use-journey",
        help="Compile a declarative Startup-to-Finish Computer-Use visual & protocol journey plan.",
    )
    p_cup.add_argument(
        "--target-url",
        default=None,
        help="Target HTTPS or loopback base URL (defaults to grid default_target_host).",
    )
    p_cup.add_argument(
        "--skip-local-cli-mcp",
        action="store_true",
        help="Omit local CLI cold-start and loopback MCP JSON-RPC startup steps.",
    )
    p_cup.add_argument(
        "--viewport",
        default="desktop",
        choices=("desktop", "mobile"),
        help="Viewport preset regime (default: desktop).",
    )
    p_cup.add_argument(
        "--usable-confidence",
        type=float,
        default=None,
        help="Continuous 0-100 usable confidence floor (defaults to grid 70).",
    )
    p_cup.add_argument(
        "--extra-route",
        action="append",
        default=None,
        help="Optional extra relative or absolute route to navigate and audit (repeatable).",
    )
    p_cup.add_argument(
        "--record-video",
        action="store_true",
        help="Enable video capture when executed in live_playwright mode.",
    )
    p_cup.add_argument("--out", default=None, help="Optional output JSON path for journey plan.")
    p_cup.add_argument("--computer-use-grid", default=None, help="Optional computer_use_grid.json path.")

    p_cur = sub.add_parser(
        "run-computer-use-journey",
        help="Execute a Computer-Use Startup-to-Finish journey and emit hash-chained tape + 0-100 analog receipt.",
    )
    p_cur.add_argument(
        "--plan",
        default=None,
        help="Path to journey plan JSON file (when omitted, compiles a Startup-to-Finish plan automatically).",
    )
    p_cur.add_argument(
        "--target-url",
        default=None,
        help="Target HTTPS or loopback base URL when compiling plan on the fly.",
    )
    p_cur.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for computer_use_tape.jsonl, journey_receipt.json, and screenshots.",
    )
    p_cur.add_argument(
        "--mode",
        default="http_and_cli_probe",
        choices=("dry_run_plan", "http_and_cli_probe", "live_playwright"),
        help="Execution mode (default: http_and_cli_probe).",
    )
    p_cur.add_argument(
        "--skip-local-cli-mcp",
        action="store_true",
        help="Omit local CLI cold-start and loopback MCP JSON-RPC startup steps when compiling on the fly.",
    )
    p_cur.add_argument(
        "--viewport",
        default="desktop",
        choices=("desktop", "mobile"),
        help="Viewport preset regime when compiling on the fly (default: desktop).",
    )
    p_cur.add_argument(
        "--usable-confidence",
        type=float,
        default=None,
        help="Continuous 0-100 usable confidence floor (defaults to grid 70).",
    )
    p_cur.add_argument(
        "--record-video",
        action="store_true",
        help="Enable video capture when running in live_playwright mode.",
    )
    p_cur.add_argument("--out", default=None, help="Optional extra JSON output path for journey receipt.")
    p_cur.add_argument("--computer-use-grid", default=None, help="Optional computer_use_grid.json path.")

    p_hsc = sub.add_parser(
        "harvest-screen-episode",
        help="Harvest structured tables and bi-temporal 0-100% analog signals from a Computer-Use screen/DOM capture.",
    )
    hsc_src = p_hsc.add_mutually_exclusive_group(required=True)
    hsc_src.add_argument("--input", default=None, help="Path to raw screen, OCR, or DOM capture file.")
    hsc_src.add_argument("--text", default=None, help="Inline raw screen, OCR, or DOM capture text.")
    p_hsc.add_argument("--capture-id", required=True, help="Unique capture episode identifier.")
    p_hsc.add_argument("--source-ref", required=True, help="Provenance URN or window reference.")
    p_hsc.add_argument("--window-title", default="", help="Optional desktop window or browser tab title.")
    p_hsc.add_argument("--captured-at", default=None, help="Optional ISO-8601 capture timestamp.")
    p_hsc.add_argument("--valid-from", default=None, help="Optional ISO-8601 validity start timestamp.")
    p_hsc.add_argument("--valid-to", default=None, help="Optional ISO-8601 validity end timestamp.")
    p_hsc.add_argument("--fencing-token", type=int, default=1, help="Monotonic positive lease fencing token.")
    p_hsc.add_argument(
        "--usable-confidence",
        type=float,
        default=None,
        help="Continuous 0-100 usable confidence floor (defaults to grid 70).",
    )
    p_hsc.add_argument("--format", default="auto", help="Table format hint (auto, markdown, csv, tsv, html, prose).")
    p_hsc.add_argument("--out", default=None, help="Optional output JSON receipt path.")
    p_hsc.add_argument("--harvester-grid", default=None, help="Optional screen_harvester_grid.json path.")

    p_epa = sub.add_parser(
        "evaluate-pre-action",
        help="Evaluate a proposed Computer-Use UI action against governing Org Brain signals on a 0-100% analog scale.",
    )
    p_epa.add_argument("--action", required=True, help="Proposed GUI click or action description.")
    p_epa.add_argument("--screen-text", default="", help="Inline captured on-screen modal or DOM text.")
    p_epa.add_argument("--screen-file", default=None, help="Optional file path to captured on-screen text.")
    p_epa.add_argument("--signals-json", default=None, help="Optional JSON file containing array of governing signals.")
    p_epa.add_argument("--governing-text", action="append", default=None, help="Inline governing signal text (repeatable).")
    p_epa.add_argument("--action-id", default="act_01", help="Action identifier.")
    p_epa.add_argument("--source-ref", default="urn:cli:pre_action", help="Provenance URN.")
    p_epa.add_argument("--window-title", default="", help="Optional window or tab title.")
    p_epa.add_argument("--fencing-token", type=int, default=1, help="Monotonic positive lease fencing token.")
    p_epa.add_argument(
        "--usable-confidence",
        type=float,
        default=None,
        help="Continuous 0-100 usable confidence floor (defaults to grid 70).",
    )
    p_epa.add_argument("--out", default=None, help="Optional output JSON receipt path.")
    p_epa.add_argument("--copilot-grid", default=None, help="Optional pre_action_copilot_grid.json path.")

    p_scv = sub.add_parser(
        "sweep-computer-use-vault",
        help="Sweep Computer-Use files, paginated UI table frames, and demonstrated routines into 0-100 analog Org Brain nodes.",
    )
    p_scv.add_argument("--manifest", required=True, help="Path to JSON sweep manifest containing files, table_frames, and watch_demonstrations.")
    p_scv.add_argument("--sweep-id", default="sweep_01", help="Sweep identifier.")
    p_scv.add_argument("--source-ref", default="urn:cli:vault_sweep", help="Provenance URN.")
    p_scv.add_argument("--fencing-token", type=int, default=1, help="Monotonic positive lease fencing token.")
    p_scv.add_argument("--usable-confidence", type=float, default=None, help="Continuous 0-100 usable confidence floor (defaults to grid 70).")
    p_scv.add_argument("--out", default=None, help="Optional output JSON receipt path.")
    p_scv.add_argument("--sweeper-grid", default=None, help="Optional vault_sweeper_grid.json path.")

    p_epq = sub.add_parser(
        "evaluate-persona-qa",
        help="Evaluate multi-persona Computer-Use startup-to-finish QA runs on a 0-100 analog confidence scale.",
    )
    p_epq.add_argument("--target-surface", required=True, help="Target application surface or URN under test.")
    p_epq.add_argument("--personas-json", required=True, help="Path to JSON array of persona execution summaries.")
    p_epq.add_argument("--qa-run-id", default="qa_01", help="QA evaluation run identifier.")
    p_epq.add_argument("--usable-confidence", type=float, default=None, help="Continuous 0-100 usable confidence floor (defaults to grid 70).")
    p_epq.add_argument("--out", default=None, help="Optional output JSON receipt path.")
    p_epq.add_argument("--sweeper-grid", default=None, help="Optional vault_sweeper_grid.json path.")

    p_spc = sub.add_parser(
        "synthesize-public-clone",
        help="Synthesize a skeletal 0-100 analog Org Brain and explicit/implicit question sets from a public footprint JSON.",
    )
    p_spc.add_argument("entity_json", help="Path to entity footprint JSON (public_url, html_text, http_headers, registry_records).")
    p_spc.add_argument("--onboarding-path", default="crawl_public_footprint", help="adopt_existing_clone | start_from_template | crawl_public_footprint.")
    p_spc.add_argument("--execution-topology", default="hybrid_dual_loop", help="edge_agent_loop | managed_cloud_loop | hybrid_dual_loop.")
    p_spc.add_argument("--usable-confidence", type=float, default=None, help="Continuous 0-100 usable confidence floor (defaults to grid 70).")
    p_spc.add_argument("--out", default=None, help="Optional output JSON receipt path.")
    p_spc.add_argument("--clone-grid", default=None, help="Optional public_footprint_clone_grid.json path.")

    p_coa = sub.add_parser(
        "classify-org-artifact",
        help="Classify a full file or metadata-only stub across 8 universal artifact classes with 0-100 analog confidence.",
    )
    p_coa.add_argument("artifact_json", help="Path to artifact descriptor JSON (artifact_id, filename, folder_path, optional content_text).")
    p_coa.add_argument("--ingestion-mode", default="manual_metadata_stub", help="manual_full_upload | manual_metadata_stub | computer_use_sync | hybrid_ingestion.")
    p_coa.add_argument("--usable-confidence", type=float, default=None, help="Continuous 0-100 usable confidence floor (defaults to grid 70).")
    p_coa.add_argument("--out", default=None, help="Optional output JSON receipt path.")
    p_coa.add_argument("--clone-grid", default=None, help="Optional public_footprint_clone_grid.json path.")

    p_rct = sub.add_parser(
        "run-clone-trial",
        help="Run a complete explicit-transition digital clone synthesis, interrogation, and classification trial.",
    )
    p_rct.add_argument("trial_json", help="Path to trial JSON containing entity, optional simulated_answers, and optional artifacts.")
    p_rct.add_argument("--onboarding-path", default="crawl_public_footprint", help="adopt_existing_clone | start_from_template | crawl_public_footprint.")
    p_rct.add_argument("--execution-topology", default="hybrid_dual_loop", help="edge_agent_loop | managed_cloud_loop | hybrid_dual_loop.")
    p_rct.add_argument("--usable-confidence", type=float, default=None, help="Continuous 0-100 usable confidence floor (defaults to grid 70).")
    p_rct.add_argument("--out", default=None, help="Optional output JSON receipt path.")
    p_rct.add_argument("--clone-grid", default=None, help="Optional public_footprint_clone_grid.json path.")

    p_dp = sub.add_parser(
        "plan-discovery-pool",
        help="Plan a non-linear concurrent discovery pool scored by P(q) = (V*I*R*U)/(C+eps) with deterministic security scopes.",
    )
    p_dp.add_argument("pool_input_json", help="Path to JSON containing entity_id, observed_signals, optional candidate_tasks and authorized_scopes.")
    p_dp.add_argument("--representation-tier", default="public_data_twin", help="synthetic_organization | archetype_template | public_data_twin | living_organizational_brain.")
    p_dp.add_argument("--retention-mode", default="structured_assertions", help="reference_only | metadata_only | semantic_summary | structured_assertions | full_document.")
    p_dp.add_argument("--batch-size", type=int, default=None, help="Max concurrent executable tasks to emit.")
    p_dp.add_argument("--out", default=None, help="Optional output JSON receipt path.")
    p_dp.add_argument("--pool-grid", default=None, help="Optional non_linear_discovery_pool_grid.json path.")

    p_ra = sub.add_parser(
        "reconcile-assertions",
        help="Preserve competing 6-axis analog assertions without silent overwrite and emit disambiguation triggers.",
    )
    p_ra.add_argument("assertions_json", help="Path to JSON array of 6-axis assertions.")
    p_ra.add_argument("--out", default=None, help="Optional output JSON receipt path.")
    p_ra.add_argument("--pool-grid", default=None, help="Optional non_linear_discovery_pool_grid.json path.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        grid = load_grid()
        indent = int(grid.const("json_indent"))

        if args.command == "list-presets":
            cfg = grid.resolve_regime(args.regime)
            _emit_json({"regime": cfg.regime, "presets": list_presets(cfg=cfg)}, indent=indent)
            return 0

        if args.command == "matrix-combos":
            cfg = grid.resolve_regime(args.regime)
            _emit_json(list_matrix_combos(cfg=cfg, limit=args.limit), indent=indent)
            return 0

        if args.command == "validate-blueprint":
            cfg = grid.resolve_regime(args.regime)
            bp = load_blueprint(args.blueprint, cfg=cfg)
            _emit_json(
                {
                    "valid": True,
                    "regime": cfg.regime,
                    "brain_id": bp.brain_id,
                    "schema_id": bp.schema_id,
                    "composable_axes": bp.composable_axes(),
                    "namespaces": [ns.name for ns in bp.namespaces],
                },
                indent=indent,
            )
            return 0

        if args.command == "generate":
            cfg = grid.resolve_regime(args.regime)
            raw = (
                load_preset_raw(args.preset, cfg=cfg)
                if args.preset
                else json.loads(Path(args.blueprint).read_text(encoding="utf-8"))
            )
            overridden = apply_blueprint_overrides(
                raw,
                storage_backend=args.storage,
                graph_backend=args.graph,
                embedding_backend=args.embedding,
                inference_provider=args.inference,
                queue_backend=args.queue,
                handshake_and_auth=args.auth,
                cfg=cfg,
            )
            bp = validate_blueprint(overridden, cfg=cfg)
            workspace = generate_workspace(bp, args.out_dir, cfg=cfg)
            _emit_json({"ok": True, "workspace": workspace.to_dict()}, indent=indent)
            return 0

        if args.command == "smoke-test":
            cfg = load_config(regime=args.regime)
            report = run_smoke_test(args.generated_dir, cfg=cfg)
            if args.out:
                write_smoke_report(report, Path(args.out), indent=indent)
            _emit_json(report.to_dict(), indent=indent)
            return 0 if report.passed else 1

        if args.command == "grid-status":
            _emit_json(grid.summary(args.regime), indent=indent)
            return 0

        if args.command == "analog-dimensions":
            a_grid = load_analog_grid(args.analog_grid)
            _emit_json(list_dimension_sets(a_grid), indent=indent)
            return 0

        if args.command == "analog-contention":
            a_grid = load_analog_grid(args.analog_grid)
            payload = validate_analog_payload(
                json.loads(Path(args.input_json).read_text(encoding="utf-8"))
            )
            _emit_json(
                evaluate_contention(
                    contention_id=str(payload["contention_id"]),
                    support_0_100=payload.get("support_0_100"),
                    refutation_0_100=payload.get("refutation_0_100"),
                    support_mentions=payload.get("support_mentions"),
                    refutation_mentions=payload.get("refutation_mentions"),
                    comments=payload.get("comments"),
                    regime=args.regime,
                    grid=a_grid,
                ),
                indent=indent,
            )
            return 0

        if args.command == "analog-question":
            a_grid = load_analog_grid(args.analog_grid)
            payload = validate_analog_payload(
                json.loads(Path(args.input_json).read_text(encoding="utf-8"))
            )
            _emit_json(
                score_question(
                    question_id=str(payload["question_id"]),
                    dimensions=dict(payload.get("dimensions", {})),
                    abstained_with_reason=bool(payload.get("abstained_with_reason", False)),
                    has_missing_ref=bool(payload.get("has_missing_ref", False)),
                    regime=args.regime,
                    grid=a_grid,
                ),
                indent=indent,
            )
            return 0

        if args.command == "analog-score":
            a_grid = load_analog_grid(args.analog_grid)
            payload = validate_analog_payload(
                json.loads(Path(args.input_json).read_text(encoding="utf-8"))
            )
            _emit_json(
                score_profile(
                    entity_id=str(payload["entity_id"]),
                    dimensions=dict(payload.get("dimensions", {})),
                    contention=payload.get("contention"),
                    hard_invariants=payload.get("hard_invariants"),
                    regime=args.regime,
                    grid=a_grid,
                ),
                indent=indent,
            )
            return 0

        if args.command == "analog-rank":
            a_grid = load_analog_grid(args.analog_grid)
            payload = validate_analog_payload(
                json.loads(Path(args.input_json).read_text(encoding="utf-8"))
            )
            _emit_json(
                rank_candidates(
                    list(payload.get("candidates", [])),
                    regime=args.regime,
                    grid=a_grid,
                ),
                indent=indent,
            )
            return 0

        if args.command == "analog-calibrate":
            a_grid = load_analog_grid(args.analog_grid)
            payload = validate_analog_payload(
                json.loads(Path(args.input_json).read_text(encoding="utf-8"))
            )
            _emit_json(
                evaluate_calibration(
                    list(payload.get("observations", [])),
                    regime=args.regime,
                    grid=a_grid,
                ),
                indent=indent,
            )
            return 0

        if args.command == "analog-question-sets":
            _emit_json(
                list_question_sets(load_question_sets(), set_id=args.set_id),
                indent=indent,
            )
            return 0

        if args.command == "analog-embed":
            r_grid = load_embedding_router_grid()
            payload = validate_analog_payload(
                json.loads(Path(args.input_json).read_text(encoding="utf-8"))
            )
            vec = embed_text_deterministic(str(payload.get("text", "")), router_grid=r_grid)
            _emit_json(
                {
                    "backend": build_embedding_slot_plan(payload.get("backend_id"), router_grid=r_grid),
                    "vector_dim": len(vec),
                    "vector": vec,
                },
                indent=indent,
            )
            return 0

        if args.command == "analog-tag":
            payload = validate_analog_payload(
                json.loads(Path(args.input_json).read_text(encoding="utf-8"))
            )
            _emit_json(
                tag_and_label_analog(
                    record_id=str(payload["record_id"]),
                    text=str(payload.get("text", "")),
                    existing_tags=payload.get("existing_tags"),
                    router_grid=load_embedding_router_grid(),
                    taxonomy=load_label_taxonomy(),
                    question_sets=load_question_sets(),
                    analog_grid=load_analog_grid(),
                    regime=args.regime,
                ),
                indent=indent,
            )
            return 0

        if args.command == "analog-route-questions":
            payload = validate_analog_payload(
                json.loads(Path(args.input_json).read_text(encoding="utf-8"))
            )
            _emit_json(
                select_question_sets_for_text(
                    text=str(payload.get("text", "")),
                    top_k=payload.get("top_k"),
                    router_grid=load_embedding_router_grid(),
                    taxonomy=load_label_taxonomy(),
                    question_sets=load_question_sets(),
                ),
                indent=indent,
            )
            return 0

        if args.command == "situation-stats":
            _emit_json(describe_matrix_universe(), indent=indent)
            return 0

        if args.command == "situation-generate":
            cat = generate_situation_catalog(target_situations=args.count)
            result: dict[str, object] = {
                "schema_id": cat["schema_id"],
                "situation_count": cat["situation_count"],
                "question_count": cat["question_count"],
                "explicit_question_count": cat["explicit_question_count"],
                "implicit_question_count": cat["implicit_question_count"],
                "coverage": cat["coverage"],
            }
            if args.sqlite_out:
                result["sqlite_export"] = export_catalog_sqlite(cat, args.sqlite_out)
            if args.json_out:
                out_path = Path(args.json_out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(cat, indent=indent) + "\n", encoding="utf-8")
                result["json_export"] = str(out_path)
            _emit_json(result, indent=indent)
            return 0

        if args.command == "situation-compare":
            payload = validate_analog_payload(
                json.loads(Path(args.input_json).read_text(encoding="utf-8"))
            )
            _emit_json(
                compare_contexts(dict(payload["context_a"]), dict(payload["context_b"])),
                indent=indent,
            )
            return 0

        if args.command == "situation-prioritize":
            payload = validate_analog_payload(
                json.loads(Path(args.input_json).read_text(encoding="utf-8"))
            )
            _emit_json(
                prioritize_for_business(
                    dict(payload.get("business_profile", payload)),
                    outcome_feedback=payload.get("outcome_feedback"),
                    top_k=args.top_k,
                ),
                indent=indent,
            )
            return 0

        if args.command == "qset-stats":
            _emit_json(compute_universe_summary(), indent=indent)
            return 0

        if args.command == "qset-build":
            _emit_json(
                build_question_set_catalog(Path(args.db), target_sets=args.count),
                indent=indent,
            )
            return 0

        if args.command == "qset-search":
            _emit_json(
                search_question_sets(
                    Path(args.db),
                    query=args.query,
                    org_profile_id=args.org_profile,
                    family_id=args.family,
                    stage_id=args.stage,
                    limit=args.limit,
                ),
                indent=indent,
            )
            return 0

        if args.command == "qset-ingest":
            payload = validate_analog_payload(
                json.loads(Path(args.input_json).read_text(encoding="utf-8"))
            )
            _emit_json(
                ingest_analog_answer(
                    Path(args.db),
                    org_id=str(payload["org_id"]),
                    set_id=str(payload["set_id"]),
                    respondent_role=str(payload["respondent_role"]),
                    answer_summary=str(payload.get("answer_summary", "")),
                    confidence_0_100=float(payload["confidence_0_100"]),
                    strength_0_100=float(payload["strength_0_100"]),
                    freshness_0_100=float(payload["freshness_0_100"]),
                    evidence_refs=payload.get("evidence_refs"),
                ),
                indent=indent,
            )
            return 0

        if args.command == "qset-readiness":
            _emit_json(
                compute_org_readiness_profile(Path(args.db), org_id=args.org_id),
                indent=indent,
            )
            return 0

        if args.command == "qset-pack":
            stacks = [s.strip() for s in args.stacks.split(",") if s.strip()]
            roles = [r.strip() for r in args.roles.split(",") if r.strip()]
            _emit_json(
                export_interview_pack(
                    db_path=Path(args.db),
                    org_id=args.org_id,
                    org_profile_id=args.org_profile,
                    out_dir=Path(args.out_dir),
                    active_stacks=stacks,
                    active_roles=roles,
                    stage_id=args.stage,
                    topology_id=args.topology,
                    budget=args.budget,
                ),
                indent=indent,
            )
            return 0

        if args.command == "qset-explorer":
            _emit_json(
                export_explorer_html(
                    db_path=Path(args.db),
                    out_html=Path(args.out_html),
                    sample_per_family=args.samples_per_family,
                ),
                indent=indent,
            )
            return 0

        if args.command == "org-fleet-build":
            _emit_json(
                build_virtual_org_fleet(Path(args.db), count=args.count, seed=args.seed),
                indent=indent,
            )
            return 0

        if args.command == "org-fleet-export-tree":
            _emit_json(
                export_virtual_drive_tree(Path(args.db), org_id=args.org_id, out_dir=Path(args.out_dir)),
                indent=indent,
            )
            return 0

        if args.command == "org-fleet-export-shards":
            _emit_json(
                export_sharded_drive_packs(Path(args.db), out_dir=Path(args.out_dir), shard_size=args.shard_size),
                indent=indent,
            )
            return 0

        if args.command == "org-fleet-bench":
            _emit_json(run_contention_benchmark(Path(args.db)), indent=indent)
            return 0

        if args.command == "canonical-search":
            _emit_json(
                search_canonical_orgs(
                    org_db_path=Path(args.org_db),
                    query=args.query,
                    source_tier=args.tier,
                    limit=args.limit,
                ),
                indent=indent,
            )
            return 0

        if args.command == "onboard-canonical-org":
            _emit_json(
                onboard_canonical_org(
                    org_db_path=Path(args.org_db),
                    canonical_org_id=args.org_id,
                    out_dir=Path(args.out_dir),
                    qset_db_path=Path(args.qset_db) if args.qset_db else None,
                    regime=args.regime,
                    budget=args.budget,
                    run_smoke=bool(args.smoke_test),
                ),
                indent=indent,
            )
            return 0

        if args.command == "export-edge-bundle":
            out_path = Path(args.out)
            bundle = export_edge_bundle(
                out_path=out_path,
                org_db_path=Path(args.org_db) if args.org_db else None,
                canonical_org_id=args.org_id,
                qset_db_path=Path(args.qset_db) if args.qset_db else None,
                workspace_dir=Path(args.workspace_dir) if args.workspace_dir else None,
                regime=args.regime,
                qset_budget=args.qset_budget,
                vault_count=args.vault_count,
            )
            _emit_json(
                {
                    "ok": True,
                    "schema_id": bundle["schema_id"],
                    "brain_id": bundle["brain_id"],
                    "target_namespace": bundle["target_namespace"],
                    "out_path": str(out_path),
                    "record_counts": bundle["record_counts"],
                    "tier_fit_recommendation": bundle["tier_fit_recommendation"],
                    "required_env_vars": bundle["upload_instructions"]["required_env_vars"],
                },
                indent=indent,
            )
            return 0

        if args.command == "serve-mcp":
            if args.transport == "http":
                return serve_http(host=args.host, port=args.port, grid=grid)
            return serve_stdio(grid=grid)

        if args.command == "export-vault":
            raw_records = json.loads(Path(args.records_json).read_text(encoding="utf-8"))
            if not isinstance(raw_records, list):
                raise ValueError("--records-json must decode to a JSON list of record objects")
            receipt = export_obsidian_vault(
                raw_records,
                Path(args.out_dir),
                vault_title=str(args.title),
                grid_path=Path(args.vault_grid) if args.vault_grid else None,
            )
            _emit_json(receipt, indent=indent)
            return 0

        if args.command == "import-vault":
            result = import_obsidian_vault(
                Path(args.vault_dir),
                verify_receipt=not bool(args.skip_verify),
                grid_path=Path(args.vault_grid) if args.vault_grid else None,
            )
            _emit_json(result, indent=indent)
            return 0 if result["ok"] else 1

        if args.command == "ingest-episode":
            file_arg = args.input_file if args.input_file is not None else args.input_path
            if args.text is not None and file_arg is not None:
                raise ValueError("Specify either an episode file path or --text, not both")
            if args.text is not None:
                raw_text = str(args.text)
            elif file_arg is not None:
                raw_text = Path(file_arg).read_text(encoding="utf-8")
            else:
                raise ValueError("Provide an episode file path or --text")
            ep_grid = load_episode_ingest_grid(Path(args.episode_grid)) if args.episode_grid else None
            receipt = ingest_bitemporal_episode(
                raw_text,
                episode_id=str(args.episode_id),
                source_ref=str(args.source_ref),
                recorded_at=args.recorded_at,
                valid_from=args.valid_from,
                valid_to=args.valid_to,
                fmt=str(args.fmt),
                grid=ep_grid,
            )
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(receipt, indent=indent) + "\n", encoding="utf-8")
            _emit_json(receipt, indent=indent)
            return 0

        if args.command == "extract-entities":
            file_arg = args.input_file if args.input_file is not None else args.input_path
            if args.text is not None and file_arg is not None:
                raise ValueError("Specify either a document file path or --text, not both")
            if args.text is not None:
                raw_text = str(args.text)
            elif file_arg is not None:
                raw_text = Path(file_arg).read_text(encoding="utf-8")
            else:
                raise ValueError("Provide a document file path or --text")
            ex_grid = load_entity_extraction_grid(Path(args.extraction_grid)) if args.extraction_grid else None
            receipt = extract_analog_entities_and_edges(
                raw_text,
                doc_id=str(args.doc_id),
                source_ref=str(args.source_ref),
                provider_mode=str(args.provider_mode),
                endpoint_url=args.endpoint_url,
                grid=ex_grid,
            )
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(receipt, indent=indent) + "\n", encoding="utf-8")
            _emit_json(receipt, indent=indent)
            return 0

        if args.command == "diff-snapshots":
            ds_grid = load_delta_sync_grid(Path(args.delta_grid)) if args.delta_grid else None
            if args.verify_chain:
                packs_list: list[dict[str, object]] = []
                for pack_file in args.verify_chain:
                    loaded = json.loads(Path(pack_file).read_text(encoding="utf-8"))
                    if isinstance(loaded, list):
                        packs_list.extend(loaded)
                    else:
                        packs_list.append(loaded)
                receipt = verify_delta_chain(
                    packs_list,
                    genesis_hash=args.prev_chain_hash,
                    grid=ds_grid,
                )
                if args.out:
                    out_path = Path(args.out)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_text(json.dumps(receipt, indent=indent) + "\n", encoding="utf-8")
                _emit_json(receipt, indent=indent)
                return 0 if receipt["ok"] else 1
            if args.apply_delta:
                if not args.base:
                    raise ValueError("--apply-delta requires --base snapshot JSON path")
                base_obj = json.loads(Path(args.base).read_text(encoding="utf-8"))
                delta_obj = json.loads(Path(args.apply_delta).read_text(encoding="utf-8"))
                applied = apply_delta_pack(base_obj, delta_obj, grid=ds_grid)
                if args.out:
                    out_path = Path(args.out)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_text(json.dumps(applied, indent=indent) + "\n", encoding="utf-8")
                _emit_json(applied, indent=indent)
                return 0
            if not args.base or not args.target:
                raise ValueError("Specify --base and --target, --base with --apply-delta, or --verify-chain")
            base_obj = json.loads(Path(args.base).read_text(encoding="utf-8"))
            target_obj = json.loads(Path(args.target).read_text(encoding="utf-8"))
            pack = diff_workspace_snapshots(
                base_obj,
                target_obj,
                prev_chain_hash=args.prev_chain_hash,
                pack_id=args.pack_id,
                grid=ds_grid,
            )
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(pack, indent=indent) + "\n", encoding="utf-8")
            _emit_json(pack, indent=indent)
            return 0

        if args.command == "build-portfolio-brain":
            p_grid = load_portfolio_brain_grid(Path(args.portfolio_grid)) if args.portfolio_grid else None
            receipt = build_portfolio_org_brain(
                Path(args.manifest),
                Path(args.db),
                grid=p_grid,
            )
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(receipt, indent=indent) + "\n", encoding="utf-8")
            _emit_json(receipt, indent=indent)
            return 0

        if args.command == "query-portfolio-brain":
            p_grid = load_portfolio_brain_grid(Path(args.portfolio_grid)) if args.portfolio_grid else None
            receipt = query_portfolio_org_brain(
                Path(args.db),
                str(args.query),
                top_k=args.top_k,
                min_confidence_0_100=args.min_confidence,
                grid=p_grid,
            )
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(receipt, indent=indent) + "\n", encoding="utf-8")
            _emit_json(receipt, indent=indent)
            return 0

        if args.command == "plan-computer-use-journey":
            cu_grid = load_computer_use_grid(Path(args.computer_use_grid)) if args.computer_use_grid else None
            plan = compile_startup_to_finish_journey(
                args.target_url,
                include_local_cli_and_mcp=not bool(args.skip_local_cli_mcp),
                viewport_regime=str(args.viewport),
                usable_confidence_0_100=args.usable_confidence,
                extra_routes=args.extra_route,
                record_video=bool(args.record_video),
                grid=cu_grid,
            )
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(plan, indent=indent) + "\n", encoding="utf-8")
            _emit_json(plan, indent=indent)
            return 0

        if args.command == "run-computer-use-journey":
            cu_grid = load_computer_use_grid(Path(args.computer_use_grid)) if args.computer_use_grid else None
            if args.plan:
                plan_input: object = Path(args.plan)
            else:
                plan_input = compile_startup_to_finish_journey(
                    args.target_url,
                    include_local_cli_and_mcp=not bool(args.skip_local_cli_mcp),
                    viewport_regime=str(args.viewport),
                    usable_confidence_0_100=args.usable_confidence,
                    record_video=bool(args.record_video),
                    grid=cu_grid,
                )
            receipt = run_computer_use_journey(
                plan_input,  # type: ignore[arg-type]
                Path(args.out_dir),
                mode=str(args.mode),
                grid=cu_grid,
            )
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(receipt, indent=indent) + "\n", encoding="utf-8")
            _emit_json(receipt, indent=indent)
            return 0

        if args.command == "harvest-screen-episode":
            h_grid = load_screen_harvester_grid(Path(args.harvester_grid)) if args.harvester_grid else None
            raw_capture = (
                Path(args.input).read_text(encoding="utf-8")
                if args.input
                else str(args.text or "")
            )
            receipt = harvest_screen_capture(
                raw_capture,
                capture_id=str(args.capture_id),
                source_ref=str(args.source_ref),
                window_title=str(args.window_title or ""),
                captured_at=str(args.captured_at) if args.captured_at else None,
                valid_from=str(args.valid_from) if args.valid_from else None,
                valid_to=str(args.valid_to) if args.valid_to else None,
                fencing_token=int(args.fencing_token),
                usable_confidence_0_100=args.usable_confidence,
                fmt=str(args.format or "auto"),
                grid=h_grid,
            )
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(receipt, indent=indent) + "\n", encoding="utf-8")
            _emit_json(receipt, indent=indent)
            return 0

        if args.command == "evaluate-pre-action":
            c_grid = load_pre_action_copilot_grid(Path(args.copilot_grid)) if args.copilot_grid else None
            scr_txt = (
                Path(args.screen_file).read_text(encoding="utf-8")
                if args.screen_file
                else str(args.screen_text or "")
            )
            gov_list: list[object] = []
            if args.signals_json:
                loaded_sigs = json.loads(Path(args.signals_json).read_text(encoding="utf-8"))
                if isinstance(loaded_sigs, list):
                    gov_list.extend(loaded_sigs)
            if args.governing_text:
                gov_list.extend(str(x) for x in args.governing_text)
            receipt = evaluate_pre_action_confidence(
                str(args.action),
                screen_text=scr_txt,
                governing_signals=gov_list,  # type: ignore[arg-type]
                action_id=str(args.action_id),
                source_ref=str(args.source_ref),
                window_title=str(args.window_title or ""),
                fencing_token=int(args.fencing_token),
                usable_confidence_0_100=args.usable_confidence,
                grid=c_grid,
            )
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(receipt, indent=indent) + "\n", encoding="utf-8")
            _emit_json(receipt, indent=indent)
            return 0

        if args.command == "sweep-computer-use-vault":
            v_grid = load_vault_sweeper_grid(Path(args.sweeper_grid)) if args.sweeper_grid else None
            manifest_obj = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
            receipt = sweep_computer_use_vault(
                manifest_obj,
                sweep_id=str(args.sweep_id),
                source_ref=str(args.source_ref),
                fencing_token=int(args.fencing_token),
                usable_confidence_0_100=args.usable_confidence,
                grid=v_grid,
            )
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(receipt, indent=indent) + "\n", encoding="utf-8")
            _emit_json(receipt, indent=indent)
            return 0

        if args.command == "evaluate-persona-qa":
            v_grid = load_vault_sweeper_grid(Path(args.sweeper_grid)) if args.sweeper_grid else None
            personas_obj = json.loads(Path(args.personas_json).read_text(encoding="utf-8"))
            if not isinstance(personas_obj, list):
                raise ValueError("personas-json must contain a JSON array")
            receipt = evaluate_synthetic_qa_personas(
                str(args.target_surface),
                personas_obj,
                qa_run_id=str(args.qa_run_id),
                usable_confidence_0_100=args.usable_confidence,
                grid=v_grid,
            )
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(receipt, indent=indent) + "\n", encoding="utf-8")
            _emit_json(receipt, indent=indent)
            return 0

        if args.command == "synthesize-public-clone":
            c_grid = load_public_clone_grid(Path(args.clone_grid)) if args.clone_grid else None
            entity_obj = json.loads(Path(args.entity_json).read_text(encoding="utf-8"))
            receipt = synthesize_public_clone(
                entity_obj,
                onboarding_path=str(args.onboarding_path),
                execution_topology=str(args.execution_topology),
                usable_confidence_0_100=args.usable_confidence,
                grid=c_grid,
            )
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(receipt, indent=indent) + "\n", encoding="utf-8")
            _emit_json(receipt, indent=indent)
            return 0

        if args.command == "classify-org-artifact":
            c_grid = load_public_clone_grid(Path(args.clone_grid)) if args.clone_grid else None
            art_obj = json.loads(Path(args.artifact_json).read_text(encoding="utf-8"))
            receipt = classify_org_artifact(
                art_obj,
                ingestion_mode=str(args.ingestion_mode),
                usable_confidence_0_100=args.usable_confidence,
                grid=c_grid,
            )
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(receipt, indent=indent) + "\n", encoding="utf-8")
            _emit_json(receipt, indent=indent)
            return 0

        if args.command == "run-clone-trial":
            c_grid = load_public_clone_grid(Path(args.clone_grid)) if args.clone_grid else None
            trial_obj = json.loads(Path(args.trial_json).read_text(encoding="utf-8"))
            receipt = run_clone_refinement_trial(
                dict(trial_obj.get("entity") or trial_obj),
                simulated_answers=trial_obj.get("simulated_answers"),
                artifacts=trial_obj.get("artifacts"),
                onboarding_path=str(args.onboarding_path),
                execution_topology=str(args.execution_topology),
                usable_confidence_0_100=args.usable_confidence,
                grid=c_grid,
            )
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(receipt, indent=indent) + "\n", encoding="utf-8")
            _emit_json(receipt, indent=indent)
            return 0

        if args.command == "plan-discovery-pool":
            d_grid = load_discovery_pool_grid(Path(args.pool_grid)) if args.pool_grid else None
            p_obj = json.loads(Path(args.pool_input_json).read_text(encoding="utf-8"))
            receipt = plan_non_linear_discovery_pool(
                entity_id=str(p_obj.get("entity_id") or ""),
                representation_tier=str(args.representation_tier),
                observed_signals=p_obj.get("observed_signals"),
                candidate_tasks=p_obj.get("candidate_tasks"),
                authorized_scopes=p_obj.get("authorized_scopes"),
                retention_mode=str(args.retention_mode),
                batch_size=args.batch_size,
                grid=d_grid,
            )
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(receipt, indent=indent) + "\n", encoding="utf-8")
            _emit_json(receipt, indent=indent)
            return 0

        if args.command == "reconcile-assertions":
            d_grid = load_discovery_pool_grid(Path(args.pool_grid)) if args.pool_grid else None
            a_obj = json.loads(Path(args.assertions_json).read_text(encoding="utf-8"))
            if not isinstance(a_obj, list):
                raise ValueError("assertions-json must contain a JSON array")
            receipt = reconcile_competing_assertions(a_obj, grid=d_grid)
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(receipt, indent=indent) + "\n", encoding="utf-8")
            _emit_json(receipt, indent=indent)
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 1
    except (
        AnalogConfigError,
        BlueprintValidationError,
        GridValidationError,
        FileNotFoundError,
        json.JSONDecodeError,
        ValueError,
    ) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

