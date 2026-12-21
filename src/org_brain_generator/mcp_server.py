"""Zero-dependency JSON-RPC 2.0 STDIO & loopback Streamable HTTP MCP server with per-session analog cache promotion."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping, TextIO

from .analog_epistemic import evaluate_contention, load_analog_grid
from .analog_tagging import (
    load_embedding_router_grid,
    load_label_taxonomy,
    load_question_sets,
    tag_and_label_analog,
)
from .blueprint import list_presets
from .delta_sync import apply_delta_pack, diff_workspace_snapshots, verify_delta_chain
from .edge_exporter import load_edge_exporter_grid, recommend_tier_fit
from .entity_extractor import extract_analog_entities_and_edges
from .episode_ingest import ingest_bitemporal_episode
from .grid_runtime import NodeGrid, load_grid
from .portfolio_brain import build_portfolio_org_brain, query_portfolio_org_brain
from .situation_matrix import prioritize_for_business
from .computer_use_harness import (
    compile_startup_to_finish_journey,
    run_computer_use_journey,
)
from .screen_harvester import harvest_screen_capture
from .pre_action_copilot import evaluate_pre_action_confidence
from .vault_sweeper import evaluate_synthetic_qa_personas, sweep_computer_use_vault
from .public_footprint_clone import (
    classify_org_artifact,
    evaluate_explicit_transition,
    synthesize_public_clone,
)
from .discovery_pool import (
    plan_non_linear_discovery_pool,
    reconcile_competing_assertions,
)


class SessionContextCache:
    """Thread-safe per-session analog 0-100 context cache with contention-guarded memory promotion."""

    def __init__(self, grid: NodeGrid | None = None) -> None:
        active = grid if grid is not None else load_grid()
        proto = dict(active.const("mcp_protocol"))
        self._max_entries = int(proto["session_cache_max_entries"])
        self._min_hits = int(proto["promotion_min_hits"])
        self._min_conf = float(proto["promotion_min_confidence_0_100"])
        self._max_tension = float(proto["promotion_max_tension_0_100"])
        self._scale_max = float(proto["analog_scale_max"])
        self._default_session = str(proto["default_session_id"])
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, dict[str, Any]]] = {}

    def _clamp_0_100(self, value: float) -> float:
        if value < 0.0:
            return 0.0
        if value > self._scale_max:
            return self._scale_max
        return float(value)

    def record_signal(
        self,
        *,
        record_id: str,
        confidence_0_100: float,
        signal_strength_0_100: float,
        tension_0_100: float = 0.0,
        summary: str = "",
        session_id: str | None = None,
    ) -> dict[str, Any]:
        clean_id = str(record_id).strip()
        if not clean_id:
            raise ValueError("record_id must be non-empty")
        sid = str(session_id or self._default_session).strip() or self._default_session
        conf = self._clamp_0_100(float(confidence_0_100))
        strength = self._clamp_0_100(float(signal_strength_0_100))
        tension = self._clamp_0_100(float(tension_0_100))

        with self._lock:
            bucket = self._sessions.setdefault(sid, {})
            if clean_id not in bucket and len(bucket) >= self._max_entries:
                oldest_key = next(iter(bucket.keys()))
                del bucket[oldest_key]

            prev = bucket.get(clean_id)
            hits = (int(prev["hit_count"]) + 1) if prev is not None else 1
            promoted = (
                hits >= self._min_hits
                and conf >= self._min_conf
                and tension <= self._max_tension
            )
            disposition = (
                "session_promoted_memory"
                if promoted
                else (
                    "blocked_high_contention"
                    if tension > self._max_tension
                    else "candidate_observing"
                )
            )
            entry = {
                "session_id": sid,
                "record_id": clean_id,
                "summary": str(summary).strip(),
                "confidence_0_100": conf,
                "signal_strength_0_100": strength,
                "tension_0_100": tension,
                "hit_count": hits,
                "promoted": promoted,
                "promotion_disposition": disposition,
            }
            bucket[clean_id] = entry
            return dict(entry)

    def list_signals(
        self,
        *,
        session_id: str | None = None,
        promoted_only: bool = False,
    ) -> dict[str, Any]:
        sid = str(session_id or self._default_session).strip() or self._default_session
        with self._lock:
            bucket = dict(self._sessions.get(sid, {}))

        items = [dict(v) for v in bucket.values() if (not promoted_only or bool(v["promoted"]))]
        items.sort(
            key=lambda row: (
                0 if bool(row["promoted"]) else 1,
                -float(row["confidence_0_100"]),
                -int(row["hit_count"]),
                str(row["record_id"]),
            )
        )
        return {
            "session_id": sid,
            "total_cached": len(bucket),
            "promoted_count": sum(1 for v in bucket.values() if bool(v["promoted"])),
            "signals": items,
        }


def list_mcp_tools() -> list[dict[str, Any]]:
    """Return JSON-RPC 2.0 MCP tool schemas exposed by org-brain-generator."""
    return [
        {
            "name": "list_brain_presets",
            "description": "List all 7 composable Org Brain workspace architecture presets under an active grid regime.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "regime": {
                        "type": "string",
                        "description": "Optional grid regime (default, strict_enterprise, minimal_local).",
                    }
                },
            },
        },
        {
            "name": "evaluate_analog_contention",
            "description": "Evaluate continuous 0-100 multi-source epistemic support, refutation, tension, and escalation disposition.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "contention_id": {"type": "string"},
                    "support_0_100": {"type": "number"},
                    "refutation_0_100": {"type": "number"},
                    "regime": {"type": "string"},
                },
                "required": ["contention_id"],
            },
        },
        {
            "name": "tag_analog_context_signal",
            "description": "Score and tag an organizational context signal on 0-100 analog dimensions with routed diagnostic probes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "record_id": {"type": "string"},
                    "text": {"type": "string"},
                    "regime": {"type": "string"},
                },
                "required": ["record_id", "text"],
            },
        },
        {
            "name": "prioritize_org_situations",
            "description": "Rank top-k organizational risk and opportunity situations across the 120.8B-context matrix.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "business_profile": {"type": "object"},
                    "top_k": {"type": "integer"},
                },
                "required": ["business_profile"],
            },
        },
        {
            "name": "recommend_edge_vault_tier",
            "description": "Recommend an isolated hosted vault capacity tier from context signal count, draft hold count, and vault count.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "signal_count": {"type": "integer"},
                    "baseline_signal_count": {"type": "integer"},
                    "draft_hold_count": {"type": "integer"},
                    "vault_count": {"type": "integer"},
                },
                "required": ["signal_count"],
            },
        },
        {
            "name": "record_session_context_signal",
            "description": "Record an analog 0-100 context signal in the active MCP session cache and evaluate contention-guarded promotion.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "record_id": {"type": "string"},
                    "confidence_0_100": {"type": "number"},
                    "signal_strength_0_100": {"type": "number"},
                    "tension_0_100": {"type": "number"},
                    "summary": {"type": "string"},
                    "session_id": {"type": "string"},
                },
                "required": ["record_id", "confidence_0_100", "signal_strength_0_100"],
            },
        },
        {
            "name": "list_promoted_session_signals",
            "description": "List per-session cached and promoted 0-100 analog context signals.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "promoted_only": {"type": "boolean"},
                },
            },
        },
        {
            "name": "ingest_bitemporal_episode",
            "description": "Extract structured Markdown/CSV/TSV/HTML tables and prose statements into bi-temporal 0-100 episode atoms with immutable SHA-256 receipt.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "raw_text": {"type": "string"},
                    "episode_id": {"type": "string"},
                    "source_ref": {"type": "string"},
                    "recorded_at": {"type": "string"},
                    "valid_from": {"type": "string"},
                    "valid_to": {"type": "string"},
                    "fmt": {
                        "type": "string",
                        "description": "Optional table extraction format (auto, markdown, csv, tsv, html, prose).",
                    },
                },
                "required": ["raw_text", "episode_id", "source_ref"],
            },
        },
        {
            "name": "extract_analog_entities",
            "description": "Extract typed analog 0-100 entities, governing/reference edges, and cross-span threshold contentions with fail-closed cloud-only endpoint validation and RFC 8785 SHA-256 receipt.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "raw_text": {"type": "string"},
                    "doc_id": {"type": "string"},
                    "source_ref": {"type": "string"},
                    "provider_mode": {
                        "type": "string",
                        "description": "Optional provider regime (deterministic_stdlib, edge_workers_ai_https, frontier_https_json).",
                    },
                    "endpoint_url": {
                        "type": "string",
                        "description": "Optional remote HTTPS endpoint URL when using a cloud provider regime.",
                    },
                },
                "required": ["raw_text"],
            },
        },
        {
            "name": "diff_workspace_snapshots",
            "description": "Compute a deterministic multi-workspace incremental delta pack with 0-100 analog drift detection, SecretFirewallGate scrubbing, and RFC 8785 JCS SHA-256 chain hashes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "base_snapshot": {
                        "type": "object",
                        "description": "Base multi-workspace snapshot object ({workspaces: ...} or {records: ...}).",
                    },
                    "target_snapshot": {
                        "type": "object",
                        "description": "Target multi-workspace snapshot object ({workspaces: ...} or {records: ...}).",
                    },
                    "prev_chain_hash": {
                        "type": "string",
                        "description": "Optional previous chain_sha256 hash to link this delta pack onto.",
                    },
                    "pack_id": {
                        "type": "string",
                        "description": "Optional deterministic pack identifier.",
                    },
                    "verify_roundtrip": {
                        "type": "boolean",
                        "description": "When true, verify apply_delta_pack and verify_delta_chain before returning.",
                    },
                },
                "required": ["base_snapshot", "target_snapshot"],
            },
        },
        {
            "name": "build_portfolio_org_brain",
            "description": "Build a SQLite 384-d Vector DB, FTS5 BM25 index, and 0-100 Typed Property Graph DB from repository portfolio manifests.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "db_path": {"type": "string"},
                    "manifest_records": {
                        "type": "array",
                        "description": "List of repository manifest objects (alternative to manifest_path).",
                        "items": {"type": "object"},
                    },
                    "manifest_path": {
                        "type": "string",
                        "description": "Path to JSON or JSONL repository manifest file (alternative to manifest_records).",
                    },
                },
                "required": ["db_path"],
            },
        },
        {
            "name": "query_portfolio_org_brain",
            "description": "Query a SQLite 384-d Vector + FTS5 BM25 + Typed Property Graph portfolio Org Brain with continuous 0-100 retrieval confidence, synergy, and scope-overlap contention.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "db_path": {"type": "string"},
                    "query_text": {"type": "string"},
                    "top_k": {"type": "integer"},
                    "min_confidence_0_100": {
                        "type": "number",
                        "description": "Continuous 0-100 usable confidence floor (defaults to grid default_usable_confidence_0_100 = 70).",
                    },
                },
                "required": ["db_path", "query_text"],
            },
        },
        {
            "name": "plan_computer_use_journey",
            "description": "Compile a declarative Startup-to-Finish Computer-Use journey plan covering CLI cold-start, loopback /mcp/v1 JSON-RPC, Set-of-Mark [1..N] visual grounding, 70% usable-confidence slider interaction, and fail-closed human-handoff challenge gates.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target_base_url": {
                        "type": "string",
                        "description": "Optional HTTPS or loopback base URL (defaults to grid default_target_host).",
                    },
                    "include_local_cli_and_mcp": {
                        "type": "boolean",
                        "description": "Include local CLI cold-start and loopback MCP JSON-RPC startup steps (default: true).",
                    },
                    "viewport_regime": {
                        "type": "string",
                        "description": "Viewport preset regime (desktop or mobile).",
                    },
                    "usable_confidence_0_100": {
                        "type": "number",
                        "description": "Continuous 0-100 usable confidence floor (defaults to grid 70).",
                    },
                    "extra_routes": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of extra routes to navigate and visually audit.",
                    },
                    "record_video": {
                        "type": "boolean",
                        "description": "Record video when later executed in live_playwright mode.",
                    },
                },
            },
        },
        {
            "name": "run_computer_use_journey",
            "description": "Execute a Computer-Use Startup-to-Finish journey (dry_run_plan, http_and_cli_probe, or live_playwright) and emit hash-chained computer_use_tape.jsonl and 0-100 analog journey_receipt.json.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "output_dir": {
                        "type": "string",
                        "description": "Directory for computer_use_tape.jsonl, journey_receipt.json, and screenshots.",
                    },
                    "journey_plan": {
                        "type": "object",
                        "description": "Optional precompiled journey plan object (alternative to journey_plan_path or target_base_url).",
                    },
                    "journey_plan_path": {
                        "type": "string",
                        "description": "Optional path to precompiled journey plan JSON file.",
                    },
                    "target_base_url": {
                        "type": "string",
                        "description": "Optional HTTPS or loopback base URL when compiling plan automatically.",
                    },
                    "mode": {
                        "type": "string",
                        "description": "Execution mode: dry_run_plan, http_and_cli_probe, or live_playwright.",
                    },
                    "include_local_cli_and_mcp": {
                        "type": "boolean",
                        "description": "Include CLI cold-start and loopback MCP JSON-RPC startup steps when compiling automatically.",
                    },
                    "viewport_regime": {
                        "type": "string",
                        "description": "Viewport regime (desktop or mobile) when compiling automatically.",
                    },
                    "usable_confidence_0_100": {
                        "type": "number",
                        "description": "Continuous 0-100 usable confidence floor (defaults to grid 70).",
                    },
                },
                "required": ["output_dir"],
            },
        },
        {
            "name": "harvest_screen_episode",
            "description": "Harvest structured tables and bi-temporal prose context signals from a Computer-Use screen, DOM, or clipboard capture with OS-14 secret redaction, fail-closed human-auth handoff, 70% default usable confidence calibration, and canonical RFC 8785 JCS SHA-256 receipt.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "raw_text": {
                        "type": "string",
                        "description": "Raw screen, OCR, DOM, or clipboard capture text.",
                    },
                    "capture_id": {
                        "type": "string",
                        "description": "Unique identifier for this screen capture episode.",
                    },
                    "source_ref": {
                        "type": "string",
                        "description": "Provenance URN or window/application reference.",
                    },
                    "window_title": {
                        "type": "string",
                        "description": "Optional desktop window or browser tab title.",
                    },
                    "captured_at": {
                        "type": "string",
                        "description": "Optional ISO-8601 capture timestamp.",
                    },
                    "valid_from": {
                        "type": "string",
                        "description": "Optional ISO-8601 validity start timestamp.",
                    },
                    "valid_to": {
                        "type": "string",
                        "description": "Optional ISO-8601 validity end timestamp.",
                    },
                    "fencing_token": {
                        "type": "integer",
                        "description": "Monotonic positive lease fencing token (default 1).",
                    },
                    "usable_confidence_0_100": {
                        "type": "number",
                        "description": "Continuous 0-100 usable confidence floor (defaults to grid 70).",
                    },
                    "fmt": {
                        "type": "string",
                        "description": "Table parsing format hint (auto, markdown, csv, tsv, html, prose).",
                    },
                },
                "required": ["raw_text", "capture_id", "source_ref"],
            },
        },
        {
            "name": "evaluate_pre_action",
            "description": "Evaluate a proposed Computer-Use UI action and on-screen DOM/modal text against governing Org Brain context signals on a continuous 0-100% analog confidence scale anchored at the 70% default usable confidence floor, emitting canonical RFC 8785 JCS SHA-256 receipts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "proposed_action": {
                        "type": "string",
                        "description": "Proposed GUI click, form submit, or command description.",
                    },
                    "screen_text": {
                        "type": "string",
                        "description": "Optional captured on-screen modal, form, or DOM text.",
                    },
                    "governing_signals": {
                        "type": "array",
                        "description": "Array of governing Org Brain context signal strings or {record_id, text, confidence_0_100} objects.",
                    },
                    "action_id": {
                        "type": "string",
                        "description": "Optional action identifier (default act_01).",
                    },
                    "source_ref": {
                        "type": "string",
                        "description": "Optional provenance URN or window reference.",
                    },
                    "window_title": {
                        "type": "string",
                        "description": "Optional desktop window or browser tab title.",
                    },
                    "fencing_token": {
                        "type": "integer",
                        "description": "Monotonic positive lease fencing token (default 1).",
                    },
                    "usable_confidence_0_100": {
                        "type": "number",
                        "description": "Continuous 0-100 usable confidence floor (defaults to grid 70).",
                    },
                },
                "required": ["proposed_action"],
            },
        },
        {
            "name": "sweep_computer_use_vault",
            "description": "Sweep multi-folder files, paginated UI table scroll frames, and demonstrated workflows from Computer-Use agents into 0-100 analog Org Brain nodes (70% default usable confidence floor) with OS-14 redaction, cross-silo record contention detection, and RFC 8785 JCS SHA-256 receipts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "manifest": {
                        "type": "object",
                        "description": "Sweep manifest object with optional files, table_frames, and watch_demonstrations arrays.",
                    },
                    "sweep_id": {
                        "type": "string",
                        "description": "Optional sweep identifier (default sweep_01).",
                    },
                    "source_ref": {
                        "type": "string",
                        "description": "Optional provenance URN (default urn:mcp:vault_sweep).",
                    },
                    "fencing_token": {
                        "type": "integer",
                        "description": "Monotonic positive lease fencing token (default 1).",
                    },
                    "usable_confidence_0_100": {
                        "type": "number",
                        "description": "Continuous 0-100 usable confidence floor (defaults to grid 70).",
                    },
                },
                "required": ["manifest"],
            },
        },
        {
            "name": "evaluate_persona_qa",
            "description": "Evaluate multi-persona Computer-Use startup-to-finish QA runs on a continuous 0-100 analog confidence scale (70% default usable floor) with prioritized remediations and RFC 8785 JCS SHA-256 receipts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target_surface": {
                        "type": "string",
                        "description": "Target application surface or URN under test.",
                    },
                    "persona_runs": {
                        "type": "array",
                        "description": "Array of persona execution summary objects.",
                        "items": {"type": "object"},
                    },
                    "qa_run_id": {
                        "type": "string",
                        "description": "Optional QA run identifier (default qa_01).",
                    },
                    "usable_confidence_0_100": {
                        "type": "number",
                        "description": "Continuous 0-100 usable confidence floor (defaults to grid 70).",
                    },
                },
                "required": ["target_surface", "persona_runs"],
            },
        },
        {
            "name": "synthesize_public_clone",
            "description": "Synthesize a skeletal 0-100 analog Org Brain (Graph + Vector chunks + prioritized explicit discovery & implicit background classification question sets) from public web HTML/headers and public registry records with explicit transition receipts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "entity": {
                        "type": "object",
                        "description": "Entity descriptor containing entity_id, entity_name, archetype_id, jurisdiction, public_url, html_text, http_headers, and registry_records.",
                    },
                    "onboarding_path": {
                        "type": "string",
                        "description": "adopt_existing_clone | start_from_template | crawl_public_footprint.",
                    },
                    "execution_topology": {
                        "type": "string",
                        "description": "edge_agent_loop | managed_cloud_loop | hybrid_dual_loop.",
                    },
                    "usable_confidence_0_100": {
                        "type": "number",
                        "description": "Continuous 0-100 usable confidence floor (defaults to grid 70).",
                    },
                },
                "required": ["entity"],
            },
        },
        {
            "name": "classify_org_artifact",
            "description": "Classify a full uploaded document or metadata-only stub across 8 universal artifact classes with continuous 0-100 confidence, canonical_vs_draft_0_100 maturity scoring, OS-14 redaction, and weighted graph edge proposals.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "artifact": {
                        "type": "object",
                        "description": "Artifact object with artifact_id, filename, folder_path, and optional content_text.",
                    },
                    "ingestion_mode": {
                        "type": "string",
                        "description": "manual_full_upload | manual_metadata_stub | computer_use_sync | hybrid_ingestion.",
                    },
                    "usable_confidence_0_100": {
                        "type": "number",
                        "description": "Continuous 0-100 usable confidence floor (defaults to grid 70).",
                    },
                },
                "required": ["artifact"],
            },
        },
        {
            "name": "evaluate_explicit_transition",
            "description": "Validate a lifecycle stage transition strictly against the declarative explicit_transition_table (zero implicit state machines) with RFC 8785 JCS transition receipts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "current_stage": {"type": "string"},
                    "trigger_event": {"type": "string"},
                    "readiness_0_100": {"type": "number"},
                    "provided_artifacts": {"type": "array", "items": {"type": "string"}},
                    "execution_topology": {"type": "string"},
                },
                "required": ["current_stage", "trigger_event"],
            },
        },
        {
            "name": "plan_non_linear_discovery_pool",
            "description": "Plan an independently executable concurrent discovery pool scored by P(q) = (V*I*R*U)/(C+eps) with recursive signal triggers, 5 customer retention modes, and fail-closed deterministic authorization scopes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "entity_id": {"type": "string"},
                    "representation_tier": {"type": "string"},
                    "observed_signals": {"type": "array", "items": {"type": "object"}},
                    "candidate_tasks": {"type": "array", "items": {"type": "object"}},
                    "authorized_scopes": {"type": "array", "items": {"type": "string"}},
                    "retention_mode": {"type": "string"},
                    "batch_size": {"type": "integer"},
                },
                "required": ["entity_id"],
            },
        },
        {
            "name": "reconcile_competing_assertions",
            "description": "Preserve competing 6-axis analog assertions (confidence, authority, freshness, corroboration, resolution, relevance) without silent overwrite and emit contradiction-disambiguation triggers.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "assertions": {"type": "array", "items": {"type": "object"}},
                },
                "required": ["assertions"],
            },
        },
    ]


def handle_mcp_message(
    message: Any,
    *,
    grid: NodeGrid | None = None,
    session_cache: SessionContextCache | None = None,
    default_session_id: str | None = None,
) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 MCP message and return a response dict (or None for notifications)."""
    active_grid = grid if grid is not None else load_grid()
    cache = session_cache if session_cache is not None else SessionContextCache(active_grid)
    proto = dict(active_grid.const("mcp_protocol"))
    jsonrpc_ver = str(proto["jsonrpc_version"])
    indent = int(active_grid.const("json_indent"))

    err_invalid_req = int(proto["err_invalid_request"])
    err_no_method = int(proto["err_method_not_found"])
    err_bad_params = int(proto["err_invalid_params"])
    err_internal = int(proto["err_internal"])

    if not isinstance(message, Mapping) or message.get("jsonrpc") != jsonrpc_ver:
        return {
            "jsonrpc": jsonrpc_ver,
            "id": message.get("id") if isinstance(message, Mapping) else None,
            "error": {"code": err_invalid_req, "message": "Invalid JSON-RPC 2.0 request"},
        }

    if "id" not in message:
        return None

    req_id = message.get("id")
    method = str(message.get("method") or "")

    if method == "initialize":
        return {
            "jsonrpc": jsonrpc_ver,
            "id": req_id,
            "result": {
                "protocolVersion": str(proto["protocol_version"]),
                "capabilities": {"tools": {}},
                "serverInfo": {
                    "name": str(proto["server_name"]),
                    "version": str(proto["server_version"]),
                },
            },
        }

    if method == "ping":
        return {"jsonrpc": jsonrpc_ver, "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": jsonrpc_ver, "id": req_id, "result": {"tools": list_mcp_tools()}}

    if method == "tools/call":
        params = message.get("params")
        if not isinstance(params, Mapping) or not isinstance(params.get("name"), str):
            return {
                "jsonrpc": jsonrpc_ver,
                "id": req_id,
                "error": {"code": err_bad_params, "message": "tools/call requires string tool name"},
            }
        tool_name = params["name"]
        args = params.get("arguments") or {}
        if not isinstance(args, Mapping):
            return {
                "jsonrpc": jsonrpc_ver,
                "id": req_id,
                "error": {"code": err_bad_params, "message": "arguments must be an object"},
            }

        eff_session = str(args.get("session_id") or default_session_id or proto["default_session_id"])

        try:
            if tool_name == "list_brain_presets":
                regime_arg = str(args["regime"]) if args.get("regime") else None
                cfg = active_grid.resolve_regime(regime_arg)
                payload: Any = {"regime": cfg.regime, "presets": list_presets(cfg=cfg)}
            elif tool_name == "evaluate_analog_contention":
                cid = str(args.get("contention_id") or "").strip()
                if not cid:
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {"code": err_bad_params, "message": "contention_id is required"},
                    }
                payload = evaluate_contention(
                    contention_id=cid,
                    support_0_100=args.get("support_0_100"),
                    refutation_0_100=args.get("refutation_0_100"),
                    regime=str(args["regime"]) if args.get("regime") else None,
                    grid=load_analog_grid(),
                )
            elif tool_name == "tag_analog_context_signal":
                rid = str(args.get("record_id") or "").strip()
                txt = str(args.get("text") or "").strip()
                if not rid or not txt:
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {"code": err_bad_params, "message": "record_id and text are required"},
                    }
                payload = tag_and_label_analog(
                    record_id=rid,
                    text=txt,
                    router_grid=load_embedding_router_grid(),
                    taxonomy=load_label_taxonomy(),
                    question_sets=load_question_sets(),
                    analog_grid=load_analog_grid(),
                    regime=str(args["regime"]) if args.get("regime") else None,
                )
            elif tool_name == "prioritize_org_situations":
                prof = args.get("business_profile")
                if not isinstance(prof, Mapping):
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {"code": err_bad_params, "message": "business_profile object is required"},
                    }
                normalized_prof = dict(prof)
                if "org_profile_id" not in normalized_prof and "org_archetype" in normalized_prof:
                    normalized_prof["org_profile_id"] = normalized_prof["org_archetype"]
                top_k = int(args["top_k"]) if args.get("top_k") is not None else None
                payload = prioritize_for_business(normalized_prof, top_k=top_k)
            elif tool_name == "recommend_edge_vault_tier":
                if "signal_count" not in args:
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {"code": err_bad_params, "message": "signal_count is required"},
                    }
                payload = recommend_tier_fit(
                    rule_count=int(args["signal_count"]),
                    approved_count=int(args.get("baseline_signal_count", 0)),
                    draft_count=int(args.get("draft_hold_count", 0)),
                    vault_count=int(args["vault_count"]) if args.get("vault_count") is not None else None,
                    exporter_grid=load_edge_exporter_grid(),
                )
            elif tool_name == "record_session_context_signal":
                if "record_id" not in args or "confidence_0_100" not in args or "signal_strength_0_100" not in args:
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {
                            "code": err_bad_params,
                            "message": "record_id, confidence_0_100, and signal_strength_0_100 are required",
                        },
                    }
                payload = cache.record_signal(
                    record_id=str(args["record_id"]),
                    confidence_0_100=float(args["confidence_0_100"]),
                    signal_strength_0_100=float(args["signal_strength_0_100"]),
                    tension_0_100=float(args.get("tension_0_100", 0.0)),
                    summary=str(args.get("summary") or ""),
                    session_id=eff_session,
                )
            elif tool_name == "list_promoted_session_signals":
                payload = cache.list_signals(
                    session_id=eff_session,
                    promoted_only=bool(args.get("promoted_only", False)),
                )
            elif tool_name == "ingest_bitemporal_episode":
                ep_id = str(args.get("episode_id") or "").strip()
                src_ref = str(args.get("source_ref") or "").strip()
                if (
                    "raw_text" not in args
                    or not isinstance(args.get("raw_text"), str)
                    or not ep_id
                    or not src_ref
                ):
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {
                            "code": err_bad_params,
                            "message": "raw_text, episode_id, and source_ref are required",
                        },
                    }
                payload = ingest_bitemporal_episode(
                    str(args["raw_text"]),
                    episode_id=ep_id,
                    source_ref=src_ref,
                    recorded_at=str(args["recorded_at"]) if args.get("recorded_at") is not None else None,
                    valid_from=str(args["valid_from"]) if args.get("valid_from") is not None else None,
                    valid_to=str(args["valid_to"]) if args.get("valid_to") is not None else None,
                    fmt=str(args.get("fmt") or "auto"),
                )
            elif tool_name == "extract_analog_entities":
                if "raw_text" not in args or not isinstance(args.get("raw_text"), str):
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {
                            "code": err_bad_params,
                            "message": "raw_text string is required",
                        },
                    }
                payload = extract_analog_entities_and_edges(
                    str(args["raw_text"]),
                    doc_id=str(args.get("doc_id") or "doc-1"),
                    source_ref=str(args.get("source_ref") or "inline"),
                    provider_mode=str(args.get("provider_mode") or "deterministic_stdlib"),
                    endpoint_url=str(args["endpoint_url"]) if args.get("endpoint_url") is not None else None,
                )
            elif tool_name == "diff_workspace_snapshots":
                if "base_snapshot" not in args or "target_snapshot" not in args:
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {
                            "code": err_bad_params,
                            "message": "base_snapshot and target_snapshot are required",
                        },
                    }
                pack = diff_workspace_snapshots(
                    args["base_snapshot"],
                    args["target_snapshot"],
                    prev_chain_hash=str(args["prev_chain_hash"]) if args.get("prev_chain_hash") else None,
                    pack_id=str(args["pack_id"]) if args.get("pack_id") else None,
                )
                if bool(args.get("verify_roundtrip", False)):
                    applied = apply_delta_pack(args["base_snapshot"], pack)
                    chain_check = verify_delta_chain([pack], genesis_hash=str(pack["prev_chain_hash"]))
                    pack["roundtrip_verified"] = bool(applied["ok"] and chain_check["ok"])
                payload = pack
            elif tool_name == "build_portfolio_org_brain":
                db_arg = str(args.get("db_path") or "").strip()
                has_records = isinstance(args.get("manifest_records"), list)
                m_path = str(args.get("manifest_path") or "").strip()
                if not db_arg or (not has_records and not m_path):
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {
                            "code": err_bad_params,
                            "message": "db_path and either manifest_records (array) or manifest_path (string) are required",
                        },
                    }
                source_arg: Any = args["manifest_records"] if has_records else Path(m_path)
                payload = build_portfolio_org_brain(source_arg, Path(db_arg))
            elif tool_name == "query_portfolio_org_brain":
                db_arg = str(args.get("db_path") or "").strip()
                q_arg = str(args.get("query_text") or "").strip()
                if not db_arg or not q_arg:
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {
                            "code": err_bad_params,
                            "message": "db_path and query_text are required",
                        },
                    }
                payload = query_portfolio_org_brain(
                    Path(db_arg),
                    q_arg,
                    top_k=int(args["top_k"]) if args.get("top_k") is not None else None,
                    min_confidence_0_100=(
                        float(args["min_confidence_0_100"])
                        if args.get("min_confidence_0_100") is not None
                        else None
                    ),
                )
            elif tool_name == "plan_computer_use_journey":
                extra_r = args.get("extra_routes")
                payload = compile_startup_to_finish_journey(
                    str(args["target_base_url"]) if args.get("target_base_url") is not None else None,
                    include_local_cli_and_mcp=bool(args.get("include_local_cli_and_mcp", True)),
                    viewport_regime=str(args.get("viewport_regime") or "desktop"),
                    usable_confidence_0_100=(
                        float(args["usable_confidence_0_100"])
                        if args.get("usable_confidence_0_100") is not None
                        else None
                    ),
                    extra_routes=[str(x) for x in extra_r] if isinstance(extra_r, list) else None,
                    record_video=bool(args.get("record_video", False)),
                )
            elif tool_name == "run_computer_use_journey":
                out_d = str(args.get("output_dir") or "").strip()
                if not out_d:
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {"code": err_bad_params, "message": "output_dir is required"},
                    }
                if isinstance(args.get("journey_plan"), Mapping):
                    plan_obj: Any = args["journey_plan"]
                elif args.get("journey_plan_path"):
                    plan_obj = Path(str(args["journey_plan_path"]))
                else:
                    plan_obj = compile_startup_to_finish_journey(
                        str(args["target_base_url"]) if args.get("target_base_url") is not None else None,
                        include_local_cli_and_mcp=bool(args.get("include_local_cli_and_mcp", True)),
                        viewport_regime=str(args.get("viewport_regime") or "desktop"),
                        usable_confidence_0_100=(
                            float(args["usable_confidence_0_100"])
                            if args.get("usable_confidence_0_100") is not None
                            else None
                        ),
                    )
                payload = run_computer_use_journey(
                    plan_obj,
                    Path(out_d),
                    mode=str(args.get("mode") or "http_and_cli_probe"),
                )
            elif tool_name == "harvest_screen_episode":
                cap_id = str(args.get("capture_id") or "").strip()
                src_ref = str(args.get("source_ref") or "").strip()
                if (
                    "raw_text" not in args
                    or not isinstance(args.get("raw_text"), str)
                    or not cap_id
                    or not src_ref
                ):
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {
                            "code": err_bad_params,
                            "message": "raw_text, capture_id, and source_ref are required",
                        },
                    }
                payload = harvest_screen_capture(
                    str(args["raw_text"]),
                    capture_id=cap_id,
                    source_ref=src_ref,
                    window_title=str(args.get("window_title") or ""),
                    captured_at=str(args["captured_at"]) if args.get("captured_at") is not None else None,
                    valid_from=str(args["valid_from"]) if args.get("valid_from") is not None else None,
                    valid_to=str(args["valid_to"]) if args.get("valid_to") is not None else None,
                    fencing_token=int(args["fencing_token"]) if args.get("fencing_token") is not None else 1,
                    usable_confidence_0_100=(
                        float(args["usable_confidence_0_100"])
                        if args.get("usable_confidence_0_100") is not None
                        else None
                    ),
                    fmt=str(args.get("fmt") or "auto"),
                )
            elif tool_name == "evaluate_pre_action":
                act_txt = str(args.get("proposed_action") or "").strip()
                if not act_txt:
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {
                            "code": err_bad_params,
                            "message": "proposed_action string is required",
                        },
                    }
                raw_sigs = args.get("governing_signals")
                sigs_list = list(raw_sigs) if isinstance(raw_sigs, list) else []
                payload = evaluate_pre_action_confidence(
                    act_txt,
                    screen_text=str(args.get("screen_text") or ""),
                    governing_signals=sigs_list,
                    action_id=str(args.get("action_id") or "act_01"),
                    source_ref=str(args.get("source_ref") or "urn:mcp:pre_action"),
                    window_title=str(args.get("window_title") or ""),
                    fencing_token=int(args["fencing_token"]) if args.get("fencing_token") is not None else 1,
                    usable_confidence_0_100=(
                        float(args["usable_confidence_0_100"])
                        if args.get("usable_confidence_0_100") is not None
                        else None
                    ),
                )
            elif tool_name == "sweep_computer_use_vault":
                m_arg = args.get("manifest")
                if not isinstance(m_arg, Mapping):
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {
                            "code": err_bad_params,
                            "message": "manifest object is required",
                        },
                    }
                payload = sweep_computer_use_vault(
                    m_arg,
                    sweep_id=str(args.get("sweep_id") or "sweep_01"),
                    source_ref=str(args.get("source_ref") or "urn:mcp:vault_sweep"),
                    fencing_token=int(args["fencing_token"]) if args.get("fencing_token") is not None else 1,
                    usable_confidence_0_100=(
                        float(args["usable_confidence_0_100"])
                        if args.get("usable_confidence_0_100") is not None
                        else None
                    ),
                )
            elif tool_name == "evaluate_persona_qa":
                surf_arg = str(args.get("target_surface") or "").strip()
                p_runs = args.get("persona_runs")
                if not surf_arg or not isinstance(p_runs, list):
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {
                            "code": err_bad_params,
                            "message": "target_surface (string) and persona_runs (array) are required",
                        },
                    }
                payload = evaluate_synthetic_qa_personas(
                    surf_arg,
                    p_runs,
                    qa_run_id=str(args.get("qa_run_id") or "qa_01"),
                    usable_confidence_0_100=(
                        float(args["usable_confidence_0_100"])
                        if args.get("usable_confidence_0_100") is not None
                        else None
                    ),
                )
            elif tool_name == "synthesize_public_clone":
                ent_arg = args.get("entity")
                if not isinstance(ent_arg, Mapping):
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {"code": err_bad_params, "message": "entity object is required"},
                    }
                payload = synthesize_public_clone(
                    ent_arg,
                    onboarding_path=str(args.get("onboarding_path") or "crawl_public_footprint"),
                    execution_topology=str(args.get("execution_topology") or "hybrid_dual_loop"),
                    usable_confidence_0_100=(
                        float(args["usable_confidence_0_100"])
                        if args.get("usable_confidence_0_100") is not None
                        else None
                    ),
                )
            elif tool_name == "classify_org_artifact":
                art_arg = args.get("artifact")
                if not isinstance(art_arg, Mapping):
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {"code": err_bad_params, "message": "artifact object is required"},
                    }
                payload = classify_org_artifact(
                    art_arg,
                    ingestion_mode=str(args.get("ingestion_mode") or "manual_metadata_stub"),
                    usable_confidence_0_100=(
                        float(args["usable_confidence_0_100"])
                        if args.get("usable_confidence_0_100") is not None
                        else None
                    ),
                )
            elif tool_name == "evaluate_explicit_transition":
                cur_s = str(args.get("current_stage") or "").strip()
                trig_e = str(args.get("trigger_event") or "").strip()
                if not cur_s or not trig_e:
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {
                            "code": err_bad_params,
                            "message": "current_stage and trigger_event are required",
                        },
                    }
                payload = evaluate_explicit_transition(
                    cur_s,
                    trig_e,
                    readiness_0_100=float(args.get("readiness_0_100") or 0.0),
                    provided_artifacts=list(args.get("provided_artifacts") or []),
                    execution_topology=str(args.get("execution_topology") or "hybrid_dual_loop"),
                )
            elif tool_name == "plan_non_linear_discovery_pool":
                eid_arg = str(args.get("entity_id") or "").strip()
                if not eid_arg:
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {"code": err_bad_params, "message": "entity_id is required"},
                    }
                payload = plan_non_linear_discovery_pool(
                    entity_id=eid_arg,
                    representation_tier=str(args.get("representation_tier") or "public_data_twin"),
                    observed_signals=args.get("observed_signals"),
                    candidate_tasks=args.get("candidate_tasks"),
                    authorized_scopes=args.get("authorized_scopes"),
                    retention_mode=str(args.get("retention_mode") or "structured_assertions"),
                    batch_size=int(args["batch_size"]) if args.get("batch_size") is not None else None,
                )
            elif tool_name == "reconcile_competing_assertions":
                a_arg = args.get("assertions")
                if not isinstance(a_arg, list):
                    return {
                        "jsonrpc": jsonrpc_ver,
                        "id": req_id,
                        "error": {"code": err_bad_params, "message": "assertions array is required"},
                    }
                payload = reconcile_competing_assertions(a_arg)
            else:
                return {
                    "jsonrpc": jsonrpc_ver,
                    "id": req_id,
                    "error": {"code": err_no_method, "message": f"Unknown tool: {tool_name}"},
                }
        except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
            return {
                "jsonrpc": jsonrpc_ver,
                "id": req_id,
                "error": {"code": err_internal, "message": str(exc)},
            }

        return {
            "jsonrpc": jsonrpc_ver,
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(payload, indent=indent)}],
                "isError": False,
            },
        }

    return {
        "jsonrpc": jsonrpc_ver,
        "id": req_id,
        "error": {"code": err_no_method, "message": f"Method not found: {method}"},
    }


def serve_stdio(
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    *,
    grid: NodeGrid | None = None,
    session_cache: SessionContextCache | None = None,
) -> int:
    """Run line-delimited JSON-RPC 2.0 STDIO MCP loop."""
    active_grid = grid if grid is not None else load_grid()
    cache = session_cache if session_cache is not None else SessionContextCache(active_grid)
    proto = dict(active_grid.const("mcp_protocol"))
    jsonrpc_ver = str(proto["jsonrpc_version"])
    err_parse = int(proto["err_parse"])

    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout

    for raw_line in in_stream:
        line = raw_line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            resp: dict[str, Any] | None = {
                "jsonrpc": jsonrpc_ver,
                "id": None,
                "error": {"code": err_parse, "message": "Parse error"},
            }
        else:
            resp = handle_mcp_message(parsed, grid=active_grid, session_cache=cache)
        if resp is not None:
            out_stream.write(json.dumps(resp) + "\n")
            out_stream.flush()
    return 0


def _is_allowed_loopback_origin(origin_header: str, allowed_hosts: set[str]) -> bool:
    if not origin_header:
        return True
    parsed = urllib.parse.urlsplit(origin_header.strip())
    host = (parsed.hostname or "").lower()
    return host in allowed_hosts


def create_loopback_mcp_http_server(
    host: str | None = None,
    port: int | None = None,
    *,
    grid: NodeGrid | None = None,
    session_cache: SessionContextCache | None = None,
) -> ThreadingHTTPServer:
    """Create a loopback-guarded Streamable HTTP JSON-RPC 2.0 MCP server."""
    active_grid = grid if grid is not None else load_grid()
    cache = session_cache if session_cache is not None else SessionContextCache(active_grid)
    proto = dict(active_grid.const("mcp_protocol"))

    allowed_hosts = {str(h).lower() for h in proto["allowed_loopback_hosts"]}
    bind_host = str(host if host is not None else proto["http_default_host"]).strip()
    if bind_host.lower() not in allowed_hosts:
        raise ValueError(f"Streamable HTTP MCP server refuses non-loopback host bind: {bind_host}")

    bind_port = int(proto["http_default_port"]) if port is None else int(port)
    endpoint_path = str(proto["http_endpoint_path"])
    health_path = str(proto["http_health_path"])
    max_bytes = int(proto["http_max_request_bytes"])
    session_hdr = str(proto["session_header_name"])
    default_sid = str(proto["default_session_id"])
    jsonrpc_ver = str(proto["jsonrpc_version"])
    err_parse = int(proto["err_parse"])

    st_ok = int(proto["http_status_ok"])
    st_accepted = int(proto["http_status_accepted"])
    st_bad = int(proto["http_status_bad_request"])
    st_forbidden = int(proto["http_status_forbidden"])
    st_not_found = int(proto["http_status_not_found"])
    st_method = int(proto["http_status_method_not_allowed"])
    st_too_large = int(proto["http_status_payload_too_large"])

    class _LoopbackMcpHandler(BaseHTTPRequestHandler):
        def log_message(self, format_str: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status_code: int, payload: Any, session_id: str) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header(session_hdr, session_id)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            origin = str(self.headers.get("Origin") or "")
            if not _is_allowed_loopback_origin(origin, allowed_hosts):
                self._send_json(st_forbidden, {"ok": False, "error": "forbidden_origin"}, default_sid)
                return
            clean_path = urllib.parse.urlsplit(self.path).path
            if clean_path == health_path:
                self._send_json(
                    st_ok,
                    {
                        "ok": True,
                        "transport": "streamable_http",
                        "server_name": str(proto["server_name"]),
                        "server_version": str(proto["server_version"]),
                        "endpoint": endpoint_path,
                    },
                    default_sid,
                )
                return
            if clean_path == endpoint_path:
                self._send_json(st_method, {"ok": False, "error": "use_post_jsonrpc"}, default_sid)
                return
            self._send_json(st_not_found, {"ok": False, "error": "not_found"}, default_sid)

        def do_POST(self) -> None:  # noqa: N802
            origin = str(self.headers.get("Origin") or "")
            sid = str(self.headers.get(session_hdr) or default_sid).strip() or default_sid
            if not _is_allowed_loopback_origin(origin, allowed_hosts):
                self._send_json(st_forbidden, {"ok": False, "error": "forbidden_origin"}, sid)
                return
            clean_path = urllib.parse.urlsplit(self.path).path
            if clean_path != endpoint_path:
                self._send_json(st_not_found, {"ok": False, "error": "not_found"}, sid)
                return

            try:
                content_len = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json(st_bad, {"ok": False, "error": "invalid_content_length"}, sid)
                return

            if content_len < 0 or content_len > max_bytes:
                self._send_json(st_too_large, {"ok": False, "error": "payload_too_large"}, sid)
                return

            raw_body = self.rfile.read(content_len)
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(
                    st_bad,
                    {"jsonrpc": jsonrpc_ver, "id": None, "error": {"code": err_parse, "message": "Parse error"}},
                    sid,
                )
                return

            resp = handle_mcp_message(
                parsed,
                grid=active_grid,
                session_cache=cache,
                default_session_id=sid,
            )
            if resp is None:
                self.send_response(st_accepted)
                self.send_header("Content-Length", "0")
                self.send_header(session_hdr, sid)
                self.end_headers()
                return
            self._send_json(st_ok, resp, sid)

    return ThreadingHTTPServer((bind_host, bind_port), _LoopbackMcpHandler)


def serve_http(
    host: str | None = None,
    port: int | None = None,
    *,
    grid: NodeGrid | None = None,
) -> int:
    """Run blocking loopback Streamable HTTP JSON-RPC 2.0 MCP server."""
    server = create_loopback_mcp_http_server(host=host, port=port, grid=grid)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
