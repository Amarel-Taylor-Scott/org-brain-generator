"""Zero-dependency JSON-RPC 2.0 STDIO MCP server for org-brain-generator."""

from __future__ import annotations

import json
import sys
from typing import Any, Mapping, TextIO

from .analog_epistemic import evaluate_contention, load_analog_grid
from .analog_tagging import (
    load_embedding_router_grid,
    load_label_taxonomy,
    load_question_sets,
    tag_and_label_analog,
)
from .blueprint import list_presets
from .edge_exporter import load_edge_exporter_grid, recommend_tier_fit
from .grid_runtime import NodeGrid, load_grid
from .situation_matrix import prioritize_for_business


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
    ]


def handle_mcp_message(
    message: Any,
    *,
    grid: NodeGrid | None = None,
) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 MCP message and return a response dict (or None for notifications)."""
    active_grid = grid if grid is not None else load_grid()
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
            else:
                return {
                    "jsonrpc": jsonrpc_ver,
                    "id": req_id,
                    "error": {"code": err_no_method, "message": f"Unknown tool: {tool_name}"},
                }
        except (ValueError, KeyError, TypeError) as exc:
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
) -> int:
    """Run line-delimited JSON-RPC 2.0 STDIO MCP loop."""
    active_grid = grid if grid is not None else load_grid()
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
            resp = handle_mcp_message(parsed, grid=active_grid)
        if resp is not None:
            out_stream.write(json.dumps(resp) + "\n")
            out_stream.flush()
    return 0
