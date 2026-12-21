"""Tests for the zero-dependency JSON-RPC 2.0 STDIO MCP server in org-brain-generator."""

from __future__ import annotations

import io
import json

from org_brain_generator.mcp_server import handle_mcp_message, list_mcp_tools, serve_stdio


def test_mcp_initialize_ping_notification_and_tool_list() -> None:
    init_resp = handle_mcp_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "org-brain-generator"
    assert init_resp["result"]["serverInfo"]["version"] == "0.4.0"

    assert handle_mcp_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    ping_resp = handle_mcp_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    assert ping_resp == {"jsonrpc": "2.0", "id": 2, "result": {}}

    list_resp = handle_mcp_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert list_resp is not None
    names = {t["name"] for t in list_resp["result"]["tools"]}
    assert names == {t["name"] for t in list_mcp_tools()}
    assert "list_brain_presets" in names
    assert "evaluate_analog_contention" in names
    assert "tag_analog_context_signal" in names
    assert "prioritize_org_situations" in names
    assert "recommend_edge_vault_tier" in names


def test_mcp_tools_call_presets_contention_tagging_situations_and_tier_fit() -> None:
    p_resp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "list_brain_presets", "arguments": {"regime": "default"}},
        }
    )
    assert p_resp is not None
    p_data = json.loads(p_resp["result"]["content"][0]["text"])
    assert len(p_data["presets"]) == 7

    c_resp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "evaluate_analog_contention",
                "arguments": {"contention_id": "fee_clash_1", "support_0_100": 82, "refutation_0_100": 78},
            },
        }
    )
    assert c_resp is not None
    c_data = json.loads(c_resp["result"]["content"][0]["text"])
    assert c_data["contention_id"] == "fee_clash_1"
    assert c_data["tension_index_0_100"] > 0

    t_resp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "tag_analog_context_signal",
                "arguments": {
                    "record_id": "sig_01",
                    "text": "Emergency deployment rollback requires dual sign-off when error rate exceeds threshold.",
                },
            },
        }
    )
    assert t_resp is not None
    t_data = json.loads(t_resp["result"]["content"][0]["text"])
    assert t_data["record_id"] == "sig_01"

    s_resp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "prioritize_org_situations",
                "arguments": {"business_profile": {"org_archetype": "developer_tools_vendor"}, "top_k": 3},
            },
        }
    )
    assert s_resp is not None
    s_data = json.loads(s_resp["result"]["content"][0]["text"])
    assert len(s_data["top_priorities"]) == 3

    tier_resp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "recommend_edge_vault_tier",
                "arguments": {"signal_count": 120, "baseline_signal_count": 100, "draft_hold_count": 20, "vault_count": 1},
            },
        }
    )
    assert tier_resp is not None
    tier_data = json.loads(tier_resp["result"]["content"][0]["text"])
    assert tier_data["recommended_tier"] == "pro"
    assert tier_data["hold_pending_draft_activates"] is True


def test_serve_stdio_stream_and_parse_error_handling() -> None:
    in_buf = io.StringIO(
        "{not_valid_json\n"
        + json.dumps({"jsonrpc": "2.0", "id": 99, "method": "ping"})
        + "\n"
    )
    out_buf = io.StringIO()
    assert serve_stdio(stdin=in_buf, stdout=out_buf) == 0
    lines = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["error"]["code"] == -32700
    assert lines[1] == {"jsonrpc": "2.0", "id": 99, "result": {}}
