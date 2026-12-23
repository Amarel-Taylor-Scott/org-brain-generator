"""Tests for STDIO & loopback Streamable HTTP MCP server and per-session analog cache promotion."""

from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.request

import pytest

from org_brain_generator.mcp_server import (
    SessionContextCache,
    create_loopback_mcp_http_server,
    handle_mcp_message,
    list_mcp_tools,
    serve_stdio,
)


def test_mcp_initialize_ping_notification_and_tool_list() -> None:
    init_resp = handle_mcp_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "org-brain-generator"
    assert init_resp["result"]["serverInfo"]["version"] == "0.14.0"

    assert handle_mcp_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    ping_resp = handle_mcp_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    assert ping_resp == {"jsonrpc": "2.0", "id": 2, "result": {}}

    list_resp = handle_mcp_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert list_resp is not None
    names = {t["name"] for t in list_resp["result"]["tools"]}
    assert names == {t["name"] for t in list_mcp_tools()}
    assert len(names) == 23
    assert "diff_workspace_snapshots" in names
    assert "build_portfolio_org_brain" in names
    assert "query_portfolio_org_brain" in names
    assert "plan_computer_use_journey" in names
    assert "run_computer_use_journey" in names
    assert "harvest_screen_episode" in names
    assert "evaluate_pre_action" in names
    assert "sweep_computer_use_vault" in names
    assert "evaluate_persona_qa" in names
    assert "synthesize_public_clone" in names
    assert "classify_org_artifact" in names
    assert "evaluate_explicit_transition" in names
    assert "plan_non_linear_discovery_pool" in names
    assert "reconcile_competing_assertions" in names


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
    assert tier_data["recommended_tier"] == "org_brain"
    assert tier_data["hold_pending_draft_activates"] is True

    d_resp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 15,
            "method": "tools/call",
            "params": {
                "name": "diff_workspace_snapshots",
                "arguments": {
                    "base_snapshot": {
                        "workspaces": {
                            "ws_alpha": [{"record_id": "r1", "title": "Base", "confidence_0_100": 80.0}]
                        }
                    },
                    "target_snapshot": {
                        "workspaces": {
                            "ws_alpha": [
                                {"record_id": "r1", "title": "Updated", "confidence_0_100": 52.0},
                                {"record_id": "r2", "title": "Added", "confidence_0_100": 90.0},
                            ]
                        }
                    },
                    "verify_roundtrip": True,
                },
            },
        }
    )
    assert d_resp is not None
    d_data = json.loads(d_resp["result"]["content"][0]["text"])
    assert d_data["ok"] is True
    assert d_data["roundtrip_verified"] is True
    assert d_data["summary"]["added_count"] == 1
    assert d_data["summary"]["updated_count"] == 1
    assert d_data["summary"]["drift_alert_count"] == 1


def test_session_context_cache_promotion_and_contention_guard() -> None:
    cache = SessionContextCache()

    # Hit 1 on high-confidence low-tension signal -> candidate_observing
    r1 = cache.record_signal(
        record_id="sig_clean",
        confidence_0_100=88.0,
        signal_strength_0_100=84.0,
        tension_0_100=12.0,
        session_id="sess_a",
    )
    assert r1["promoted"] is False
    assert r1["promotion_disposition"] == "candidate_observing"

    # Hit 2 on high-confidence low-tension signal -> session_promoted_memory
    r2 = cache.record_signal(
        record_id="sig_clean",
        confidence_0_100=91.0,
        signal_strength_0_100=86.0,
        tension_0_100=10.0,
        session_id="sess_a",
    )
    assert r2["promoted"] is True
    assert r2["promotion_disposition"] == "session_promoted_memory"

    # High-contention signal stays blocked even after multiple hits
    cache.record_signal(record_id="sig_clash", confidence_0_100=90.0, signal_strength_0_100=85.0, tension_0_100=62.0, session_id="sess_a")
    r_clash = cache.record_signal(
        record_id="sig_clash",
        confidence_0_100=90.0,
        signal_strength_0_100=85.0,
        tension_0_100=62.0,
        session_id="sess_a",
    )
    assert r_clash["promoted"] is False
    assert r_clash["promotion_disposition"] == "blocked_high_contention"

    promoted_only = cache.list_signals(session_id="sess_a", promoted_only=True)
    assert promoted_only["promoted_count"] == 1
    assert [s["record_id"] for s in promoted_only["signals"]] == ["sig_clean"]


def test_loopback_streamable_http_mcp_server_and_security_guards() -> None:
    with pytest.raises(ValueError, match="refuses non-loopback host bind"):
        create_loopback_mcp_http_server(host="0.0.0.0", port=0)

    cache = SessionContextCache()
    server = create_loopback_mcp_http_server(host="127.0.0.1", port=0, session_cache=cache)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/health", timeout=5) as h_resp:
            assert h_resp.status == 200
            h_body = json.loads(h_resp.read().decode("utf-8"))
            assert h_body["ok"] is True
            assert h_body["transport"] == "streamable_http"

        # Cross-origin Origin header fails closed with 403
        evil_req = urllib.request.Request(
            f"{base}/mcp/v1",
            data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": "https://attacker.example"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(evil_req, timeout=5)
        assert exc_info.value.code == 403

        # Notification returns 202 Accepted
        notif_req = urllib.request.Request(
            f"{base}/mcp/v1",
            data=json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Mcp-Session-Id": "http_sess_1"},
            method="POST",
        )
        with urllib.request.urlopen(notif_req, timeout=5) as n_resp:
            assert n_resp.status == 202
            assert n_resp.headers.get("Mcp-Session-Id") == "http_sess_1"

        # Record signal twice over HTTP session 'http_sess_1' and verify promotion
        for call_id in (21, 22):
            call_req = urllib.request.Request(
                f"{base}/mcp/v1",
                data=json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": call_id,
                        "method": "tools/call",
                        "params": {
                            "name": "record_session_context_signal",
                            "arguments": {
                                "record_id": "http_sig_1",
                                "confidence_0_100": 89,
                                "signal_strength_0_100": 85,
                                "tension_0_100": 8,
                            },
                        },
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json", "Mcp-Session-Id": "http_sess_1"},
                method="POST",
            )
            with urllib.request.urlopen(call_req, timeout=5) as c_resp:
                assert c_resp.status == 200
                c_json = json.loads(c_resp.read().decode("utf-8"))
                rec = json.loads(c_json["result"]["content"][0]["text"])
                if call_id == 22:
                    assert rec["promoted"] is True
    finally:
        server.shutdown()
        server.server_close()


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
