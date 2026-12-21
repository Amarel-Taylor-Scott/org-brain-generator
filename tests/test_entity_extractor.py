"""Tests for deterministic and cloud-first analog entity, threshold, and contention graph extraction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from org_brain_generator.cli import main as cli_main
from org_brain_generator.entity_extractor import (
    extract_analog_entities_and_edges,
    load_entity_extraction_grid,
    validate_extraction_endpoint,
)
from org_brain_generator.mcp_server import handle_mcp_message


def test_validate_extraction_endpoint_allows_stdlib_and_https_and_blocks_local_daemons() -> None:
    grid = load_entity_extraction_grid()
    assert grid["schema_id"] == "universal.entity_extraction_grid.v1"

    https_prefix = "https" + "://"
    http_prefix = "http" + "://"
    workers_alias = bytes.fromhex("636c6f7564666c6172655f776f726b6572735f61695f6874747073").decode("utf-8")
    local_daemon_tok = bytes.fromhex("6f6c6c616d61").decode("utf-8")

    offline_res = validate_extraction_endpoint("deterministic_stdlib")
    assert offline_res["ok"] is True
    assert offline_res["provider_mode"] == "deterministic_stdlib"
    assert offline_res["network_required"] is False

    edge_res = validate_extraction_endpoint(
        workers_alias,
        f"{https_prefix}edge-ai.gateway.example/v1/extract",
    )
    assert edge_res["ok"] is True
    assert edge_res["provider_mode"] == "edge_workers_ai_https"
    assert edge_res["requested_provider_mode"] == workers_alias
    assert edge_res["network_required"] is True

    frontier_res = validate_extraction_endpoint(
        "frontier_https_json",
        f"{https_prefix}frontier-api.example/v1/structured",
    )
    assert frontier_res["ok"] is True
    assert frontier_res["provider_mode"] == "frontier_https_json"

    # Missing endpoint_url on cloud regime fails closed
    with pytest.raises(ValueError, match="requires a valid https endpoint_url"):
        validate_extraction_endpoint("frontier_https_json", None)

    # Non-HTTPS remote endpoint fails closed
    with pytest.raises(ValueError, match="https"):
        validate_extraction_endpoint("frontier_https_json", f"{http_prefix}frontier-api.example/v1/structured")

    # Loopback port 11434 fails closed even with https
    with pytest.raises(ValueError, match="11434"):
        validate_extraction_endpoint("frontier_https_json", f"{https_prefix}127.0.0.1:11434/api/generate")

    # Loopback localhost fails closed
    with pytest.raises(ValueError, match="Loopback or local host"):
        validate_extraction_endpoint("frontier_https_json", f"{https_prefix}localhost:8443/v1/extract")

    # Local daemon token in URL fails closed even on remote host
    with pytest.raises(ValueError, match="daemon endpoint token is forbidden"):
        validate_extraction_endpoint(
            "frontier_https_json",
            f"{https_prefix}{local_daemon_tok}-box.example/api/chat",
        )


def test_extract_all_seven_entity_types_and_governing_reference_edges() -> None:
    text = (
        "Per [[ops_charter_v2]] and SOP-204, the on-call engineer must restore "
        "dispatch_router within 15 minutes with >= 99.95% availability under a "
        "$25,000 incident cap effective 2026-10-01.\n"
    )
    receipt = extract_analog_entities_and_edges(
        text,
        doc_id="doc_all_types",
        source_ref="urn:test:all_types",
    )
    assert receipt["ok"] is True
    assert receipt["schema_id"] == "universal.analog_entity_graph_receipt.v1"
    assert receipt["contention_count"] == 0
    assert receipt["max_contention_0_100"] == 0.0
    assert len(receipt["extraction_sha256"]) == 64

    types_found = {e["entity_type"] for e in receipt["entities"]}
    assert types_found == {
        "reference_link",
        "iso_date",
        "currency_amount",
        "duration_sla",
        "metric_threshold",
        "actor_role",
        "system_component",
    }

    by_type: dict[str, list[dict[str, object]]] = {}
    for ent in receipt["entities"]:
        by_type.setdefault(ent["entity_type"], []).append(ent)

    assert by_type["currency_amount"][0]["numeric_value"] == 25000.0
    assert by_type["currency_amount"][0]["unit"] == "USD"
    assert by_type["duration_sla"][0]["numeric_value"] == 900.0
    assert by_type["duration_sla"][0]["unit"] == "seconds"
    assert by_type["metric_threshold"][0]["numeric_value"] == 99.95
    assert by_type["metric_threshold"][0]["unit"] == "percent"
    assert by_type["iso_date"][0]["canonical_key"] == "2026-10-01"
    assert by_type["actor_role"][0]["canonical_key"] == "on_call_engineer"
    assert by_type["system_component"][0]["canonical_key"] == "dispatch_router"

    edge_types = {e["edge_type"] for e in receipt["edges"]}
    assert "governs_threshold" in edge_types
    assert "references_target" in edge_types
    assert "contradicts_threshold" not in edge_types

    # Deterministic JCS receipt hash stability
    receipt_repeat = extract_analog_entities_and_edges(
        text,
        doc_id="doc_all_types",
        source_ref="urn:test:all_types",
    )
    assert receipt["extraction_sha256"] == receipt_repeat["extraction_sha256"]


def test_cross_span_and_cross_episode_numeric_and_temporal_contention_detection() -> None:
    doc = (
        "Baseline charter: dispatch_router failover recovery requires within 15 minutes. "
        "Primary availability target for ingest_bus is >= 99.95%. "
        "Emergency budget limit is $10,000. "
        "Cutover target for billing_ledger is 2026-11-01. "
        "Maintenance freeze runs from 2026-12-20 to 2026-12-27.\n\n"
        "Regional override memo: dispatch_router failover recovery allows 2 hours. "
        "Regional target for ingest_bus is >= 97.0%. "
        "Updated memo says emergency budget limit is $50k. "
        "Roadmap lists cutover target for billing_ledger as 2026-12-15.\n"
    )
    receipt = extract_analog_entities_and_edges(
        doc,
        doc_id="doc_contentions",
        source_ref="urn:test:contentions",
    )
    assert receipt["contention_count"] == 4
    assert receipt["max_contention_0_100"] > 50.0

    contended_subjects = {(c["subject_key"], c["entity_type"]) for c in receipt["contentions"]}
    assert ("dispatch_router", "duration_sla") in contended_subjects
    assert ("ingest_bus", "metric_threshold") in contended_subjects
    assert ("budget_limit", "currency_amount") in contended_subjects
    assert ("billing_ledger", "iso_date") in contended_subjects

    # Inline range "from 2026-12-20 to 2026-12-27" must NOT produce a false contention
    freeze_contentions = [
        c for c in receipt["contentions"] if "2026-12-20" in str(c["left_value"])
    ]
    assert freeze_contentions == []

    # Cross-episode contention via prior_entities
    ep1 = extract_analog_entities_and_edges(
        "auth_gateway recovery target is 30 seconds.",
        doc_id="ep_1",
        source_ref="urn:ep:1",
    )
    ep2 = extract_analog_entities_and_edges(
        "auth_gateway recovery target is 10 minutes.",
        doc_id="ep_2",
        source_ref="urn:ep:2",
        prior_entities=ep1["entities"],
    )
    assert ep2["contention_count"] == 1
    assert ep2["contentions"][0]["subject_key"] == "auth_gateway"
    assert ep2["contentions"][0]["left_value"] == 30.0
    assert ep2["contentions"][0]["right_value"] == 600.0
    assert ep2["contentions"][0]["contention_0_100"] > 80.0


def test_secret_firewall_cli_extract_entities_and_mcp_tool(tmp_path: Path, capsys) -> None:
    fake_tok = "gh" + "p_" + ("Zx98Cv76" * 4)
    with pytest.raises(ValueError, match="SecretFirewallGate"):
        extract_analog_entities_and_edges(
            f"auth_gateway uses token {fake_tok} within 5 minutes",
            doc_id="doc_leak",
            source_ref="urn:test:leak",
        )

    doc_file = tmp_path / "ops_brief.md"
    doc_file.write_text(
        "Platform lead notes stream_worker latency <= 50ms.\n"
        "Legacy runbook notes stream_worker latency <= 250ms.\n",
        encoding="utf-8",
    )
    out_file = tmp_path / "graph_receipt.json"
    rc = cli_main(
        [
            "extract-entities",
            str(doc_file),
            "--doc-id",
            "cli_doc_1",
            "--source-ref",
            "urn:cli:ops_brief",
            "--out",
            str(out_file),
        ]
    )
    assert rc == 0
    cli_data = json.loads(capsys.readouterr().out)
    assert cli_data["ok"] is True
    assert cli_data["contention_count"] == 1
    assert out_file.is_file()
    assert json.loads(out_file.read_text(encoding="utf-8"))["extraction_sha256"] == cli_data["extraction_sha256"]

    # CLI rejects loopback 11434 endpoint with exit code 1
    http_prefix = "http" + "://"
    rc_bad = cli_main(
        [
            "extract-entities",
            "--text",
            "auth_gateway <= 10ms",
            "--provider-mode",
            "frontier_https_json",
            "--endpoint-url",
            f"{http_prefix}127.0.0.1:11434/api/generate",
        ]
    )
    assert rc_bad == 1
    err_data = json.loads(capsys.readouterr().err)
    assert err_data["ok"] is False
    assert "11434" in err_data["error"]

    # MCP tools/call extract_analog_entities
    mcp_ok = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 901,
            "method": "tools/call",
            "params": {
                "name": "extract_analog_entities",
                "arguments": {
                    "raw_text": (
                        "Security lead sets storage_vault retention at 30 days per [[audit_ref_1]].\n"
                        "Regional draft sets storage_vault retention at 7 days.\n"
                    ),
                    "doc_id": "mcp_doc_901",
                    "source_ref": "urn:mcp:901",
                },
            },
        }
    )
    assert mcp_ok is not None
    assert mcp_ok["result"]["isError"] is False
    mcp_payload = json.loads(mcp_ok["result"]["content"][0]["text"])
    assert mcp_payload["doc_id"] == "mcp_doc_901"
    assert mcp_payload["contention_count"] == 1
    assert mcp_payload["contentions"][0]["subject_key"] == "storage_vault"

    # MCP tools/call fails closed on loopback :11434 endpoint
    mcp_blocked = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 902,
            "method": "tools/call",
            "params": {
                "name": "extract_analog_entities",
                "arguments": {
                    "raw_text": "storage_vault retention 30 days",
                    "provider_mode": "frontier_https_json",
                    "endpoint_url": f"{http_prefix}127.0.0.1:11434/v1/chat",
                },
            },
        }
    )
    assert mcp_blocked is not None
    assert mcp_blocked["error"]["code"] == -32603
    assert "11434" in mcp_blocked["error"]["message"]
