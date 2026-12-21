"""Unit tests for bi-temporal episode provenance and structured table ingestion."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from org_brain_generator.cli import main as cli_main
from org_brain_generator.episode_ingest import (
    extract_structured_tables,
    ingest_bitemporal_episode,
    load_episode_ingest_grid,
)
from org_brain_generator.mcp_server import handle_mcp_message


def test_extract_markdown_pipe_table_and_provenance_span() -> None:
    grid = load_episode_ingest_grid()
    assert grid["schema_id"] == "universal.episode_ingest_grid.v1"

    doc = (
        "# Quarterly Reliability Briefing\n\n"
        "| Service Tier | p99 Latency (ms) | Effective From | Notes |\n"
        "| :--- | ---: | --- | --- |\n"
        "| core_router | 18 | 2026-10-01T00:00:00Z | steady \\| nominal |\n"
        "| batch_worker | 145 | 2026-10-15T00:00:00Z | queue spike |\n\n"
        "Post-window metrics remained stable across all shards.\n"
    )
    tables = extract_structured_tables(doc, fmt="auto")
    assert len(tables) == 1
    tbl = tables[0]
    assert tbl["table_index"] == 0
    assert tbl["format"] == "markdown"
    assert tbl["headers"] == ["service_tier", "p99_latency_ms", "effective_from", "notes"]
    assert tbl["column_role_map"]["effective_from"] == "valid_from"
    assert tbl["row_count"] == 2
    assert tbl["rows"][0] == {
        "service_tier": "core_router",
        "p99_latency_ms": "18",
        "effective_from": "2026-10-01T00:00:00Z",
        "notes": "steady | nominal",
    }
    span = tbl["provenance_span"]
    assert span["start_line"] == 3
    assert span["end_line"] == 6
    assert doc[span["start_char"] : span["end_char"]].startswith("| Service Tier |")
    assert doc[span["start_char"] : span["end_char"]].endswith("| queue spike |")


def test_extract_csv_and_tsv_tables_without_false_positive_on_prose() -> None:
    csv_text = (
        "region_id,availability_pct,confidence,valid_from,valid_to\n"
        "zone_north,99.98,94.5,2026-11-01,open\n"
        "zone_south,99.75,81.0,2026-09-01,2026-10-31\n"
    )
    csv_tables = extract_structured_tables(csv_text, fmt="csv")
    assert len(csv_tables) == 1
    assert csv_tables[0]["format"] == "csv"
    assert csv_tables[0]["row_count"] == 2
    assert csv_tables[0]["rows"][0]["region_id"] == "zone_north"
    assert csv_tables[0]["rows"][0]["availability_pct"] == "99.98"

    auto_csv = extract_structured_tables(csv_text, fmt="auto")
    assert len(auto_csv) == 1
    assert auto_csv[0]["format"] == "csv"

    tsv_text = "component\terror_rate_pct\towner\ningest_bus\t0.02\tsre_core\nindex_worker\t0.05\tstorage_team\n"
    tsv_tables = extract_structured_tables(tsv_text, fmt="auto")
    assert len(tsv_tables) == 1
    assert tsv_tables[0]["format"] == "tsv"
    assert tsv_tables[0]["rows"][1]["component"] == "index_worker"

    # Prose sentences containing commas must NOT be misclassified as CSV in auto mode
    prose_with_commas = (
        "During peak load, primary routers absorbed traffic cleanly.\n"
        "After traffic subsided, standby replicas completed synchronization.\n"
    )
    assert extract_structured_tables(prose_with_commas, fmt="auto") == []


def test_extract_html_table_with_entities_and_mixed_episode() -> None:
    html_episode = (
        "Operational snapshot prior to cutover.\n\n"
        "<table class=\"metrics\">\n"
        "  <thead>\n"
        "    <tr><th>Subsystem</th><th>Throughput</th><th>Confidence</th></tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr><td>gateway &amp; proxy</td><td>12000<br/>rps</td><td>92</td></tr>\n"
        "    <tr><td>stream_consumer</td><td>8500 rps</td><td>89.5</td></tr>\n"
        "  </tbody>\n"
        "</table>\n\n"
        "Cutover completed with zero dropped envelopes.\n"
    )
    tables = extract_structured_tables(html_episode, fmt="auto")
    assert len(tables) == 1
    tbl = tables[0]
    assert tbl["format"] == "html"
    assert tbl["headers"] == ["subsystem", "throughput", "confidence"]
    assert tbl["rows"][0]["subsystem"] == "gateway & proxy"
    assert tbl["rows"][0]["throughput"] == "12000 rps"
    assert tbl["provenance_span"]["start_line"] == 3
    assert tbl["provenance_span"]["end_line"] == 11


def test_bitemporal_episode_ingest_timestamps_determinism_and_row_overrides() -> None:
    mixed_doc = (
        "Initial baseline capacity review completed. Secondary failover verified.\n\n"
        "| Queue Shard | Max_Batch | Effective From | Effective To | Confidence |\n"
        "| --- | ---: | --- | --- | ---: |\n"
        "| q_alpha | 128 | 2026-07-01 | 2026-09-30 | 91.25 |\n"
        "| q_alpha | 256 | 2026-10-01T00:00:00Z | current | 96.0 |\n"
    )
    r1 = ingest_bitemporal_episode(
        mixed_doc,
        episode_id="ep_capacity_2026_q4",
        source_ref="urn:ops:capacity_review_q4",
        recorded_at="2026-12-20T14:30:00+02:00",
        valid_from="2026-10-01",
        valid_to=None,
    )
    r2 = ingest_bitemporal_episode(
        mixed_doc,
        episode_id="ep_capacity_2026_q4",
        source_ref="urn:ops:capacity_review_q4",
        recorded_at="2026-12-20T12:30:00Z",
        valid_from="2026-10-01T00:00:00Z",
        valid_to=None,
    )
    assert r1["episode_sha256"] == r2["episode_sha256"]
    assert r1["recorded_at"] == "2026-12-20T12:30:00Z"
    assert r1["valid_from"] == "2026-10-01T00:00:00Z"
    assert r1["valid_to"] is None
    assert r1["table_count"] == 1
    assert r1["atom_count"] == 4

    prose_atoms = [a for a in r1["atoms"] if a["atom_kind"] == "prose_statement"]
    table_atoms = [a for a in r1["atoms"] if a["atom_kind"] == "table_row"]
    assert len(prose_atoms) == 2
    assert len(table_atoms) == 2

    # First table row had closed historical window [2026-07-01, 2026-09-30]
    row0 = table_atoms[0]
    assert row0["episode_id"] == "ep_capacity_2026_q4"
    assert row0["source_ref"] == "urn:ops:capacity_review_q4"
    assert row0["recorded_at"] == "2026-12-20T12:30:00Z"
    assert row0["valid_from"] == "2026-07-01T00:00:00Z"
    assert row0["valid_to"] == "2026-09-30T00:00:00Z"
    assert row0["confidence_0_100"] == 91.25
    assert row0["structured_fields"]["queue_shard"] == "q_alpha"
    assert row0["structured_fields"]["max_batch"] == "128"
    assert len(row0["atom_sha256"]) == 64

    # Second table row had open-ended 'current' valid_to -> None and higher freshness than closed row0
    row1 = table_atoms[1]
    assert row1["valid_from"] == "2026-10-01T00:00:00Z"
    assert row1["valid_to"] is None
    assert row1["confidence_0_100"] == 96.0
    assert row1["freshness_0_100"] > row0["freshness_0_100"]

    # Inverted validity interval fails closed
    with pytest.raises(ValueError, match="valid_to"):
        ingest_bitemporal_episode(
            "Baseline note.",
            episode_id="ep_bad_window",
            source_ref="urn:ops:bad_window",
            valid_from="2026-12-10T00:00:00Z",
            valid_to="2026-12-01T00:00:00Z",
        )


def test_secret_firewall_blocks_raw_and_html_entity_encoded_secrets() -> None:
    fake_tok = "gh" + "p_" + ("Qr78St90" * 4)
    with pytest.raises(ValueError, match="SecretFirewallGate"):
        ingest_bitemporal_episode(
            f"Credential leak in notes: {fake_tok}",
            episode_id="ep_leak_1",
            source_ref="urn:ops:leak_1",
        )

    # HTML character entity obfuscated prefix 'gh&#112;_...' reconstructed inside HTML table parser
    obfuscated_html = (
        "<table><tr><th>Key</th><th>Token</th></tr>"
        + f"<tr><td>ci_bot</td><td>gh&#112;_{'Qr78St90' * 4}</td></tr></table>"
    )
    with pytest.raises(ValueError, match="SecretFirewallGate"):
        ingest_bitemporal_episode(
            obfuscated_html,
            episode_id="ep_leak_html",
            source_ref="urn:ops:leak_html",
            fmt="html",
        )


def test_cli_ingest_episode_and_mcp_tool_call(tmp_path: Path, capsys) -> None:
    ep_file = tmp_path / "episode_input.csv"
    ep_file.write_text(
        "metric_id,target_value,effective_from\n"
        "error_budget_pct,99.95,2026-11-01T00:00:00Z\n"
        "recovery_rto_sec,30,2026-11-01T00:00:00Z\n",
        encoding="utf-8",
    )
    receipt_out = tmp_path / "episode_receipt.json"

    rc = cli_main(
        [
            "ingest-episode",
            str(ep_file),
            "--episode-id",
            "ep_cli_csv_01",
            "--source-ref",
            "urn:cli:csv_01",
            "--recorded-at",
            "2026-12-21T01:00:00Z",
            "--format",
            "csv",
            "--out",
            str(receipt_out),
        ]
    )
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["ok"] is True
    assert cli_payload["table_count"] == 1
    assert cli_payload["atom_count"] == 2
    assert receipt_out.is_file()
    assert json.loads(receipt_out.read_text(encoding="utf-8"))["episode_sha256"] == cli_payload["episode_sha256"]

    # CLI secret firewall failure exits with code 1
    fake_sk = "sk" + "-" + ("Lm34Np56Qr78St90Uv12")
    rc_bad = cli_main(
        [
            "ingest-episode",
            "--text",
            f"key={fake_sk}",
            "--episode-id",
            "ep_cli_bad",
            "--source-ref",
            "urn:cli:bad",
        ]
    )
    assert rc_bad == 1
    err_json = json.loads(capsys.readouterr().err)
    assert err_json["ok"] is False
    assert "SecretFirewallGate" in err_json["error"]

    # MCP tools/call ingest_bitemporal_episode
    mcp_resp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 801,
            "method": "tools/call",
            "params": {
                "name": "ingest_bitemporal_episode",
                "arguments": {
                    "raw_text": (
                        "Release readiness verified.\n\n"
                        "<table><tr><th>Gate</th><th>Score</th></tr>"
                        "<tr><td>isolation_smoke</td><td>100</td></tr></table>"
                    ),
                    "episode_id": "ep_mcp_01",
                    "source_ref": "urn:mcp:release_01",
                    "recorded_at": "2026-12-21T03:00:00Z",
                    "valid_from": "2026-12-21T00:00:00Z",
                },
            },
        }
    )
    assert mcp_resp is not None
    assert mcp_resp["result"]["isError"] is False
    mcp_data = json.loads(mcp_resp["result"]["content"][0]["text"])
    assert mcp_data["episode_id"] == "ep_mcp_01"
    assert mcp_data["table_count"] == 1
    assert mcp_data["atom_count"] == 2
    assert len(mcp_data["episode_sha256"]) == 64

    # MCP missing required params returns -32602
    bad_mcp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 802,
            "method": "tools/call",
            "params": {
                "name": "ingest_bitemporal_episode",
                "arguments": {"raw_text": "hello"},
            },
        }
    )
    assert bad_mcp is not None
    assert bad_mcp["error"]["code"] == -32602
