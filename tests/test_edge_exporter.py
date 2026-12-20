"""Tests for hosted_edge_vault bulk-upsert bundle exporter and tier fit recommendations."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from org_brain_generator.blueprint import load_preset
from org_brain_generator.canonical_bridge import onboard_canonical_org
from org_brain_generator.cli import _build_parser, main
from org_brain_generator.edge_exporter import (
    export_edge_bundle,
    load_edge_exporter_grid,
    recommend_tier_fit,
)
from org_brain_generator.gates import (
    AbsoluteHomePathGate,
    DomainAgnosticNamingGate,
    SecretFirewallGate,
    ZeroEmDashGate,
)
from org_brain_generator.generator import generate_workspace
from org_brain_generator.question_set_engine import build_question_set_catalog


def _seed_exporter_org_db(db_path: Path, secret_in_summary: bool = False) -> None:
    fake_token = "gh" + "p_" + ("Ab12Cd34" * 4)
    conflict_note = (
        f"Token leak {fake_token} inside sheet."
        if secret_in_summary
        else "Quote ledger holds outdated unit cost compared with supplier order export."
    )
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE organizations (
                canonical_org_id TEXT PRIMARY KEY,
                source_tier TEXT NOT NULL,
                origin_facts TEXT NOT NULL,
                origin_overlay TEXT NOT NULL,
                display_name TEXT NOT NULL,
                state_or_region TEXT NOT NULL,
                city TEXT NOT NULL,
                vertical_or_sic TEXT NOT NULL,
                org_profile_id TEXT NOT NULL,
                topology_id TEXT NOT NULL,
                staff_count INTEGER NOT NULL,
                real_public_facts_json TEXT,
                synthetic_overlay_json TEXT NOT NULL
            );
            """
        )
        conn.execute(
            "INSERT INTO organizations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "smb::NY_DOS_774411",
                "real_public_smb",
                "measured_public_state_and_city_registries",
                "synthetic_overlay_for_org_brain_testing",
                "Northriver Operations Group LLC",
                "NY",
                "Albany",
                "general_operations",
                "field_distributed_ops",
                "hybrid_human_agent_desk",
                22,
                json.dumps({"registry_id": "774411", "state": "NY"}),
                json.dumps(
                    {
                        "clone_id": "smb_clone_774411",
                        "stage_id": "stabilization",
                        "primary_stack_id": "sqlite_local_stdlib",
                        "smb_systems": ["job_schedule_sheet", "vendor_orders_csv"],
                        "virtual_drives": ["owner_admin_drive"],
                        "synthetic_staff_roster": [
                            {"role": "owner_operator", "personality": "customer_empath"},
                            {"role": "lead_dispatcher", "personality": "pragmatic_operator"},
                        ],
                        "seeded_smb_contradictions": [
                            {
                                "item_id": "c_stale_quote",
                                "code": "stale_quote_table",
                                "family_id": "epistemic_baseline",
                                "source_a": "estimate_sheet",
                                "source_b": "vendor_orders_csv",
                                "summary": conflict_note,
                                "contention_0_100": 58.25,
                            },
                            {
                                "item_id": "c_unsynced_csv",
                                "code": "unsynced_desktop_export",
                                "family_id": "resilience_and_recovery_time",
                                "source_a": "desktop_csv",
                                "source_b": "shared_drive",
                                "summary": "Local workstation holds unsynced exports missing from shared drive.",
                                "contention_0_100": 47.10,
                            },
                        ],
                    }
                ),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def test_tier_fit_recommendation_boundaries() -> None:
    grid = load_edge_exporter_grid()
    tier_ids = [t["tier_id"] for t in grid["tier_thresholds"]]
    assert tier_ids == [
        "free_sandbox",
        "pro",
        "team_ops",
        "agency",
        "agency_scale",
        "enterprise_fleet",
    ]
    assert recommend_tier_fit(1, approved_count=1, draft_count=0, exporter_grid=grid)["recommended_tier"] == "free_sandbox"
    assert recommend_tier_fit(25, approved_count=20, draft_count=5, exporter_grid=grid)["recommended_tier"] == "free_sandbox"
    assert recommend_tier_fit(26, approved_count=20, draft_count=6, exporter_grid=grid)["recommended_tier"] == "pro"
    assert recommend_tier_fit(250, approved_count=200, draft_count=50, exporter_grid=grid)["recommended_tier"] == "pro"
    assert recommend_tier_fit(251, approved_count=200, draft_count=51, exporter_grid=grid)["recommended_tier"] == "team_ops"
    assert recommend_tier_fit(1000, approved_count=900, draft_count=100, vault_count=3, exporter_grid=grid)["recommended_tier"] == "team_ops"
    assert recommend_tier_fit(12, approved_count=8, draft_count=4, vault_count=3, exporter_grid=grid)["recommended_tier"] == "team_ops"
    assert recommend_tier_fit(1001, approved_count=900, draft_count=101, exporter_grid=grid)["recommended_tier"] == "agency"
    assert recommend_tier_fit(12, approved_count=8, draft_count=4, vault_count=4, exporter_grid=grid)["recommended_tier"] == "agency"
    assert recommend_tier_fit(2500, approved_count=2000, draft_count=500, vault_count=10, exporter_grid=grid)["recommended_tier"] == "agency"
    assert recommend_tier_fit(2501, approved_count=2000, draft_count=501, vault_count=10, exporter_grid=grid)["recommended_tier"] == "agency_scale"
    assert recommend_tier_fit(100, approved_count=80, draft_count=20, vault_count=11, exporter_grid=grid)["recommended_tier"] == "agency_scale"
    assert recommend_tier_fit(10000, approved_count=9000, draft_count=1000, vault_count=35, exporter_grid=grid)["recommended_tier"] == "agency_scale"
    assert recommend_tier_fit(10001, approved_count=9000, draft_count=1001, vault_count=35, exporter_grid=grid)["recommended_tier"] == "enterprise_fleet"
    assert recommend_tier_fit(100, approved_count=80, draft_count=20, vault_count=36, exporter_grid=grid)["recommended_tier"] == "enterprise_fleet"


def test_export_edge_bundle_from_canonical_org_and_qsets(tmp_path: Path) -> None:
    org_db = tmp_path / "orgs.sqlite"
    qset_db = tmp_path / "qsets.sqlite"
    out_bundle = tmp_path / "org_bundle.json"
    _seed_exporter_org_db(org_db)
    build_question_set_catalog(qset_db, target_sets=320)

    bundle = export_edge_bundle(
        out_path=out_bundle,
        org_db_path=org_db,
        canonical_org_id="smb::NY_DOS_774411",
        qset_db_path=qset_db,
        qset_budget=4,
    )
    assert out_bundle.is_file()
    persisted = json.loads(out_bundle.read_text(encoding="utf-8"))
    assert persisted["schema_id"] == "universal.edge_vault_upsert_bundle.v1"
    assert bundle["record_counts"]["approved_count"] >= 5
    assert bundle["record_counts"]["draft_count"] == 6
    assert bundle["record_counts"]["hold_pending_draft_ready"] is True
    assert bundle["tier_fit_recommendation"]["recommended_tier"] == "free_sandbox"
    assert bundle["tier_fit_recommendation"]["hold_pending_draft_activates"] is True

    upload = bundle["upload_instructions"]
    assert upload["http_method"] == "POST"
    assert upload["endpoint_path"] == "/api/v1/scoped-records/bulk-upsert"
    assert "TELEION_API_KEY" in upload["required_env_vars"]
    assert "http://" not in json.dumps(upload)
    assert "https://" not in json.dumps(upload)

    required_record_keys = {"topic_key", "title", "body_text", "status", "source_ref", "tags"}
    for rec in bundle["records"]:
        assert required_record_keys.issubset(rec.keys())
        assert rec["status"] in {"approved", "draft"}
        assert isinstance(rec["tags"], list)

    raw_text = out_bundle.read_text(encoding="utf-8")
    assert DomainAgnosticNamingGate().scan_text(raw_text).passed
    assert ZeroEmDashGate().scan_text(raw_text).passed
    assert AbsoluteHomePathGate().scan_text(raw_text).passed
    assert SecretFirewallGate().scan_text(raw_text).passed


def test_export_edge_bundle_from_generated_and_onboarded_workspaces(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws_direct"
    bp = load_preset("research_verification_brain")
    generate_workspace(bp, ws_dir)

    db_file = ws_dir / "brain.sqlite"
    subprocess.run(
        [sys.executable, str(ws_dir / "brain_runtime.py"), "init", "--db", str(db_file)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(ws_dir / "brain_runtime.py"),
            "ingest",
            "--db",
            str(db_file),
            "--namespace",
            "tenant_alpha",
            "--entity-key",
            "policy_alpha",
            "--title",
            "Approved Baseline Control",
            "--body",
            "Verified operational threshold for tenant_alpha.",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    conn = sqlite3.connect(str(db_file))
    try:
        conn.execute(
            "INSERT INTO source_lineage VALUES (?,?,?,?,?,?,?)",
            ("src_1", "src_1", "tenant_alpha", "primary", "doc:1", "2026-12-01T00:00:00Z", "2026-12-01T00:00:00Z"),
        )
        conn.execute(
            "INSERT INTO claims VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "clm_a",
                "tenant_alpha",
                "sla_target",
                "response_minutes",
                "15",
                "2026-12-01T00:00:00Z",
                "2026-12-01T00:00:00Z",
                "2026-12-01T00:00:00Z",
                "2026-12-01T00:00:00Z",
                None,
                1,
                "src_1",
                "high",
            ),
        )
        conn.execute(
            "INSERT INTO claims VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "clm_b",
                "tenant_alpha",
                "sla_target",
                "response_minutes",
                "60",
                "2026-12-02T00:00:00Z",
                "2026-12-02T00:00:00Z",
                "2026-12-02T00:00:00Z",
                "2026-12-02T00:00:00Z",
                None,
                1,
                "src_1",
                "high",
            ),
        )
        conn.commit()
    finally:
        conn.close()

    ws_bundle_path = tmp_path / "ws_bundle.json"
    ws_bundle = export_edge_bundle(out_path=ws_bundle_path, workspace_dir=ws_dir)
    assert ws_bundle["provenance"]["source_mode"] == "generated_workspace"
    assert any(r["topic_key"] == "record.tenant_alpha.policy_alpha" and r["status"] == "approved" for r in ws_bundle["records"])
    assert any("claim_mismatch" in r["topic_key"] and r["status"] == "draft" for r in ws_bundle["records"])

    # Also verify exporting an onboarded container directory with interview_pack
    org_db = tmp_path / "onboard_orgs.sqlite"
    qset_db = tmp_path / "onboard_qsets.sqlite"
    onboard_dir = tmp_path / "onboarded_container"
    _seed_exporter_org_db(org_db)
    build_question_set_catalog(qset_db, target_sets=160)
    onboard_canonical_org(org_db, "smb::NY_DOS_774411", onboard_dir, qset_db_path=qset_db, budget=3)

    container_bundle = export_edge_bundle(workspace_dir=onboard_dir)
    assert container_bundle["record_counts"]["draft_count"] == 3


def test_secret_firewall_blocks_tainted_bundle_and_cli_round_trip(tmp_path: Path, capsys) -> None:
    tainted_db = tmp_path / "tainted.sqlite"
    _seed_exporter_org_db(tainted_db, secret_in_summary=True)
    with pytest.raises(ValueError, match="SecretFirewallGate"):
        export_edge_bundle(org_db_path=tainted_db, canonical_org_id="smb::NY_DOS_774411")

    clean_db = tmp_path / "clean.sqlite"
    _seed_exporter_org_db(clean_db, secret_in_summary=False)
    cli_out = tmp_path / "cli_edge_bundle.json"
    rc = main(
        [
            "export-edge-bundle",
            "--org-db",
            str(clean_db),
            "--org-id",
            "smb::NY_DOS_774411",
            "--out",
            str(cli_out),
            "--regime",
            "strict_enterprise",
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["ok"] is True
    assert summary["schema_id"] == "universal.edge_vault_upsert_bundle.v1"
    assert "TELEION_API_KEY" in summary["required_env_vars"]
    assert cli_out.is_file()

    # Verify export-edge-bundle is registered in CLI parser choices
    parser = _build_parser()
    sub_choices = [
        set(action.choices.keys())
        for action in parser._actions
        if hasattr(action, "choices") and isinstance(action.choices, dict)
    ][0]
    assert "export-edge-bundle" in sub_choices
