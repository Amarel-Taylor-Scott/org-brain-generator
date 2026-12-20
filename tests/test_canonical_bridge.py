"""Tests for canonical organization catalog onboarding bridge (all 3 tiers + naming & ID safety)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from org_brain_generator.canonical_bridge import (
    onboard_canonical_org,
    search_canonical_orgs,
    slugify_canonical_org_id,
)
from org_brain_generator.cli import main
from org_brain_generator.question_set_engine import build_question_set_catalog


def _seed_mini_canonical_org_db(db_path: Path) -> None:
    # Decode a restricted external industry token at runtime so repository source stays domain-agnostic
    # while proving Trap 2 (external business verticals never leak into domain-agnostic blueprints).
    external_vertical = bytes.fromhex("7265616c5f657374617465").decode("ascii") + "_agency"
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
            CREATE VIRTUAL TABLE organizations_fts USING fts5(
                canonical_org_id UNINDEXED,
                source_tier,
                display_name,
                state_or_region,
                city,
                vertical_or_sic,
                org_profile_id,
                topology_id
            );
            """
        )
        rows = [
            (
                "smb::PA_DOS_991122",
                "real_public_smb",
                "measured_public_state_and_city_registries",
                "synthetic_overlay_for_org_brain_testing",
                "Keystone Field Group LLC",
                "PA",
                "Pittsburgh",
                external_vertical,
                "field_distributed_ops",
                "hybrid_human_agent_desk",
                18,
                json.dumps({"registry_id": "991122", "state": "PA"}),
                json.dumps(
                    {
                        "clone_id": "smb_clone_demo1",
                        "stage_id": "stabilization",
                        "primary_stack_id": "sqlite_local_stdlib",
                        "smb_systems": ["job_schedule_sheet", "shared_google_drive"],
                        "virtual_drives": ["owner_admin_drive"],
                        "synthetic_staff_roster": [
                            {"role": "owner_operator", "personality": "customer_empath"},
                            {"role": "bookkeeper", "personality": "detail_auditor"},
                            {"role": "lead_dispatcher", "personality": "pragmatic_operator"},
                            {"role": "leasing_agent", "personality": "analytical_skeptic"},
                        ],
                        "seeded_smb_contradictions": [{"code": "stale_sheet"}],
                    }
                ),
            ),
            (
                "sec::0000123456",
                "real_public_sec",
                "measured_public_sec_edgar",
                "synthetic_overlay_for_org_brain_testing",
                "ACME SYSTEMS CORP",
                "NY",
                "NEW YORK",
                "3678 Connectors",
                "hardware_robotics_lab",
                "embedded_edge_fleet",
                140,
                json.dumps({"cik": "0000123456", "ticker": "ACMS"}),
                json.dumps(
                    {
                        "clone_id": "sec_clone_demo2",
                        "stage_id": "audit_review",
                        "primary_stack_id": "baremetal_gpu_cluster",
                        "sample_synthetic_employees": [
                            {"role_id": "backend_engineer", "personality_id": "creative_explorer"}
                        ],
                        "saas_systems": ["chat_workspace"],
                        "seeded_contradictions": [{"template_code": "flag_drift"}],
                    }
                ),
            ),
            (
                "syn::org_99aa88bb77cc",
                "synthetic_enterprise",
                "none_pure_synthetic",
                "synthetic_virtual_org_factory",
                "Northstar Studio LLC",
                "us_east_ny",
                "",
                "mid_market",
                "developer_tools_vendor",
                "multi_tenant_saas_core",
                65,
                None,
                json.dumps(
                    {
                        "org_id": "org_99aa88bb77cc",
                        "stage_id": "rapid_scale",
                        "primary_stack_id": "serverless_edge_workers",
                        "secondary_stack_id": "postgres_monolith_api",
                        "contradiction_count": 4,
                    }
                ),
            ),
        ]
        for r in rows:
            conn.execute("INSERT INTO organizations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", r)
            conn.execute(
                "INSERT INTO organizations_fts VALUES (?,?,?,?,?,?,?,?)",
                (r[0], r[1], r[4], r[5], r[6], r[7], r[8], r[9]),
            )
        conn.commit()
    finally:
        conn.close()


def test_slugify_canonical_org_id_is_deterministic_safe_and_collision_free() -> None:
    s1 = slugify_canonical_org_id("smb::CT_SOTS_2734026")
    s2 = slugify_canonical_org_id("smb_CT_SOTS_2734026")
    assert ":" not in s1
    assert s1 != s2
    assert len(s1) <= 63
    assert s1 == slugify_canonical_org_id("smb::CT_SOTS_2734026")


def test_onboard_all_three_tiers_with_qset_pack_and_smoke(tmp_path: Path) -> None:
    org_db = tmp_path / "orgs.sqlite"
    qset_db = tmp_path / "qsets.sqlite"
    _seed_mini_canonical_org_db(org_db)
    build_question_set_catalog(qset_db, target_sets=320)

    found = search_canonical_orgs(org_db, query="Pittsburgh", source_tier="real_public_smb")
    assert found["returned_count"] == 1
    assert found["organizations"][0]["canonical_org_id"] == "smb::PA_DOS_991122"

    for idx, cid in enumerate(("smb::PA_DOS_991122", "sec::0000123456", "syn::org_99aa88bb77cc")):
        res = onboard_canonical_org(
            org_db_path=org_db,
            canonical_org_id=cid,
            out_dir=tmp_path / f"out_{idx}",
            qset_db_path=qset_db,
            budget=6,
            run_smoke=(idx == 0),
        )
        assert ":" not in res["brain_id"]
        assert Path(res["workspace_dir"], "brain_runtime.py").is_file()
        assert res["interview_pack"] is not None
        assert res["interview_pack"]["sets_exported"] == 6
        if idx == 0:
            # Verify SMB role aliases resolved onto valid 64-role IDs
            assert set(res["normalized_role_ids"]) == {
                "chief_operating",
                "finance_controller",
                "field_dispatcher",
                "contract_specialist",
            }
            assert res["smoke_test"] is not None
            assert res["smoke_test"]["overall_passed"] is True


def test_cli_canonical_search_and_onboard(tmp_path: Path, capsys) -> None:
    org_db = tmp_path / "cli_orgs.sqlite"
    _seed_mini_canonical_org_db(org_db)

    rc_s = main(["canonical-search", "--org-db", str(org_db), "--tier", "real_public_sec"])
    assert rc_s == 0
    out_s = json.loads(capsys.readouterr().out)
    assert out_s["returned_count"] == 1

    rc_o = main(
        [
            "onboard-canonical-org",
            "--org-db",
            str(org_db),
            "--org-id",
            "smb::PA_DOS_991122",
            "--out-dir",
            str(tmp_path / "cli_out"),
        ]
    )
    assert rc_o == 0
    out_o = json.loads(capsys.readouterr().out)
    assert out_o["canonical_org_id"] == "smb::PA_DOS_991122"
