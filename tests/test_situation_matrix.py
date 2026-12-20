"""Tests for combinatorial situations, explicit/implicit questions, diffs, and business prioritization."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from org_brain_generator.analog_epistemic import AnalogConfigError
from org_brain_generator.cli import main as cli_main
from org_brain_generator.situation_matrix import (
    compare_contexts,
    describe_matrix_universe,
    export_catalog_sqlite,
    generate_situation_catalog,
    prioritize_for_business,
)


def test_matrix_universe_cardinality_and_full_axis_coverage() -> None:
    u = describe_matrix_universe()
    assert u["roles_count"] == 64
    assert u["personalities_count"] == 16
    assert u["tech_stacks_count"] == 32
    assert u["situations_count"] == 80
    assert u["org_profiles_count"] == 32
    assert u["total_theoretical_contexts"] == 83886080

    cat = generate_situation_catalog(target_situations=4800)
    assert cat["situation_count"] == 4800
    assert cat["question_count"] == 9600
    assert cat["explicit_question_count"] == 4800
    assert cat["implicit_question_count"] == 4800
    assert cat["coverage"] == {
        "roles_covered": 64,
        "personalities_covered": 16,
        "stacks_covered": 32,
        "situations_covered": 80,
        "org_profiles_covered": 32,
    }


def test_sqlite_fts5_export_supports_explicit_and_implicit_search(tmp_path: Path) -> None:
    cat = generate_situation_catalog(target_situations=240)
    db_path = tmp_path / "sit_catalog.sqlite"
    receipt = export_catalog_sqlite(cat, db_path)
    assert receipt["contexts_indexed"] == 240
    assert receipt["questions_indexed"] == 480

    conn = sqlite3.connect(str(db_path))
    exp_hits = conn.execute(
        "SELECT COUNT(*) FROM questions_fts WHERE questions_fts MATCH 'implicit'"
    ).fetchone()[0]
    imp_rows = conn.execute(
        "SELECT COUNT(*) FROM questions_fts WHERE question_mode = 'implicit'"
    ).fetchone()[0]
    conn.close()
    assert imp_rows == 240
    assert exp_hits > 0


def test_compare_contexts_detects_personality_friction_and_stack_delta() -> None:
    diff = compare_contexts(
        {
            "role_id": "growth_lead",
            "personality_id": "speed_biased_builder",
            "stack_id": "kubernetes_microservices",
            "situation_id": "launch_go_no_go",
            "org_profile_id": "multi_tenant_saas_platform",
        },
        {
            "role_id": "chief_security",
            "personality_id": "risk_averse_guardian",
            "stack_id": "sqlite_local_stdlib",
            "situation_id": "secret_exposure_drill",
            "org_profile_id": "solo_creator_operator",
        },
    )
    assert diff["friction_alert"] is True
    assert diff["personality_divergence_0_100"] > 50.0
    assert diff["complexity_delta_a_minus_b"] > 50.0
    assert len(diff["unique_implicit_questions_a"]) == 2
    assert len(diff["unique_implicit_questions_b"]) == 2


def test_prioritize_for_business_differs_by_org_and_blends_measured_feedback() -> None:
    saas = prioritize_for_business(
        {
            "org_profile_id": "multi_tenant_saas_platform",
            "stack_ids": ["edge_serverless_kv_sql", "multi_agent_mcp_fleet"],
            "active_roles": ["chief_security", "platform_sre", "product_manager"],
            "personality_mix": ["speed_biased_builder", "risk_averse_guardian", "analytical_skeptic"],
        },
        top_k=6,
    )
    solo = prioritize_for_business(
        {
            "org_profile_id": "solo_creator_operator",
            "stack_ids": ["sqlite_local_stdlib", "spreadsheet_nocode_ops"],
            "active_roles": ["chief_executive", "growth_lead"],
            "personality_mix": ["speed_biased_builder", "metric_optimizer"],
        },
        top_k=6,
    )
    assert saas["top_priorities"][0]["origin"] == "modeled"
    assert saas["measured_feedback_situations"] == 0
    assert saas["top_priorities"][0]["business_fit_0_100"] < 99.0
    assert saas["top_priorities"][0]["business_fit_0_100"] > saas["top_priorities"][5]["business_fit_0_100"]
    assert saas["top_priorities"][0]["situation_id"] in {"secret_exposure_drill", "cross_tenant_audit", "outage_recovery"}
    assert saas["top_priorities"][0]["business_fit_0_100"] > solo["top_priorities"][0]["business_fit_0_100"]
    assert saas["top_personality_friction_pairs"][0]["divergence_0_100"] > 42.0

    with_fb = prioritize_for_business(
        {
            "org_profile_id": "solo_creator_operator",
            "stack_ids": ["sqlite_local_stdlib"],
            "active_roles": ["chief_executive"],
            "personality_mix": ["speed_biased_builder"],
        },
        outcome_feedback=[{"situation_id": "stale_doc_cleanup", "helped_0_100": 99.0}],
        top_k=24,
    )
    assert with_fb["measured_feedback_situations"] == 1
    stale_row = next(r for r in with_fb["top_priorities"] if r["situation_id"] == "stale_doc_cleanup")
    assert stale_row["origin"] == "measured_blended"
    assert (stale_row["interval_high"] - stale_row["interval_low"]) < 15.0


def test_invalid_target_fails_closed() -> None:
    with pytest.raises(AnalogConfigError):
        generate_situation_catalog(target_situations=0)


def test_cli_situation_commands_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["situation-stats"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["total_theoretical_contexts"] == 83886080

    db_out = tmp_path / "cli_cat.sqlite"
    assert cli_main(["situation-generate", "--count", "60", "--sqlite-out", str(db_out)]) == 0
    gen_out = json.loads(capsys.readouterr().out)
    assert gen_out["situation_count"] == 60
    assert db_out.is_file()

    biz_in = tmp_path / "biz.json"
    biz_in.write_text(
        json.dumps(
            {
                "org_profile_id": "regulated_enterprise",
                "stack_ids": ["hybrid_cloud_vpc_iam"],
                "active_roles": ["chief_security", "compliance_auditor"],
                "personality_mix": ["risk_averse_guardian", "creative_explorer"],
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["situation-prioritize", str(biz_in), "--top-k", "5"]) == 0
    pri_out = json.loads(capsys.readouterr().out)
    assert len(pri_out["top_priorities"]) == 5
