"""Tests for the 100K+ question-set factory and closed-loop analog adaptation engine."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from org_brain_generator.question_set_engine import (
    build_question_set_catalog,
    compute_org_readiness_profile,
    compute_universe_summary,
    export_explorer_html,
    export_interview_pack,
    ingest_analog_answer,
    search_question_sets,
    select_adaptive_next_batch,
)


def test_universe_summary_exceeds_billions_with_8_families_stages_topologies() -> None:
    u = compute_universe_summary()
    assert u["roles_count"] == 64
    assert u["personalities_count"] == 16
    assert u["tech_stacks_count"] == 32
    assert u["situations_count"] == 80
    assert u["org_profiles_count"] == 32
    assert u["lifecycle_stages_count"] == 12
    assert u["system_topologies_count"] == 12
    assert u["question_families_count"] == 10
    assert u["total_addressable_question_sets"] == 120_795_955_200


def test_build_catalog_search_and_full_axis_coverage(tmp_path: Path) -> None:
    db_path = tmp_path / "qsets.sqlite"
    receipt = build_question_set_catalog(db_path, target_sets=2400)
    assert receipt["question_sets_indexed"] == 2400
    assert receipt["total_probes_indexed"] == 7200
    cov = receipt["coverage"]
    assert cov["family_id"] == 10
    assert cov["stage_id"] == 12
    assert cov["topology_id"] == 12
    assert cov["org_profile_id"] == 32
    assert cov["role_id"] == 64
    assert cov["personality_id"] == 16
    assert cov["stack_id"] == 32
    assert cov["situation_id"] == 80

    hits = search_question_sets(db_path, "falsifier OR contention", limit=10)
    assert len(hits) == 10
    assert "explicit_probe" in hits[0]
    assert "implicit_probe" in hits[0]
    assert "falsifier_probe" in hits[0]
    assert isinstance(hits[0]["evidence_artifacts"], list)


def test_closed_loop_answer_contention_followup_and_readiness(tmp_path: Path) -> None:
    db_path = tmp_path / "loop.sqlite"
    build_question_set_catalog(db_path, target_sets=640)

    org_id = "org_alpha_test"
    batch_1 = select_adaptive_next_batch(
        db_path=db_path,
        org_id=org_id,
        org_profile_id="developer_tools_vendor",
        stage_id="growth",
        topology_id="multi_tenant_saas_core",
        budget=12,
    )
    assert len(batch_1) == 12
    families_hit = {b["family_id"] for b in batch_1}
    assert len(families_hit) >= 5

    # Two roles disagree strongly on the first question set -> hot contention triggered.
    contested_id = batch_1[0]["set_id"]
    a1 = ingest_analog_answer(
        db_path=db_path,
        org_id=org_id,
        set_id=contested_id,
        respondent_role="principal_architect",
        answer_summary="Primary audit shows rollback completes cleanly in under one hour.",
        confidence_0_100=90.0,
        strength_0_100=85.0,
        freshness_0_100=92.0,
        evidence_refs=["runbook_rev_4"],
    )
    assert a1["contention_0_100"] == 0.0
    assert a1["is_verified"] is True

    a2 = ingest_analog_answer(
        db_path=db_path,
        org_id=org_id,
        set_id=contested_id,
        respondent_role="site_reliability_lead",
        answer_summary="Recent staging drill failed schema restore and left partial writes.",
        confidence_0_100=25.0,
        strength_0_100=80.0,
        freshness_0_100=90.0,
        evidence_refs=["drill_log_2026_12"],
    )
    assert a2["contention_0_100"] == 65.0
    assert a2["needs_followup"] is True
    assert a2["followup_trigger"] == "high_contention"
    assert a2["is_verified"] is False

    # Answer a second question set cleanly with aligned high confidence.
    aligned_id = batch_1[1]["set_id"]
    a3 = ingest_analog_answer(
        db_path=db_path,
        org_id=org_id,
        set_id=aligned_id,
        respondent_role="security_architect",
        answer_summary="Boundary policy validated against dated access audit.",
        confidence_0_100=84.0,
        strength_0_100=82.0,
        freshness_0_100=88.0,
    )
    assert a3["is_verified"] is True

    readiness = compute_org_readiness_profile(db_path, org_id)
    assert readiness["answered_sets"] == 2
    assert readiness["verified_sets"] == 1
    assert len(readiness["contention_hotspots"]) == 1
    assert readiness["contention_hotspots"][0]["set_id"] == contested_id

    # Next adaptive batch must elevate contested_id for follow-up.
    batch_2 = select_adaptive_next_batch(
        db_path=db_path,
        org_id=org_id,
        org_profile_id="developer_tools_vendor",
        stage_id="growth",
        topology_id="multi_tenant_saas_core",
        budget=12,
    )
    contested_items = [b for b in batch_2 if b["set_id"] == contested_id]
    assert contested_items and "contention_followup" in contested_items[0]["reasons"]

    # Round-trip pack export + offline HTML explorer.
    pack = export_interview_pack(
        db_path=db_path,
        org_id=org_id,
        org_profile_id="developer_tools_vendor",
        out_dir=tmp_path / "pack",
        stage_id="growth",
        topology_id="multi_tenant_saas_core",
        budget=8,
    )
    pack_data = json.loads(Path(pack["json_path"]).read_text(encoding="utf-8"))
    assert pack_data["schema_id"] == "universal.org_interview_pack.v1"
    assert len(pack_data["question_sets"]) == 8
    assert Path(pack["md_path"]).is_file()

    exp = export_explorer_html(db_path, tmp_path / "explorer.html", sample_per_family=2)
    html_text = Path(exp["html_path"]).read_text(encoding="utf-8")
    assert "http://" not in html_text and "https://" not in html_text
    assert "\u2014" not in html_text
    assert exp["samples_embedded"] == 20

    conn = sqlite3.connect(str(db_path))
    try:
        ev_count = conn.execute("SELECT COUNT(*) FROM answer_events").fetchone()[0]
        assert ev_count == 3
    finally:
        conn.close()
