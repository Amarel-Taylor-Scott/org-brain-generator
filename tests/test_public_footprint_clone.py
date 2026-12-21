"""Tests for public-footprint digital clone synthesis, explicit transition routing, and analog artifact classification."""

from __future__ import annotations

import json
from pathlib import Path

from org_brain_generator.cli import main as cli_main
from org_brain_generator.gates import (
    DomainAgnosticNamingGate,
    StdlibOnlyImportGate,
    ZeroEmDashGate,
    ZeroHardcodedValuesAstGate,
)
from org_brain_generator.mcp_server import handle_mcp_message
from org_brain_generator.public_footprint_clone import (
    classify_org_artifact,
    evaluate_explicit_transition,
    fingerprint_public_footprint,
    load_public_clone_grid,
    run_clone_refinement_trial,
    synthesize_public_clone,
)


_SAMPLE_PUBLIC_URL = "https://northvalley.example/"


def _sample_entity() -> dict:
    return {
        "entity_id": "ent_north_valley_ops",
        "entity_name": "North Valley Field Operations LLC",
        "archetype_id": "field_distributed_ops",
        "jurisdiction": "PA",
        "public_url": _SAMPLE_PUBLIC_URL,
        "html_text": (
            "<!doctype html><html><head>"
            "<title>North Valley Field Operations</title>"
            '<meta name="generator" content="WordPress 6.6" />'
            '<link rel="stylesheet" href="/wp-content/themes/nv/style.css" />'
            '<script type="application/ld+json">{"@type":"Organization","areaServed":"Pennsylvania","description":"Regional service dispatch"}</script>'
            "</head><body>"
            '<form action="/quote.php"><input type="email" name="contact" /></form>'
            '<a href="https://calendly.com/northvalley">Schedule</a>'
            "</body></html>"
        ),
        "http_headers": {
            "CF-Ray": "89ab123456-EWR",
            "X-Edge-Cache": "HIT",
            "X-Powered-By": "PHP/8.3",
            "Content-Type": "text/html; charset=utf-8",
        },
        "registry_records": [
            {
                "source_dataset": "state_entity_registry",
                "registry_id": "REG-0014960311",
                "state": "PA",
                "entity_type": "Limited Liability Company",
            }
        ],
    }


def test_fingerprint_detects_wordpress_php_edge_cdn_and_json_ld() -> None:
    fp = fingerprint_public_footprint(
        public_url=_SAMPLE_PUBLIC_URL,
        html_text=_sample_entity()["html_text"],
        http_headers=_sample_entity()["http_headers"],
    )
    by_id = {d["technology_id"]: d["confidence_0_100"] for d in fp["detected_technologies"]}
    assert fp["https_detected"] is True
    assert fp["json_ld_count"] == 1
    assert by_id["wordpress_cms"] >= 70.0
    assert by_id["php_runtime"] >= 70.0
    assert by_id["edge_cdn_proxy"] >= 75.0
    assert by_id["web_contact_form"] >= 60.0
    assert by_id["scheduling_and_dispatch_embed"] >= 60.0


def test_explicit_transition_table_enforces_rules_and_rejects_undeclared_jumps() -> None:
    ok_tr = evaluate_explicit_transition(
        "uninitialized",
        "crawl_public_footprint",
        readiness_0_100=30.0,
        provided_artifacts=["entity_id", "public_source"],
    )
    assert ok_tr["accepted"] is True
    assert ok_tr["to_stage"] == "footprint_harvested"
    assert len(ok_tr["transition_sha256"]) == 64

    bad_jump = evaluate_explicit_transition(
        "uninitialized",
        "calibrate_analog_brain",
        readiness_0_100=95.0,
        provided_artifacts=["classified_artifacts", "pillar_scores"],
    )
    assert bad_jump["accepted"] is False
    assert bad_jump["rejection_reason"] == "undeclared_transition_pair"
    assert bad_jump["to_stage"] == "uninitialized"

    low_readiness = evaluate_explicit_transition(
        "background_classification_active",
        "calibrate_analog_brain",
        readiness_0_100=55.0,
        provided_artifacts=["classified_artifacts", "pillar_scores"],
    )
    assert low_readiness["accepted"] is False
    assert low_readiness["rejection_reason"] == "readiness_below_transition_floor"


def test_synthesize_public_clone_ranks_low_confidence_gaps_first() -> None:
    receipt = synthesize_public_clone(
        _sample_entity(),
        onboarding_path="crawl_public_footprint",
        execution_topology="hybrid_dual_loop",
    )
    assert receipt["current_stage"] == "interrogatories_dispatched"
    assert receipt["graph_summary"]["node_count"] >= 10
    assert receipt["graph_summary"]["edge_count"] >= 9
    assert len(receipt["explicit_questions"]) == 8
    assert len(receipt["implicit_questions"]) == 8
    # Unobserved financial/ledger stack must rank ahead of already-observed web stack
    top_pillar = receipt["explicit_questions"][0]["pillar_id"]
    assert top_pillar == "financial_and_ledger_stack"
    assert len(receipt["clone_sha256"]) == 64


def test_classify_org_artifact_supports_metadata_stub_and_full_file_with_draft_gradient() -> None:
    stub = classify_org_artifact(
        {
            "artifact_id": "art_01",
            "filename": "2026_quickbooks_ledger_reconciled_final.xlsx",
            "folder_path": "/finance/accounting/2026",
        },
        ingestion_mode="manual_metadata_stub",
    )
    assert stub["metadata_only"] is True
    assert stub["primary_class_id"] == "financial_ledger_artifact"
    assert stub["primary_confidence_0_100"] >= 70.0
    assert stub["canonical_vs_draft_0_100"] >= 75.0

    draft_doc = classify_org_artifact(
        {
            "artifact_id": "art_02",
            "filename": "rate_card_quote_draft_wip_old.md",
            "folder_path": "/scratch/pricing",
            "content_text": "Draft pricing quote estimate WIP notes for service fee review.",
        },
        ingestion_mode="manual_full_upload",
    )
    assert draft_doc["metadata_only"] is False
    assert draft_doc["primary_class_id"] == "pricing_and_quote_artifact"
    assert draft_doc["canonical_vs_draft_0_100"] < stub["canonical_vs_draft_0_100"]


def test_run_clone_refinement_trial_lifts_confidence_to_calibrated_stage() -> None:
    trial = run_clone_refinement_trial(
        _sample_entity(),
        simulated_answers={
            "financial_and_ledger_stack": "QuickBooks Online Plus synced weekly with bank feeds and job costing.",
            "operations_and_dispatch_workflow": "Web form requests route to central dispatch board with crew tickets.",
            "pricing_and_agreement_templates": "Standard 2026 rate card PDF with written change-order sign-off.",
            "supplier_and_asset_network": "Three regional wholesale distributors and scheduled fleet inspections.",
            "team_roles_and_handoff_topology": "Operations lead approves quotes; agents draft follow-ups only.",
        },
        artifacts=[
            {
                "artifact_id": "art_ledger",
                "filename": "2026_quickbooks_profit_loss_final.csv",
                "folder_path": "/accounting",
                "ingestion_mode": "manual_metadata_stub",
            },
            {
                "artifact_id": "art_permit",
                "filename": "pa_municipal_license_certificate_2026_signed.pdf",
                "folder_path": "/compliance",
                "ingestion_mode": "computer_use_sync",
            },
            {
                "artifact_id": "art_dispatch",
                "filename": "crew_dispatch_sop_active_2026.md",
                "folder_path": "/operations",
                "content_text": "Active dispatch schedule checklist and ticket route SOP.",
                "ingestion_mode": "manual_full_upload",
            },
            {
                "artifact_id": "art_pricing",
                "filename": "service_rate_card_pricing_official_2026.pdf",
                "folder_path": "/commercial",
                "ingestion_mode": "manual_metadata_stub",
            },
        ],
    )
    assert trial["after_readiness_0_100"] > trial["before_readiness_0_100"]
    assert trial["after_readiness_0_100"] >= 70.0
    assert trial["final_stage"] == "analog_brain_calibrated"
    assert all(tr["accepted"] for tr in trial["explicit_transitions"])


def test_cli_and_mcp_public_clone_and_artifact_tools(tmp_path: Path) -> None:
    ent_path = tmp_path / "entity.json"
    ent_path.write_text(json.dumps(_sample_entity()), encoding="utf-8")
    out_clone = tmp_path / "clone_out.json"
    rc = cli_main(["synthesize-public-clone", str(ent_path), "--out", str(out_clone)])
    assert rc == 0
    saved = json.loads(out_clone.read_text(encoding="utf-8"))
    assert saved["current_stage"] == "interrogatories_dispatched"

    mcp_resp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 91,
            "method": "tools/call",
            "params": {
                "name": "synthesize_public_clone",
                "arguments": {
                    "entity": _sample_entity(),
                    "onboarding_path": "adopt_existing_clone",
                    "execution_topology": "edge_agent_loop",
                },
            },
        }
    )
    assert mcp_resp is not None
    mcp_payload = json.loads(mcp_resp["result"]["content"][0]["text"])
    assert mcp_payload["onboarding_path"] == "adopt_existing_clone"
    assert mcp_payload["execution_topology"] == "edge_agent_loop"


def test_public_clone_module_passes_all_static_gates() -> None:
    pkg_root = Path(__file__).resolve().parent.parent
    mod_path = pkg_root / "src" / "org_brain_generator" / "public_footprint_clone.py"
    grid_path = pkg_root / "config" / "public_footprint_clone_grid.json"
    assert ZeroHardcodedValuesAstGate().scan_file(mod_path).passed
    assert StdlibOnlyImportGate().scan_paths([mod_path]).passed
    assert DomainAgnosticNamingGate().scan_file(mod_path).passed if hasattr(DomainAgnosticNamingGate(), "scan_file") else DomainAgnosticNamingGate().scan_python_ast(mod_path.read_text(encoding="utf-8"), location=str(mod_path)).passed
    assert DomainAgnosticNamingGate().scan_json_file(grid_path).passed
    assert ZeroEmDashGate().scan_text(mod_path.read_text(encoding="utf-8"), location=str(mod_path)).passed
    assert load_public_clone_grid()["default_usable_confidence_0_100"] == 70.0
