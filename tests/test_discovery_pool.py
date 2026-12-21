"""Tests for non-linear discovery pool, 6-axis analog assertions, competing preservation, and calibration."""

from __future__ import annotations

import json
from pathlib import Path

from org_brain_generator.discovery_pool import (
    build_multidim_assertion,
    compute_brier_and_ece,
    load_discovery_pool_grid,
    plan_non_linear_discovery_pool,
    reconcile_competing_assertions,
    score_discovery_priority,
)
from org_brain_generator.gates import (
    DomainAgnosticNamingGate,
    StdlibOnlyImportGate,
    ZeroEmDashGate,
    ZeroHardcodedValuesAstGate,
)
from org_brain_generator.mcp_server import handle_mcp_message


def test_six_axis_assertion_separates_unknown_from_zero_and_detects_staleness() -> None:
    unk = build_multidim_assertion(
        assertion_id="as_unk",
        subject_id="org_01",
        predicate="ledger_system",
        value=None,
        observed=False,
    )
    assert unk["epistemic_state"] == "unknown_unobserved"
    assert unk["composite_score_0_100"] is None
    assert unk["uncertainty_interval_0_100"] == [0.0, 100.0]

    stale = build_multidim_assertion(
        assertion_id="as_old",
        subject_id="org_01",
        predicate="signed_agreement",
        value="contract_2021",
        confidence_0_100=94.0,
        source_authority_0_100=96.0,
        freshness_0_100=22.0,
        independent_corroboration_0_100=85.0,
        entity_resolution_0_100=95.0,
        operational_relevance_0_100=30.0,
        relationship_strength_0_100=80.0,
        completeness_0_100=75.0,
        evidence_refs=["urn:doc:contract_2021"],
    )
    assert stale["epistemic_state"] == "stale_needs_refresh"
    assert stale["axes"]["source_authority_0_100"] == 96.0
    assert stale["axes"]["freshness_0_100"] == 22.0


def test_reconcile_competing_assertions_preserves_all_three_addresses_without_overwrite() -> None:
    a1 = build_multidim_assertion(
        assertion_id="addr_web",
        subject_id="org_01",
        predicate="entity_address",
        value="100 Main St",
        confidence_0_100=80.0,
        source_authority_0_100=65.0,
        freshness_0_100=90.0,
        independent_corroboration_0_100=55.0,
        entity_resolution_0_100=92.0,
        operational_relevance_0_100=88.0,
    )
    a2 = build_multidim_assertion(
        assertion_id="addr_reg",
        subject_id="org_01",
        predicate="entity_address",
        value="250 State Ave",
        confidence_0_100=92.0,
        source_authority_0_100=96.0,
        freshness_0_100=78.0,
        independent_corroboration_0_100=80.0,
        entity_resolution_0_100=95.0,
        operational_relevance_0_100=70.0,
    )
    a3 = build_multidim_assertion(
        assertion_id="addr_inv",
        subject_id="org_01",
        predicate="entity_address",
        value="PO Box 412",
        confidence_0_100=88.0,
        source_authority_0_100=84.0,
        freshness_0_100=95.0,
        independent_corroboration_0_100=75.0,
        entity_resolution_0_100=90.0,
        operational_relevance_0_100=85.0,
    )
    rec = reconcile_competing_assertions([a1, a2, a3])
    assert rec["total_assertions_preserved"] == 3
    assert rec["contested_group_count"] == 1
    assert len(rec["disambiguation_triggers"]) == 1
    grp = rec["groups"][0]
    assert grp["competing_preserved"] is True
    assert all(row["epistemic_state"] == "contested_competing" for row in grp["assertions"])


def test_non_linear_pool_spawns_recursive_tasks_and_enforces_deterministic_security() -> None:
    high = score_discovery_priority(
        business_value_0_100=95.0,
        info_gain_0_100=90.0,
        resolution_prob_0_100=85.0,
        urgency_0_100=95.0,
        execution_cost=1.1,
    )
    low = score_discovery_priority(
        business_value_0_100=40.0,
        info_gain_0_100=30.0,
        resolution_prob_0_100=50.0,
        urgency_0_100=40.0,
        execution_cost=3.0,
    )
    assert high > low

    pool = plan_non_linear_discovery_pool(
        entity_id="org_demo_01",
        representation_tier="public_data_twin",
        observed_signals=[
            {"signal_tag": "third_party_financing", "confidence_0_100": 88.0},
            {"signal_tag": "flat_rate_pricing", "confidence_0_100": 92.0},
            {"signal_tag": "competing_location_records", "confidence_0_100": 85.0},
            {"signal_tag": "expiring_license_or_coverage", "confidence_0_100": 90.0},
        ],
        authorized_scopes=["public_read_only", "metadata_index_read"],
        retention_mode="metadata_only",
    )
    assert pool["question_families_count"] == 12
    assert pool["total_pool_tasks"] == 4
    # Public/metadata tasks are executable; internal_document_read tasks MUST be deterministically blocked!
    assert pool["executable_count"] == 2
    assert pool["blocked_authorization_count"] == 2
    assert all(t["authorization_allowed"] for t in pool["next_concurrent_batch"])
    assert all(t["ledger_status"] == "blocked_requires_authorization" for t in pool["blocked_tasks"])


def test_brier_ece_mcp_and_static_gates() -> None:
    cal = compute_brier_and_ece(
        [
            {"confidence_0_100": 90.0, "correct": True},
            {"confidence_0_100": 90.0, "correct": True},
            {"confidence_0_100": 10.0, "correct": False},
            {"confidence_0_100": 80.0, "correct": True},
        ]
    )
    assert cal["count"] == 4
    assert cal["brier_score"] < 0.05
    assert cal["ece"] < 0.15

    resp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "plan_non_linear_discovery_pool",
                "arguments": {
                    "entity_id": "org_mcp_01",
                    "observed_signals": [{"signal_tag": "competing_location_records", "confidence_0_100": 82.0}],
                    "authorized_scopes": ["public_read_only"],
                },
            },
        }
    )
    assert resp is not None
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload["executable_count"] == 1

    pkg_root = Path(__file__).resolve().parent.parent
    mod_path = pkg_root / "src" / "org_brain_generator" / "discovery_pool.py"
    grid_path = pkg_root / "config" / "non_linear_discovery_pool_grid.json"
    assert ZeroHardcodedValuesAstGate().scan_file(mod_path).passed
    assert StdlibOnlyImportGate().scan_paths([mod_path]).passed
    assert DomainAgnosticNamingGate().scan_json_file(grid_path).passed
    assert ZeroEmDashGate().scan_text(mod_path.read_text(encoding="utf-8"), location=str(mod_path)).passed
    assert len(load_discovery_pool_grid()["retention_modes"]) == 5
