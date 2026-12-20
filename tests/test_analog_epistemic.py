"""Unit and adversarial tests for the analog epistemic 0-100 scoring engine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from org_brain_generator.analog_epistemic import (
    AnalogConfigError,
    aggregate_comments,
    collapse_echo_mentions,
    evaluate_calibration,
    evaluate_contention,
    list_dimension_sets,
    load_analog_grid,
    rank_candidates,
    resolve_analog_regime,
    score_profile,
    score_question,
)
from org_brain_generator.cli import main as cli_main


def test_dimension_sets_cover_twenty_groups_and_one_forty_axes() -> None:
    meta = list_dimension_sets()
    assert meta["dimension_set_count"] == 20
    assert meta["axis_count_total"] == 140
    assert set(meta["regimes"]) == {"default", "strict_audit", "fast_triage", "exploratory"}


def test_ignorance_zero_zero_differs_from_active_conflict_ninety_ninety() -> None:
    sparse = evaluate_contention("c_sparse", support_0_100=0.0, refutation_0_100=0.0)
    conflict = evaluate_contention("c_conflict", support_0_100=90.0, refutation_0_100=90.0)
    supported = evaluate_contention("c_sup", support_0_100=88.0, refutation_0_100=6.0)
    refuted = evaluate_contention("c_ref", support_0_100=8.0, refutation_0_100=85.0)

    assert sparse["signed_balance"] == 0.0
    assert conflict["signed_balance"] == 0.0
    assert sparse["tension_index_0_100"] == 0.0
    assert conflict["tension_index_0_100"] == 90.0
    assert sparse["state_band"] == "unobserved_sparse"
    assert conflict["state_band"] == "actively_contested"
    assert supported["state_band"] == "strongly_supported"
    assert refuted["state_band"] == "strongly_refuted"


def test_echo_collapse_blocks_syndication_inflation() -> None:
    echoes = [
        {"source_id": f"reprint_{i}", "root_source_id": "wire_root_a", "strength": 95.0}
        for i in range(25)
    ]
    independent = [
        {"source_id": f"primary_{i}", "root_source_id": f"root_{i}", "strength": 95.0}
        for i in range(4)
    ]
    echo_res = collapse_echo_mentions(echoes)
    ind_res = collapse_echo_mentions(independent)

    assert echo_res["unique_roots"] == 1
    assert echo_res["echo_duplication_ratio_0_100"] > 80.0
    assert echo_res["independence_0_100"] < 20.0
    assert ind_res["unique_roots"] == 4
    assert ind_res["echo_duplication_ratio_0_100"] == 0.0
    assert ind_res["independence_0_100"] == 100.0
    assert ind_res["strength_0_100"] > echo_res["strength_0_100"]


def test_comment_aggregation_decays_repeat_author_and_keeps_dual_mass() -> None:
    comments = [
        {"author_id": "a1", "stance_signed": 80.0, "salience": 90.0, "author_authority": 85.0, "specificity": 90.0, "freshness": 95.0, "constructiveness": 80.0},
        {"author_id": "a1", "stance_signed": 80.0, "salience": 90.0, "author_authority": 85.0, "specificity": 90.0, "freshness": 95.0, "constructiveness": 80.0},
        {"author_id": "a1", "stance_signed": 80.0, "salience": 90.0, "author_authority": 85.0, "specificity": 90.0, "freshness": 95.0, "constructiveness": 80.0},
        {"author_id": "a2", "stance_signed": -85.0, "salience": 88.0, "author_authority": 90.0, "specificity": 92.0, "freshness": 90.0, "constructiveness": 85.0},
    ]
    res = aggregate_comments(comments)
    assert res["comment_count_raw"] == 4
    assert res["author_count_unique"] == 2
    assert res["support_mass_0_100"] > 0.0
    assert res["refutation_mass_0_100"] > 0.0
    assert res["consensus_convergence_0_100"] < 50.0


def test_unknown_dimensions_stay_null_and_widen_interval_not_zero() -> None:
    sparse = score_profile(
        "ent_sparse",
        {"confidence": {"value": 85.0, "origin": "measured"}},
    )
    assert sparse["raw_composite_0_100"] == 85.0
    assert sparse["coverage_0_100"] < 20.0
    assert len(sparse["missing_axes"]) > 5
    assert sparse["contributions"]["strength"]["raw_value"] is None
    assert (sparse["interval_high"] - sparse["interval_low"]) > 25.0

    totally_unknown = score_profile("ent_none", {})
    assert totally_unknown["analog_score_0_100"] is None
    assert totally_unknown["score_band"] == "sparse_insufficient_signal"


def test_anti_gaming_caps_and_hard_invariant_fence() -> None:
    unverified_high = score_profile(
        "ent_unverified",
        {
            "confidence": 96.0,
            "strength": 95.0,
            "evidence_coverage": 0.0,
            "source_independence": 15.0,
            "unresolved_objections": 80.0,
        },
        regime="strict_audit",
    )
    caps = {c["cap"] for c in unverified_high["applied_caps"]}
    assert "unverified_ceiling" in caps
    assert unverified_high["analog_score_0_100"] <= 35.0

    blocked = score_profile(
        "ent_blocked",
        {"confidence": 99.0, "strength": 99.0, "evidence_coverage": 99.0, "source_independence": 99.0},
        hard_invariants={"cannot_link_violation": True},
    )
    assert blocked["invariant_blocked"] is True
    assert blocked["block_reasons"] == ["cannot_link_violation"]
    assert blocked["score_band"] == "invariant_blocked"


def test_question_scoring_is_analog_and_rewards_honest_abstention() -> None:
    partial_q = score_question(
        "q_partial",
        {
            "question_clarity": {"value": 90.0, "origin": "measured"},
            "answer_completeness": None,
            "evidence_sufficiency": None,
            "dependency_satisfaction": 20.0,
        },
        abstained_with_reason=True,
        has_missing_ref=True,
    )
    assert partial_q["readiness_band"] == "blocked_on_dependencies"
    assert partial_q["per_axis"]["abstention_honesty"]["value"] == 90.0
    assert partial_q["per_axis"]["answer_completeness"]["value"] is None
    assert partial_q["readiness_score_0_100"] is not None

    ready_q = score_question(
        "q_ready",
        {
            "question_clarity": 92.0,
            "answer_completeness": 90.0,
            "evidence_sufficiency": 88.0,
            "premise_validity": 85.0,
            "dependency_satisfaction": 95.0,
            "scope_boundedness": 84.0,
            "freshness": 90.0,
            "falsifiability": 82.0,
            "abstention_honesty": 85.0,
            "decision_leverage": 80.0,
        },
    )
    assert ready_q["readiness_band"] == "action_ready"
    assert ready_q["coverage_0_100"] == 100.0


def test_rank_candidates_bands_overlaps_pareto_and_regime_sensitivity() -> None:
    cands = [
        {
            "entity_id": "opt_audit_strong",
            "dimensions": {
                "confidence": 88.0,
                "strength": 86.0,
                "evidence_coverage": 95.0,
                "source_independence": 92.0,
                "quote_span_alignment": 94.0,
                "falsifiability": 88.0,
                "freshness": 85.0,
                "expected_value": 52.0,
                "blast_radius": 18.0,
                "tension_index": 8.0,
            },
        },
        {
            "entity_id": "opt_upside_early",
            "dimensions": {
                "confidence": 55.0,
                "strength": 58.0,
                "evidence_coverage": 25.0,
                "source_independence": 60.0,
                "freshness": 92.0,
                "expected_value": 94.0,
                "hypothesis_diversity": 90.0,
                "optionality": 92.0,
                "compounding_leverage": 88.0,
                "blast_radius": 25.0,
                "tension_index": 22.0,
            },
        },
        {
            "entity_id": "opt_dominated",
            "dimensions": {
                "confidence": 40.0,
                "strength": 42.0,
                "evidence_coverage": 30.0,
                "source_independence": 45.0,
                "freshness": 40.0,
                "expected_value": 30.0,
                "blast_radius": 70.0,
                "tension_index": 60.0,
            },
        },
    ]

    strict = rank_candidates(cands, regime="strict_audit")
    exploratory = rank_candidates(cands, regime="exploratory")
    assert strict["ranked"][0]["entity_id"] == "opt_audit_strong"
    assert exploratory["ranked"][0]["entity_id"] == "opt_upside_early"
    assert "opt_audit_strong" in strict["pareto_frontier_ids"]
    assert "opt_upside_early" in strict["pareto_frontier_ids"]
    assert "opt_dominated" not in strict["pareto_frontier_ids"]

    # Two close sparse candidates should sit in an overlapping dominance band.
    close = rank_candidates(
        [
            {"entity_id": "c_a", "dimensions": {"confidence": 70.0, "strength": 68.0}},
            {"entity_id": "c_b", "dimensions": {"confidence": 69.0, "strength": 67.0}},
        ]
    )
    assert close["ranked"][1]["overlaps_previous"] is True
    assert close["ranked"][1]["dominance_band_group"] == close["ranked"][0]["dominance_band_group"]


def test_calibration_metrics_distinguish_sharp_accurate_vs_poor() -> None:
    good = evaluate_calibration(
        [
            {"predicted_0_100": 95, "outcome": 1},
            {"predicted_0_100": 90, "outcome": 1},
            {"predicted_0_100": 5, "outcome": 0},
            {"predicted_0_100": 10, "outcome": 0},
        ]
    )
    poor = evaluate_calibration(
        [
            {"predicted_0_100": 95, "outcome": 0},
            {"predicted_0_100": 5, "outcome": 1},
        ]
    )
    assert good["brier_skill_0_100"] > 90.0
    assert good["sharpness_0_100"] > 60.0
    assert poor["brier_skill_0_100"] == 0.0


def test_invalid_origin_and_unknown_regime_fail_closed() -> None:
    with pytest.raises(AnalogConfigError):
        resolve_analog_regime(regime="nonexistent_regime")
    with pytest.raises(AnalogConfigError):
        score_profile("x", {"confidence": {"value": 80, "origin": "guesswork"}})


def test_cli_analog_subcommands_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    payload = {
        "contention_id": "cli_c1",
        "support_mentions": [{"source_id": "s1", "root_source_id": "r1", "strength": 80}],
        "refutation_mentions": [{"source_id": "s2", "root_source_id": "r2", "strength": 78}],
    }
    in_path = tmp_path / "cont.json"
    in_path.write_text(json.dumps(payload), encoding="utf-8")
    assert cli_main(["analog-dimensions"]) == 0
    dim_out = json.loads(capsys.readouterr().out)
    assert dim_out["dimension_set_count"] == 20

    assert cli_main(["analog-contention", str(in_path), "--regime", "strict_audit"]) == 0
    cont_out = json.loads(capsys.readouterr().out)
    assert cont_out["contention_id"] == "cli_c1"
    assert cont_out["regime"] == "strict_audit"
    assert cont_out["tension_index_0_100"] > 0.0
    assert load_analog_grid()["schema_id"] == "universal.analog_epistemic_grid.v1"
