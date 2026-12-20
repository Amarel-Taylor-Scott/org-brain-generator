"""Tests for analog 0-100 multi-label tagging, deterministic embeddings, and question routing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from org_brain_generator.analog_epistemic import AnalogConfigError
from org_brain_generator.analog_tagging import (
    batch_tag_and_neighbors,
    build_embedding_slot_plan,
    cosine_similarity_0_100,
    embed_text_deterministic,
    list_question_sets,
    load_embedding_router_grid,
    load_label_taxonomy,
    load_question_sets,
    select_question_sets_for_text,
    tag_and_label_analog,
)
from org_brain_generator.cli import main as cli_main


def test_question_sets_and_taxonomy_counts_and_integrity() -> None:
    meta = list_question_sets()
    assert meta["question_set_count"] == 12
    assert meta["question_count_total"] == 96

    cat = load_question_sets()
    known_qsets = {entry["set_id"] for entry in cat["question_sets"]}
    for entry in cat["question_sets"]:
        qids = {q["question_id"] for q in entry["questions"]}
        assert len(qids) == 8
        for q in entry["questions"]:
            for dep in q["depends_on"]:
                assert dep in qids

    tax = load_label_taxonomy()
    assert len(tax["facets"]) == 5
    assert len(tax["labels"]) == 24
    for lbl in tax["labels"]:
        assert lbl["facet"] in tax["facets"]
        for qsid in lbl["linked_question_set_ids"]:
            assert qsid in known_qsets


def test_deterministic_blake2b_embeddings_separate_related_vs_unrelated() -> None:
    text_a = "Outage incident root cause rollback verification error log alert triage"
    text_b = "Critical outage regression alert triage with rollback verification logs"
    text_c = "Annual supplier contract renewal fee schedule export portability vendor sla"

    va1 = embed_text_deterministic(text_a)
    va2 = embed_text_deterministic(text_a)
    vb = embed_text_deterministic(text_b)
    vc = embed_text_deterministic(text_c)

    assert va1 == va2
    assert len(va1) == int(load_embedding_router_grid()["vector"]["dim"])
    assert cosine_similarity_0_100(va1, va2) == 100.0
    assert cosine_similarity_0_100(va1, vb) > cosine_similarity_0_100(va1, vc)
    assert cosine_similarity_0_100(embed_text_deterministic(""), va1) == 0.0


def test_dual_channel_tagging_exposes_contradictions_and_ambiguity() -> None:
    text = (
        "This draft policy compliance audit mentions restricted tenant vault records "
        "with token and secret credential risks, yet an ad hoc override bypassed review "
        "and remains unverified."
    )
    res = tag_and_label_analog("rec_01", text)
    by_id = {x["label_id"]: x for x in res["top_labels"]}
    assert "governance_control" in by_id
    assert by_id["governance_control"]["contradiction_0_100"] > 0.0
    assert by_id["governance_control"]["tension_index_0_100"] > 0.0
    assert by_id["governance_control"]["origin"] == "inferred"
    assert res["recommended_question_sets"][0]["set_id"] in {
        "qs_policy_compliance",
        "qs_access_governance",
    }

    empty_res = tag_and_label_analog("rec_empty", "")
    assert empty_res["top_labels"] == []
    for facet_data in empty_res["facets"].values():
        assert facet_data["needs_disambiguation"] is True
        assert facet_data["ambiguity_gap_0_100"] is None


def test_question_set_routing_matches_business_situations() -> None:
    r_inc = select_question_sets_for_text(
        "Production outage anomaly with rollback plan and root cause timeline error triage",
        top_k=3,
    )
    assert r_inc["recommended_question_sets"][0]["set_id"] == "qs_incident_root_cause"

    r_grant = select_question_sets_for_text(
        "Non-dilutive grant funding eligibility deadline budget allocation and expected value ROI",
        top_k=3,
    )
    assert r_grant["recommended_question_sets"][0]["set_id"] == "qs_capital_grant_review"

    r_ven = select_question_sets_for_text(
        "Supplier procurement contract SLA renewal lock-in and data export portability check",
        top_k=3,
    )
    assert r_ven["recommended_question_sets"][0]["set_id"] == "qs_vendor_procurement"


def test_batch_neighbors_and_embedding_slot_metadata() -> None:
    slot = build_embedding_slot_plan("edge_managed_embed")
    assert slot["requires_network"] is True
    assert slot["requires_api_key"] is True
    assert "EDGE_API_TOKEN" in slot["env_slots"]
    with pytest.raises(AnalogConfigError):
        build_embedding_slot_plan("missing_backend")

    batch = batch_tag_and_neighbors(
        [
            {"record_id": "d1", "text": "incident outage rollback alert failure root cause"},
            {"record_id": "d2", "text": "incident outage error triage rollback log"},
            {"record_id": "d3", "text": "vendor supplier contract sla renewal pricing fee"},
        ],
        neighbor_top_k=2,
    )
    assert batch["record_count"] == 3
    assert batch["graded_neighbors"]["d1"][0]["neighbor_id"] == "d2"
    assert (
        batch["graded_neighbors"]["d1"][0]["similarity_0_100"]
        > batch["graded_neighbors"]["d1"][1]["similarity_0_100"]
    )


def test_cli_tagging_embedding_and_routing_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli_main(["analog-question-sets"]) == 0
    qs_out = json.loads(capsys.readouterr().out)
    assert qs_out["question_set_count"] == 12

    assert cli_main(["analog-question-sets", "--set-id", "qs_multi_agent_ops"]) == 0
    one_out = json.loads(capsys.readouterr().out)
    assert len(one_out["question_set"]["questions"]) == 8

    tag_in = tmp_path / "rec.json"
    tag_in.write_text(
        json.dumps(
            {
                "record_id": "cli_r1",
                "text": "Multi-agent queue retry rate limit circuit breaker CRDT supervisor daemon",
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["analog-tag", str(tag_in)]) == 0
    tag_out = json.loads(capsys.readouterr().out)
    assert tag_out["recommended_question_sets"][0]["set_id"] == "qs_multi_agent_ops"

    emb_in = tmp_path / "emb.json"
    emb_in.write_text(json.dumps({"text": "tenant isolated evidence citation proof"}), encoding="utf-8")
    assert cli_main(["analog-embed", str(emb_in)]) == 0
    emb_out = json.loads(capsys.readouterr().out)
    assert emb_out["vector_dim"] == 256
    assert emb_out["backend"]["requires_network"] is False
