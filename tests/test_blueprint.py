"""Tests for OrgBrainBlueprint validation, composable axes, and 7 built-in presets."""

from __future__ import annotations

import copy

import pytest

from org_brain_generator.blueprint import (
    BlueprintValidationError,
    apply_blueprint_overrides,
    list_matrix_combos,
    list_presets,
    load_preset,
    load_preset_raw,
    validate_blueprint,
)
from org_brain_generator.grid_runtime import load_config


def test_all_seven_presets_validate_and_cover_axes() -> None:
    presets = list_presets()
    names = [item["preset"] for item in presets]
    assert names == [
        "solo_local_sqlite",
        "edge_serverless_stack",
        "self_hosted_sovereign",
        "multi_tenant_agency_fleet",
        "research_verification_brain",
        "hybrid_local_plus_edge_sync",
        "zero_llm_airgapped_catalog",
    ]
    seen_storages = set()
    seen_inferences = set()
    seen_embeddings = set()
    seen_queues = set()
    seen_auths = set()
    for name in names:
        bp = load_preset(name)
        assert bp.embedding_slot.local_inference_fallback is False
        assert bp.inference.local_inference_fallback is False
        assert bp.inference.fallback_on_missing_token == "deterministic_zero_llm"
        assert bp.security.secret_firewall is True
        assert len(bp.tenant_namespaces()) >= 2
        assert len(bp.commons_namespaces()) >= 1
        seen_storages.add(bp.storage_backend)
        seen_inferences.add(bp.inference_provider)
        seen_embeddings.add(bp.embedding_backend)
        seen_queues.add(bp.queue_backend)
        seen_auths.add(bp.handshake_and_auth)

    assert len(seen_storages) == 5
    assert len(seen_inferences) == 5
    assert len(seen_embeddings) == 5
    assert len(seen_queues) == 4
    assert len(seen_auths) == 3


def test_strict_enterprise_regime_enforces_hops_and_auth() -> None:
    strict_cfg = load_config(regime="strict_enterprise")
    bp_verify = load_preset("research_verification_brain", cfg=strict_cfg)
    assert bp_verify.graph.max_hops <= strict_cfg.param("max_query_hops")
    bp_hybrid = load_preset("hybrid_local_plus_edge_sync", cfg=strict_cfg)
    assert bp_hybrid.handshake_and_auth == "tenant_handshake_v1"
    with pytest.raises(BlueprintValidationError, match="exceeds regime limit"):
        load_preset("solo_local_sqlite", cfg=strict_cfg)

    listed = list_presets(cfg=strict_cfg)
    compat_map = {item["preset"]: item["compatible_with_regime"] for item in listed}
    assert compat_map["research_verification_brain"] is True
    assert compat_map["hybrid_local_plus_edge_sync"] is True
    assert compat_map["solo_local_sqlite"] is False


def test_composable_matrix_and_invalid_combo_rejection() -> None:
    matrix = list_matrix_combos()
    assert matrix["total_cartesian_space"] > 100
    assert matrix["valid_samples"]
    assert matrix["rejected_samples"]

    # Reject loopback auth on external deployment.
    bad_loopback = apply_blueprint_overrides(
        load_preset_raw("edge_serverless_stack"),
        handshake_and_auth="none_loopback",
    )
    with pytest.raises(BlueprintValidationError, match="none_loopback"):
        validate_blueprint(bad_loopback)

    # Reject incompatible graph/storage pairing.
    bad_graph = apply_blueprint_overrides(
        load_preset_raw("solo_local_sqlite"),
        graph_backend="postgres_recursive_cte",
    )
    with pytest.raises(BlueprintValidationError, match="Incompatible graph_backend"):
        validate_blueprint(bad_graph)

    # Accept valid custom mix-and-match override.
    good_mix = apply_blueprint_overrides(
        load_preset_raw("solo_local_sqlite"),
        storage_backend="libsql_turso",
        graph_backend="sqlite_recursive_cte",
        embedding_backend="managed_cloud_bedrock_slot",
        inference_provider="cloud_managed_bedrock_slot",
        queue_backend="sqlite_poll_queue",
        handshake_and_auth="tenant_handshake_v1",
    )
    bp = validate_blueprint(good_mix)
    assert bp.storage_backend == "libsql_turso"
    assert bp.inference_provider == "cloud_managed_bedrock_slot"


def test_fail_closed_validation_errors() -> None:
    base = load_preset("solo_local_sqlite").to_dict()

    wrong_schema = copy.deepcopy(base)
    wrong_schema["schema_id"] = "wrong.schema.v0"
    with pytest.raises(BlueprintValidationError, match="Expected schema_id"):
        validate_blueprint(wrong_schema)

    local_fallback = copy.deepcopy(base)
    local_fallback["embedding_slot"]["local_inference_fallback"] = True
    with pytest.raises(BlueprintValidationError, match="local_inference_fallback"):
        validate_blueprint(local_fallback)

    inf_fallback = copy.deepcopy(base)
    inf_fallback["inference"]["local_inference_fallback"] = True
    with pytest.raises(BlueprintValidationError, match="local_inference_fallback"):
        validate_blueprint(inf_fallback)

    bad_missing_token_fb = copy.deepcopy(base)
    bad_missing_token_fb["inference"]["fallback_on_missing_token"] = "local_daemon"
    with pytest.raises(BlueprintValidationError, match="fallback_on_missing_token"):
        validate_blueprint(bad_missing_token_fb)

    bad_loopback_ep = copy.deepcopy(base)
    ep = "http://" + "127.0.0.1" + ":" + "11434"
    bad_loopback_ep["description"] = f"Disallowed endpoint {ep}"
    with pytest.raises(BlueprintValidationError, match="disallowed local inference endpoint"):
        validate_blueprint(bad_loopback_ep)

    bad_secret = copy.deepcopy(base)
    synthetic_token = "gh" + "p_" + ("Ab12Cd34" * 4)
    bad_secret["description"] = f"Accidentally embedded {synthetic_token}"
    with pytest.raises(BlueprintValidationError, match="secret firewall"):
        validate_blueprint(bad_secret)

    bad_vertical = copy.deepcopy(base)
    vertical_word = bytes.fromhex("6d6f727467616765").decode("ascii")
    bad_vertical["description"] = f"Narrow {vertical_word} brain"
    with pytest.raises(BlueprintValidationError, match="domain-agnostic naming gate"):
        validate_blueprint(bad_vertical)

    writable_commons = copy.deepcopy(base)
    for ns in writable_commons["namespaces"]:
        if ns["role"] == "commons":
            ns["read_only"] = False
    with pytest.raises(BlueprintValidationError, match="read_only=true"):
        validate_blueprint(writable_commons)

    bad_slot = copy.deepcopy(base)
    bad_slot["security"]["api_key_slots"] = ["API_KEY=not_allowed"]
    with pytest.raises(BlueprintValidationError, match="env variable names only"):
        validate_blueprint(bad_slot)

    dup_ns = copy.deepcopy(base)
    dup_ns["namespaces"].append(copy.deepcopy(dup_ns["namespaces"][0]))
    with pytest.raises(BlueprintValidationError, match="Duplicate namespace"):
        validate_blueprint(dup_ns)
