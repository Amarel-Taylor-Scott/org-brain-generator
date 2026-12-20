"""End-to-end generation and 6-case adversarial smoke tests for all 7 presets."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from org_brain_generator.blueprint import list_presets, load_preset
from org_brain_generator.generator import generate_workspace
from org_brain_generator.smoke_tester import run_smoke_test


@pytest.mark.parametrize(
    "preset_name",
    [
        "solo_local_sqlite",
        "edge_serverless_stack",
        "self_hosted_sovereign",
        "multi_tenant_agency_fleet",
        "research_verification_brain",
        "hybrid_local_plus_edge_sync",
        "zero_llm_airgapped_catalog",
    ],
)
def test_generate_and_smoke_test_every_preset(tmp_path: Path, preset_name: str) -> None:
    bp = load_preset(preset_name)
    out_dir = tmp_path / preset_name
    ws = generate_workspace(bp, out_dir)
    assert ws.brain_id == bp.brain_id
    assert ws.composable_axes == bp.composable_axes()

    for required in (
        "blueprint.json",
        "runtime_config.json",
        "plugin_manifest.json",
        "handshake_contract.json",
        "PROVIDER_ADAPTERS.md",
        "mcp_tools.json",
        "schema.sql",
        "queries.sql",
        "brain_runtime.py",
        "SKILL.md",
        "AGENTS.md",
        "README.md",
    ):
        assert (out_dir / required).is_file(), f"Missing {required} for {preset_name}"

    contract = json.loads((out_dir / "handshake_contract.json").read_text(encoding="utf-8"))
    assert contract["security_invariants"]["local_inference_fallback"] is False
    assert contract["security_invariants"]["fallback_on_missing_token"] == "deterministic_zero_llm"
    assert all("=" not in s and ":" not in s for s in contract["required_env_slots_names_only"])

    if preset_name in {"edge_serverless_stack", "hybrid_local_plus_edge_sync"}:
        for extra in (
            "local_smoke.sql",
            "wrangler_template.jsonc",
            "worker.ts",
            "vector_index_spec.json",
            "object_landing_layout.json",
            "kv_flag_map.json",
            "ingest_queue_config.json",
            "embedding_slot_config.json",
        ):
            assert (out_dir / extra).is_file()
        embed_cfg = json.loads((out_dir / "embedding_slot_config.json").read_text(encoding="utf-8"))
        assert embed_cfg["local_inference_fallback"] is False

    if preset_name == "hybrid_local_plus_edge_sync":
        assert (out_dir / "hybrid_sync_manifest.json").is_file()

    if preset_name == "zero_llm_airgapped_catalog":
        policy = json.loads((out_dir / "airgap_policy.json").read_text(encoding="utf-8"))
        assert policy["outbound_network_allowed"] is False
        assert policy["api_key_slots_required"] is False

    if preset_name == "self_hosted_sovereign":
        for extra in ("local_smoke.sql", "docker-compose.yml", "recursive_graph.sql", "backup.sh"):
            assert (out_dir / extra).is_file()
        compose = (out_dir / "docker-compose.yml").read_text(encoding="utf-8")
        assert "${POSTGRES_PASSWORD}" in compose

    if preset_name == "multi_tenant_agency_fleet":
        for extra in (
            "local_smoke.sql",
            "replica_sync_config.json",
            "crdt_event_log_spec.json",
            "api_key_slot_manifest.json",
            "tenant_isolation_policy.json",
        ):
            assert (out_dir / extra).is_file()
        slots = json.loads((out_dir / "api_key_slot_manifest.json").read_text(encoding="utf-8"))
        assert slots["names_only"] is True
        assert all("=" not in slot and ":" not in slot for slot in slots["slots"])

    if preset_name == "research_verification_brain":
        assert (out_dir / "local_smoke.sql").is_file()
        assert (out_dir / "vector_store_config.json").is_file()
        assert (out_dir / "discrepancy_query.sql").is_file()
        assert (out_dir / "bitemporal_contract.json").is_file()

    report = run_smoke_test(out_dir)
    assert report.passed is True, json.dumps(report.to_dict(), indent=2)
    assert report.cases_passed == 6
    assert report.cases_total == 6


def test_verification_brain_discrepancy_helpers(tmp_path: Path) -> None:
    bp = load_preset("research_verification_brain")
    out_dir = tmp_path / "verify_helpers"
    generate_workspace(bp, out_dir)

    spec = importlib.util.spec_from_file_location("verify_rt", out_dir / "brain_runtime.py")
    assert spec is not None and spec.loader is not None
    rt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rt)

    cfg = rt.load_runtime_config(out_dir / "runtime_config.json")
    db = tmp_path / "verify.sqlite"
    rt.init_db(db, config=cfg)
    rt.add_source_lineage(
        db, "tenant_alpha", "src_1", "root_1", "primary_filing", "doc_a", "2026-12-01", "2026-12-02", config=cfg
    )
    rt.add_source_lineage(
        db, "tenant_alpha", "src_2", "root_2", "official_registry", "doc_b", "2026-12-03", "2026-12-04", config=cfg
    )
    rt.add_claim(
        db, "tenant_alpha", "clm_1", "ent_x", "status", "active", "2026-12-05", "2026-12-01", "2026-12-02", "2026-12-01", "src_1", config=cfg
    )
    rt.add_claim(
        db, "tenant_alpha", "clm_2", "ent_x", "status", "inactive", "2026-12-05", "2026-12-03", "2026-12-04", "2026-12-03", "src_2", config=cfg
    )
    rt.add_cannot_link(db, "tenant_alpha", "cl_1", "ent_x", "ent_y", "distinct registry identifiers", config=cfg)
    discrepancies = rt.find_discrepancies(db, "tenant_alpha", config=cfg)
    assert len(discrepancies) == 1
    assert discrepancies[0]["value_a"] == "active"
    assert discrepancies[0]["value_b"] == "inactive"


def test_plugin_manifest_compatible_with_skill_framework_compiler(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    sibling_src = repo_root.parent / "skill-framework-compiler" / "src"
    if not sibling_src.is_dir():
        pytest.skip("Sibling skill-framework-compiler not present")
    sys.path.insert(0, str(sibling_src))
    try:
        from skill_framework_compiler.schema import load_plugin_manifest
    finally:
        sys.path.pop(0)

    for entry in list_presets():
        bp = load_preset(entry["preset"])
        out_dir = tmp_path / f"manifest_{entry['preset']}"
        generate_workspace(bp, out_dir)
        manifest = load_plugin_manifest(out_dir / "plugin_manifest.json")
        assert manifest.schema_id == "universal.plugin_manifest.v1"
        assert manifest.plugin_id == bp.brain_id
