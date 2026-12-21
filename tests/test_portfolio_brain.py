"""Tests for pure-stdlib 384-d hybrid vector DB and typed property graph portfolio Org Brain."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3

import pytest

from org_brain_generator.cli import main as cli_main
from org_brain_generator.grid_runtime import load_grid
from org_brain_generator.mcp_server import handle_mcp_message
from org_brain_generator.portfolio_brain import (
    build_portfolio_org_brain,
    embed_text_vector,
    load_portfolio_brain_grid,
    query_portfolio_org_brain,
    semantic_affinity_0_100,
)


def _sample_portfolio_manifest() -> list[dict[str, object]]:
    return [
        {
            "name": "org-brain-generator",
            "description": "Pure-stdlib multi-tenant Org Brain workspace generator with 0-100 analog epistemic calibration and MCP server.",
            "url": "urn:repo:org-brain-generator",
            "language": "Python",
            "pushed_at": "2026-12-21T00:00:00Z",
            "topics": ["org-brain", "mcp", "analog-epistemic", "sqlite-fts5"],
            "surfaces": ["cli", "mcp_stdio", "mcp_streamable_http", "python_sdk"],
            "files": [
                {"path": "src/org_brain_generator/analog_epistemic.py", "summary": "0-100 analog contention and calibration engine"},
                {"path": "src/org_brain_generator/portfolio_brain.py", "summary": "384-d vector and typed property graph portfolio search"},
            ],
            "use_cases": [
                "Generate tenant-isolated SQLite and edge Org Brain workspaces",
                "Evaluate 0-100 multi-source epistemic contention and readiness",
            ],
        },
        {
            "name": "skill-meta-linter",
            "description": "Pure-stdlib static linter for agent skill packs, SHA-pinned workflows, manifest parity, and token budgets.",
            "url": "urn:repo:skill-meta-linter",
            "language": "Python",
            "pushed_at": "2026-12-19T00:00:00Z",
            "topics": ["org-brain", "mcp", "static-linter", "ci-governance"],
            "surfaces": ["cli", "ci_workflow"],
            "files": [
                {"path": "src/skill_meta_linter/linter.py", "summary": "AST and Markdown skill pack static checks"},
            ],
            "use_cases": [
                "Audit SKILL.md frontmatter, tables, and pinned workflow digests in CI",
            ],
        },
        {
            "name": "mcp-memory-vault-alpha",
            "description": "Local SQLite FTS5 MCP memory server storing agent session context signals and retrieval notes.",
            "url": "urn:repo:mcp-memory-vault-alpha",
            "language": "Python",
            "pushed_at": "2026-12-18T00:00:00Z",
            "topics": ["org-brain", "mcp", "sqlite-fts5", "session-memory"],
            "surfaces": ["cli", "mcp_stdio"],
            "files": [
                {"path": "src/memory_vault/sqlite_store.py", "summary": "SQLite FTS5 session signal persistence"},
                {"path": "src/memory_vault/mcp_handler.py", "summary": "STDIO MCP JSON-RPC memory loop"},
            ],
            "use_cases": [
                "Persist agent session context signals in a local SQLite FTS5 MCP memory vault",
                "Query local session memory notes over STDIO MCP",
            ],
        },
        {
            "name": "mcp-memory-vault-beta",
            "description": "SQLite FTS5 MCP memory server persisting local agent session context signals and retrieval notes.",
            "url": "urn:repo:mcp-memory-vault-beta",
            "language": "Python",
            "pushed_at": "2026-11-15T00:00:00Z",
            "topics": ["org-brain", "mcp", "sqlite-fts5", "session-memory"],
            "surfaces": ["cli", "mcp_stdio"],
            "files": [
                {"path": "src/beta_vault/sqlite_store.py", "summary": "SQLite FTS5 session signal store"},
                {"path": "src/beta_vault/mcp_handler.py", "summary": "STDIO MCP JSON-RPC memory handler"},
            ],
            "use_cases": [
                "Store agent session context signals in a local SQLite FTS5 MCP memory server",
                "Search local session memory notes via STDIO MCP",
            ],
        },
        {
            "name": "canvas2d-physics-sandbox",
            "description": "Zero-dependency deterministic 2D spatial-hash rigid collision simulation loop for HTML5 Canvas.",
            "url": "urn:repo:canvas2d-physics-sandbox",
            "language": "JavaScript",
            "pushed_at": "2026-08-01T00:00:00Z",
            "topics": ["canvas2d", "simulation", "spatial-hash"],
            "surfaces": ["browser_canvas", "esm_module"],
            "files": [
                {"path": "src/spatial_hash.js", "summary": "Deterministic 2D grid broadphase collision solver"},
            ],
            "use_cases": [
                "Run deterministic 60fps 2D particle and rigid-body browser simulations",
            ],
        },
    ]


def test_default_usable_confidence_70_in_grids_and_384d_embedder() -> None:
    p_grid = load_portfolio_brain_grid()
    g_grid = load_grid()
    assert p_grid["schema_id"] == "universal.portfolio_brain_grid.v1"
    assert p_grid["vector"]["dimensions"] == 384
    assert p_grid["epistemic_defaults"]["default_usable_confidence_0_100"] == 70
    assert p_grid["retrieval"]["default_usable_confidence_0_100"] == 70
    assert g_grid.const("epistemic_defaults")["default_usable_confidence_0_100"] == 70
    assert g_grid.resolve_regime("default").param("default_usable_confidence_0_100") == 70

    v_brain = embed_text_vector("SQLite FTS5 hybrid vector and typed property graph Org Brain")
    v_similar = embed_text_vector("Typed property graph and dense vector SQLite Org Brain search")
    v_unrelated = embed_text_vector("2D HTML5 canvas rigid body collision animation loop")
    v_empty = embed_text_vector("")

    assert len(v_brain) == 384
    assert len(v_empty) == 384
    assert all(x == 0.0 for x in v_empty)

    norm = math.sqrt(sum(x * x for x in v_brain))
    assert abs(norm - 1.0) < 1e-4

    self_aff = semantic_affinity_0_100(v_brain, v_brain)
    sim_aff = semantic_affinity_0_100(v_brain, v_similar)
    unrel_aff = semantic_affinity_0_100(v_brain, v_unrelated)

    assert self_aff == 100.0
    assert 0.0 <= unrel_aff < sim_aff < 100.0
    assert semantic_affinity_0_100(v_brain, v_empty) == 0.0


def test_build_and_query_portfolio_org_brain_70_usable_confidence_and_graph_edges(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "portfolio_brain.sqlite"
    records = _sample_portfolio_manifest()

    r1 = build_portfolio_org_brain(records, db_path)
    r2 = build_portfolio_org_brain(records, tmp_path / "portfolio_brain_repeat.sqlite")

    assert "ok" not in r1  # zero binary verdict booleans
    assert r1["schema_id"] == "universal.portfolio_vector_graph_brain_receipt.v1"
    assert r1["vector_dimensions"] == 384
    assert r1["default_usable_confidence_0_100"] == 70.0
    assert r1["repository_count"] == 5
    assert r1["build_sha256"] == r2["build_sha256"]

    assert set(r1["node_counts_by_type"].keys()) == {
        "repository",
        "file_artifact",
        "use_case",
        "domain_cluster",
        "surface_primitive",
    }
    edge_types = set(r1["edge_counts_by_type"].keys())
    assert {
        "contains_file",
        "solves_use_case",
        "has_domain_affinity",
        "composes_with_repo",
        "overlaps_scope_contention",
    }.issubset(edge_types)

    conn = sqlite3.connect(str(db_path))
    try:
        vec_count = conn.execute(
            "SELECT COUNT(*) FROM portfolio_vectors WHERE dimensions = 384"
        ).fetchone()[0]
        assert vec_count == r1["vector_count"]
        fts_count = conn.execute("SELECT COUNT(*) FROM portfolio_fts").fetchone()[0]
        assert fts_count == 5
    finally:
        conn.close()

    # Query 1 with default 70% usable confidence floor: excludes unrelated canvas2d-physics-sandbox
    q_gen = query_portfolio_org_brain(
        db_path,
        "multi-tenant Org Brain workspace generator and 0-100 analog epistemic contention",
        top_k=5,
    )
    assert "ok" not in q_gen  # zero binary verdict booleans
    assert q_gen["default_usable_confidence_0_100"] == 70.0
    assert q_gen["min_confidence_0_100"] == 70.0
    assert q_gen["result_count"] >= 1
    returned_names = {item["repo_name"] for item in q_gen["results"]}
    assert "canvas2d-physics-sandbox" not in returned_names

    top_hit = q_gen["results"][0]
    assert top_hit["repo_name"] == "org-brain-generator"
    assert top_hit["confidence_0_100"] >= 70.0
    assert set(top_hit["analog_confidence_vector"].keys()) == {
        "confidence_0_100",
        "semantic_affinity_0_100",
        "lexical_affinity_0_100",
        "signal_strength_0_100",
        "freshness_0_100",
        "contention_0_100",
    }
    assert all(not isinstance(v, bool) for v in top_hit.values())
    assert top_hit["relevant_files"]
    assert top_hit["use_cases"]
    composing_names = {c["repo_name"] for c in top_hit["composing_repos"]}
    assert "skill-meta-linter" in composing_names
    assert all(0.0 < c["synergy_0_100"] <= 100.0 for c in top_hit["composing_repos"])

    # Lowering min_confidence_0_100 to 0.0 exposes the full continuous 0-100 spectrum
    q_all = query_portfolio_org_brain(
        db_path,
        "multi-tenant Org Brain workspace generator and 0-100 analog epistemic contention",
        top_k=5,
        min_confidence_0_100=0.0,
    )
    assert q_all["min_confidence_0_100"] == 0.0
    assert q_all["result_count"] == 5
    assert q_all["results"][-1]["repo_name"] == "canvas2d-physics-sandbox"
    assert q_all["results"][-1]["confidence_0_100"] < 70.0

    # Query 2: Local SQLite session memory MCP -> surfaces alpha & beta with overlaps_scope_contention edge
    q_mem = query_portfolio_org_brain(
        db_path,
        "persist agent session context signals in local SQLite FTS5 MCP memory vault",
        top_k=5,
    )
    top_two_names = {row["repo_name"] for row in q_mem["results"][:2]}
    assert top_two_names == {"mcp-memory-vault-alpha", "mcp-memory-vault-beta"}
    alpha_hit = next(
        row for row in q_mem["results"] if row["repo_name"] == "mcp-memory-vault-alpha"
    )
    assert alpha_hit["contention_0_100"] >= 58.0
    overlap_peers = {o["repo_name"] for o in alpha_hit["overlapping_repos"]}
    assert "mcp-memory-vault-beta" in overlap_peers

    # Secret firewall fails closed on manifest build and query
    fake_tok = "gh" + "p_" + ("Mn45Op67" * 4)
    with pytest.raises(ValueError, match="SecretFirewallGate"):
        build_portfolio_org_brain(
            [{"name": "bad-repo", "description": f"leaked {fake_tok}"}],
            tmp_path / "blocked.sqlite",
        )
    with pytest.raises(ValueError, match="SecretFirewallGate"):
        query_portfolio_org_brain(db_path, f"find {fake_tok}")


def test_cli_and_mcp_portfolio_brain_roundtrip(tmp_path: Path, capsys) -> None:
    manifest_file = tmp_path / "repos.jsonl"
    manifest_file.write_text(
        "\n".join(json.dumps(item) for item in _sample_portfolio_manifest()) + "\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "cli_portfolio.sqlite"
    build_out = tmp_path / "build_receipt.json"
    query_out = tmp_path / "query_receipt.json"

    rc_build = cli_main(
        [
            "build-portfolio-brain",
            "--manifest",
            str(manifest_file),
            "--db",
            str(db_path),
            "--out",
            str(build_out),
        ]
    )
    assert rc_build == 0
    b_json = json.loads(capsys.readouterr().out)
    assert b_json["default_usable_confidence_0_100"] == 70.0
    assert b_json["repository_count"] == 5
    assert build_out.is_file()

    rc_query = cli_main(
        [
            "query-portfolio-brain",
            "--db",
            str(db_path),
            "--query",
            "2D spatial hash collision simulation canvas",
            "--top-k",
            "2",
            "--out",
            str(query_out),
        ]
    )
    assert rc_query == 0
    q_json = json.loads(capsys.readouterr().out)
    assert q_json["default_usable_confidence_0_100"] == 70.0
    assert q_json["min_confidence_0_100"] == 70.0
    assert q_json["results"][0]["repo_name"] == "canvas2d-physics-sandbox"
    assert q_json["results"][0]["confidence_0_100"] >= 70.0
    assert query_out.is_file()

    # MCP tools/call build_portfolio_org_brain + query_portfolio_org_brain
    mcp_db = tmp_path / "mcp_portfolio.sqlite"
    mcp_build = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 1001,
            "method": "tools/call",
            "params": {
                "name": "build_portfolio_org_brain",
                "arguments": {
                    "db_path": str(mcp_db),
                    "manifest_records": _sample_portfolio_manifest(),
                },
            },
        }
    )
    assert mcp_build is not None
    assert mcp_build["result"]["isError"] is False
    mcp_b_data = json.loads(mcp_build["result"]["content"][0]["text"])
    assert mcp_b_data["repository_count"] == 5
    assert mcp_b_data["default_usable_confidence_0_100"] == 70.0

    mcp_query = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 1002,
            "method": "tools/call",
            "params": {
                "name": "query_portfolio_org_brain",
                "arguments": {
                    "db_path": str(mcp_db),
                    "query_text": "static linter for SKILL.md packs and workflow digests",
                    "top_k": 2,
                },
            },
        }
    )
    assert mcp_query is not None
    assert mcp_query["result"]["isError"] is False
    mcp_q_data = json.loads(mcp_query["result"]["content"][0]["text"])
    assert mcp_q_data["min_confidence_0_100"] == 70.0
    assert mcp_q_data["results"][0]["repo_name"] == "skill-meta-linter"
    assert mcp_q_data["results"][0]["confidence_0_100"] >= 70.0
