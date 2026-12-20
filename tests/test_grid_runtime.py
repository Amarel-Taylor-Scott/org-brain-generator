"""Tests for NodeGrid, ParameterBounds, boundary expansion, and GridLedger."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from org_brain_generator.grid_runtime import (
    GridValidationError,
    ParameterBounds,
    load_config,
    load_grid,
)


def test_regimes_load_and_validate() -> None:
    grid = load_grid()
    assert grid.available_regimes() == ["default", "minimal_local", "strict_enterprise"]
    default_cfg = grid.resolve_regime("default")
    strict_cfg = grid.resolve_regime("strict_enterprise")
    minimal_cfg = grid.resolve_regime("minimal_local")
    assert strict_cfg.param("max_query_hops") < default_cfg.param("max_query_hops")
    assert minimal_cfg.param("max_query_hops") > default_cfg.param("max_query_hops")
    assert default_cfg.param("forbid_local_inference") is True
    assert strict_cfg.param("require_secret_firewall") is True


def test_bounds_clamp_and_expand() -> None:
    bounds = ParameterBounds(axis_id="hops", kind="integer_range", low=1, high=8, step=1)
    assert bounds.clamp(0) == 1
    assert bounds.clamp(5) == 5
    assert bounds.clamp(99) == 8
    expanded = bounds.expand_for_value(12, margin_steps=2)
    assert expanded.high == 14
    assert expanded.low == 1

    grid = load_grid()
    gen2 = grid.expand_axis("max_query_hops", 32, margin_steps=4)
    assert gen2.generation == grid.generation + 1
    assert gen2.axes["max_query_hops"].bounds.high == 36
    gen2_choice = grid.expand_axis("vector_dimensions", 2048)
    assert gen2_choice.axes["vector_dimensions"].bounds.contains(2048)


def test_grid_env_override_and_constraint_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grid = load_grid()
    raw = json.loads(grid.source_path.read_text(encoding="utf-8"))
    raw["regimes"]["default"]["default_query_hops"] = 8
    bad_path = tmp_path / "bad_grid.json"
    bad_path.write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setenv("ORG_BRAIN_GEN_GRID_PATH", str(bad_path))
    with pytest.raises(GridValidationError, match="default_le_max_hops"):
        load_config()

    valid_raw = copy.deepcopy(raw)
    valid_raw["regimes"]["default"]["default_query_hops"] = 2
    valid_raw["generation"] = 7
    good_path = tmp_path / "good_grid.json"
    good_path.write_text(json.dumps(valid_raw), encoding="utf-8")
    monkeypatch.setenv("ORG_BRAIN_GEN_GRID_PATH", str(good_path))
    loaded = load_grid()
    assert loaded.generation == 7


def test_grid_ledger_lifecycle_enforced() -> None:
    grid = load_grid()
    ledger = grid.create_ledger()
    assert ledger.register("cell_alpha") == "represented"
    with pytest.raises(GridValidationError, match="Invalid transition"):
        ledger.advance("cell_alpha", "proposed")
    for state in ("applicable", "proposed", "dispatched", "evaluated", "verified"):
        assert ledger.advance("cell_alpha", state) == state
    with pytest.raises(GridValidationError, match="verified_ok"):
        ledger.advance("cell_alpha", "promoted")
    assert ledger.advance("cell_alpha", "promoted", evidence={"verified_ok": True}) == "promoted"
    assert ledger.state_of("cell_alpha") == "promoted"
    assert len(ledger.history_of("cell_alpha")) == 7
