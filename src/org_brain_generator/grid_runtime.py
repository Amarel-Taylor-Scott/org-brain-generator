"""Configuration Settings Grid runtime with bounds clamping, expansion, and ledger."""

from __future__ import annotations

import copy
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_GRID_ENV_VAR = "ORG_BRAIN_GEN_GRID_PATH"
_GRID_FILENAME = "generator_grid.json"
_SHARE_SUBPATH = ("share", "org_brain_generator", "config", _GRID_FILENAME)
_PRESETS_SHARE_SUBPATH = ("share", "org_brain_generator", "examples", "blueprints")


class GridValidationError(ValueError):
    """Raised when a settings grid, parameter bound, constraint, or ledger step fails."""


@dataclass(frozen=True)
class ParameterBounds:
    """Clamping and boundary-expansion metadata for a single grid axis."""

    axis_id: str
    kind: str
    low: int | float | None = None
    high: int | float | None = None
    step: int | float | None = None
    choices: tuple[Any, ...] = ()

    def contains(self, value: Any) -> bool:
        """Return True when value satisfies this axis domain."""
        if self.kind == "boolean":
            return isinstance(value, bool)
        if self.kind == "choice":
            return any(value == option and type(value) is type(option) for option in self.choices)
        if self.kind == "integer_range":
            if isinstance(value, bool) or not isinstance(value, int):
                return False
            if self.low is None or self.high is None:
                return False
            return int(self.low) <= value <= int(self.high)
        raise GridValidationError(f"Unsupported axis kind '{self.kind}' on '{self.axis_id}'")

    def clamp(self, value: Any) -> Any:
        """Clamp integer_range values into bounds; validate choice and boolean strictly."""
        if self.kind == "integer_range":
            if isinstance(value, bool) or not isinstance(value, int):
                raise GridValidationError(
                    f"Axis '{self.axis_id}' expects integer value, got {type(value).__name__}"
                )
            if self.low is None or self.high is None:
                raise GridValidationError(f"Axis '{self.axis_id}' is missing bounds")
            low_val = int(self.low)
            high_val = int(self.high)
            if value < low_val:
                return low_val
            if value > high_val:
                return high_val
            return value
        if not self.contains(value):
            raise GridValidationError(
                f"Value {value!r} is outside domain for axis '{self.axis_id}'"
            )
        return value

    def expand_for_value(self, value: Any, margin_steps: int) -> ParameterBounds:
        """Expand integer_range or choice bounds to cover an out-of-range empirical optimum."""
        if margin_steps < 1:
            raise GridValidationError("margin_steps must be positive")
        if self.kind == "integer_range":
            if isinstance(value, bool) or not isinstance(value, int):
                raise GridValidationError(
                    f"Cannot expand integer_range axis '{self.axis_id}' with {type(value).__name__}"
                )
            if self.low is None or self.high is None or self.step is None:
                raise GridValidationError(f"Axis '{self.axis_id}' is missing integer range metadata")
            step_val = int(self.step)
            new_low = int(self.low)
            new_high = int(self.high)
            if value < new_low:
                new_low = value - (step_val * margin_steps)
            if value > new_high:
                new_high = value + (step_val * margin_steps)
            return ParameterBounds(
                axis_id=self.axis_id,
                kind=self.kind,
                low=new_low,
                high=new_high,
                step=step_val,
                choices=self.choices,
            )
        if self.kind == "choice":
            if self.contains(value):
                return self
            return ParameterBounds(
                axis_id=self.axis_id,
                kind=self.kind,
                choices=self.choices + (value,),
            )
        raise GridValidationError(f"Cannot expand boolean axis '{self.axis_id}'")


@dataclass(frozen=True)
class NodeParameter:
    """Single declared axis inside a NodeGrid specification."""

    axis_id: str
    bounds: ParameterBounds

    @classmethod
    def from_raw(cls, axis_id: str, raw: dict[str, Any]) -> NodeParameter:
        if not isinstance(raw, dict) or "kind" not in raw:
            raise GridValidationError(f"Axis '{axis_id}' must be an object with 'kind'")
        kind = str(raw["kind"])
        if kind == "integer_range":
            for req in ("low", "high", "step"):
                if req not in raw:
                    raise GridValidationError(f"Axis '{axis_id}' missing '{req}'")
            low = raw["low"]
            high = raw["high"]
            step = raw["step"]
            if (
                isinstance(low, bool)
                or isinstance(high, bool)
                or isinstance(step, bool)
                or not isinstance(low, int)
                or not isinstance(high, int)
                or not isinstance(step, int)
            ):
                raise GridValidationError(f"Axis '{axis_id}' bounds and step must be integers")
            if low > high or step < 1:
                raise GridValidationError(f"Axis '{axis_id}' has invalid integer_range bounds")
            return cls(
                axis_id=axis_id,
                bounds=ParameterBounds(axis_id=axis_id, kind=kind, low=low, high=high, step=step),
            )
        if kind == "choice":
            choices = raw.get("choices")
            if not isinstance(choices, list) or not choices:
                raise GridValidationError(f"Axis '{axis_id}' must define non-empty choices")
            return cls(
                axis_id=axis_id,
                bounds=ParameterBounds(axis_id=axis_id, kind=kind, choices=tuple(choices)),
            )
        if kind == "boolean":
            return cls(axis_id=axis_id, bounds=ParameterBounds(axis_id=axis_id, kind=kind))
        raise GridValidationError(f"Unsupported axis kind '{kind}' for '{axis_id}'")

    def to_raw(self) -> dict[str, Any]:
        if self.bounds.kind == "integer_range":
            return {
                "kind": self.bounds.kind,
                "low": self.bounds.low,
                "high": self.bounds.high,
                "step": self.bounds.step,
            }
        if self.bounds.kind == "choice":
            return {
                "kind": self.bounds.kind,
                "choices": list(self.bounds.choices),
            }
        return {"kind": self.bounds.kind}


@dataclass
class GridLedger:
    """Lifecycle state machine for configuration cells."""

    lifecycle_order: tuple[str, ...]
    _states: dict[str, str] = field(default_factory=dict)
    _history: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def register(self, cell_id: str, metadata: dict[str, Any] | None = None) -> str:
        """Register a cell at the initial represented lifecycle stage."""
        if not self.lifecycle_order:
            raise GridValidationError("lifecycle_order must not be empty")
        initial = self.lifecycle_order[0]
        if cell_id in self._states:
            raise GridValidationError(f"Cell '{cell_id}' is already registered")
        self._states[cell_id] = initial
        self._history[cell_id] = [{"state": initial, "metadata": dict(metadata or {})}]
        return initial

    def advance(
        self,
        cell_id: str,
        target_state: str,
        evidence: dict[str, Any] | None = None,
    ) -> str:
        """Advance a cell by exactly one lifecycle step."""
        if cell_id not in self._states:
            raise GridValidationError(f"Unknown cell '{cell_id}'")
        if target_state not in self.lifecycle_order:
            raise GridValidationError(f"Unknown lifecycle state '{target_state}'")
        current = self._states[cell_id]
        cur_idx = self.lifecycle_order.index(current)
        tgt_idx = self.lifecycle_order.index(target_state)
        if tgt_idx != cur_idx + 1:
            raise GridValidationError(
                f"Invalid transition for '{cell_id}': '{current}' -> '{target_state}'"
            )
        if target_state == self.lifecycle_order[-1]:
            if not evidence or not evidence.get("verified_ok"):
                raise GridValidationError(
                    f"Cannot promote cell '{cell_id}' without verified_ok evidence"
                )
        self._states[cell_id] = target_state
        self._history[cell_id].append(
            {"state": target_state, "evidence": dict(evidence or {})}
        )
        return target_state

    def state_of(self, cell_id: str) -> str:
        if cell_id not in self._states:
            raise GridValidationError(f"Unknown cell '{cell_id}'")
        return self._states[cell_id]

    def history_of(self, cell_id: str) -> list[dict[str, Any]]:
        if cell_id not in self._history:
            raise GridValidationError(f"Unknown cell '{cell_id}'")
        return copy.deepcopy(self._history[cell_id])

    def snapshot(self) -> dict[str, Any]:
        return {
            "lifecycle_order": list(self.lifecycle_order),
            "cells": {cid: self._states[cid] for cid in sorted(self._states)},
        }


class NodeGrid:
    """Multi-dimensional configuration settings grid with constraints and regimes."""

    def __init__(self, raw: dict[str, Any], source_path: Path | None = None) -> None:
        if not isinstance(raw, dict):
            raise GridValidationError("Grid JSON payload must be an object")
        for key in (
            "schema_id",
            "grid_id",
            "generation",
            "default_regime",
            "lifecycle_order",
            "axes",
            "constraints",
            "regimes",
            "constants",
        ):
            if key not in raw:
                raise GridValidationError(f"Grid missing required top-level key '{key}'")

        self.schema_id = str(raw["schema_id"])
        self.grid_id = str(raw["grid_id"])
        generation = raw["generation"]
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
            raise GridValidationError("Grid generation must be a positive integer")
        self.generation = generation
        self.default_regime = str(raw["default_regime"])
        lifecycle = raw["lifecycle_order"]
        if not isinstance(lifecycle, list) or not lifecycle:
            raise GridValidationError("lifecycle_order must be a non-empty list")
        self.lifecycle_order: tuple[str, ...] = tuple(str(item) for item in lifecycle)
        self.source_path = source_path
        self._raw = copy.deepcopy(raw)

        raw_axes = raw["axes"]
        if not isinstance(raw_axes, dict) or not raw_axes:
            raise GridValidationError("axes must be a non-empty object")
        self.axes: dict[str, NodeParameter] = {
            axis_id: NodeParameter.from_raw(axis_id, spec)
            for axis_id, spec in raw_axes.items()
        }

        self.constraints: list[dict[str, Any]] = list(raw["constraints"])
        self.regimes: dict[str, dict[str, Any]] = copy.deepcopy(raw["regimes"])
        self.constants: dict[str, Any] = copy.deepcopy(raw["constants"])
        if self.default_regime not in self.regimes:
            raise GridValidationError(
                f"default_regime '{self.default_regime}' is not declared in regimes"
            )
        for regime_name in self.regimes:
            self.validate_cell(self.regimes[regime_name], label=regime_name)

    def available_regimes(self) -> list[str]:
        return sorted(self.regimes)

    def get_static_policy(self, key: str, default: Any = None) -> Any:
        if key in self.constants:
            return copy.deepcopy(self.constants[key])
        return default

    def const(self, key: str) -> Any:
        if key not in self.constants:
            raise GridValidationError(f"Unknown grid constant '{key}'")
        return copy.deepcopy(self.constants[key])

    def validate_cell(self, cell: dict[str, Any], label: str = "cell") -> dict[str, Any]:
        """Validate every axis value and cross-parameter constraint for a cell."""
        if not isinstance(cell, dict):
            raise GridValidationError(f"Cell '{label}' must be an object")
        for axis_id, param in self.axes.items():
            if axis_id not in cell:
                raise GridValidationError(f"Cell '{label}' missing axis '{axis_id}'")
            if not param.bounds.contains(cell[axis_id]):
                raise GridValidationError(
                    f"Cell '{label}' axis '{axis_id}' value {cell[axis_id]!r} out of bounds"
                )
        for constraint in self.constraints:
            cid = str(constraint.get("id", "unnamed"))
            kind = str(constraint.get("kind", ""))
            left_key = str(constraint.get("left", ""))
            right_key = str(constraint.get("right", ""))
            if kind == "lte":
                if cell[left_key] > cell[right_key]:
                    raise GridValidationError(
                        f"Cell '{label}' violated constraint '{cid}': "
                        f"{left_key}={cell[left_key]} > {right_key}={cell[right_key]}"
                    )
            elif kind == "lt":
                if cell[left_key] >= cell[right_key]:
                    raise GridValidationError(
                        f"Cell '{label}' violated constraint '{cid}': "
                        f"{left_key}={cell[left_key]} >= {right_key}={cell[right_key]}"
                    )
            else:
                raise GridValidationError(f"Unsupported constraint kind '{kind}' in '{cid}'")
        return copy.deepcopy(cell)

    def resolve_regime(self, regime: str | None = None) -> ResolvedConfig:
        """Resolve a named regime into a validated ResolvedConfig instance."""
        target = regime or self.default_regime
        if target not in self.regimes:
            raise GridValidationError(
                f"Unknown regime '{target}'. Available: {', '.join(self.available_regimes())}"
            )
        cell = self.validate_cell(self.regimes[target], label=target)
        return ResolvedConfig(grid=self, regime=target, values=cell)

    def clamp_value(self, axis_id: str, value: Any) -> Any:
        if axis_id not in self.axes:
            raise GridValidationError(f"Unknown axis '{axis_id}'")
        return self.axes[axis_id].bounds.clamp(value)

    def expand_axis(
        self,
        axis_id: str,
        observed_value: Any,
        margin_steps: int | None = None,
    ) -> NodeGrid:
        """Return a new-generation NodeGrid with expanded bounds for axis_id."""
        if axis_id not in self.axes:
            raise GridValidationError(f"Unknown axis '{axis_id}'")
        active_margin = (
            int(margin_steps)
            if margin_steps is not None
            else int(self.regimes[self.default_regime]["expansion_margin_steps"])
        )
        param = self.axes[axis_id]
        expanded = param.bounds.expand_for_value(observed_value, active_margin)
        if expanded == param.bounds:
            return self
        new_raw = copy.deepcopy(self._raw)
        new_raw["generation"] = self.generation + 1
        new_raw["axes"][axis_id] = NodeParameter(axis_id=axis_id, bounds=expanded).to_raw()
        return NodeGrid(new_raw, source_path=self.source_path)

    def create_ledger(self) -> GridLedger:
        """Create a GridLedger seeded with this grid's lifecycle ordering."""
        return GridLedger(lifecycle_order=self.lifecycle_order)

    def summary(self, regime: str | None = None) -> dict[str, Any]:
        cfg = self.resolve_regime(regime)
        ledger = self.create_ledger()
        cell_id = f"{self.grid_id}:{cfg.regime}:gen{self.generation}"
        ledger.register(cell_id, metadata={"regime": cfg.regime, "generation": self.generation})
        return {
            "schema_id": self.schema_id,
            "grid_id": self.grid_id,
            "generation": self.generation,
            "regime": cfg.regime,
            "available_regimes": self.available_regimes(),
            "axes_count": len(self.axes),
            "constraints": copy.deepcopy(self.constraints),
            "values": copy.deepcopy(cfg.values),
            "ledger": ledger.snapshot(),
        }


@dataclass(frozen=True)
class ResolvedConfig:
    """Validated regime-bound configuration view backed by a NodeGrid."""

    grid: NodeGrid
    regime: str
    values: dict[str, Any]

    def param(self, key: str) -> Any:
        if key not in self.values:
            raise GridValidationError(f"Unknown parameter '{key}' in regime '{self.regime}'")
        return copy.deepcopy(self.values[key])

    def const(self, key: str) -> Any:
        return self.grid.const(key)

    def clamp(self, key: str, value: Any) -> Any:
        return self.grid.clamp_value(key, value)


def resolve_grid_path(grid_path: str | Path | None = None) -> Path:
    """Locate generator_grid.json via explicit arg, env var, source tree, or share dir."""
    if grid_path is not None:
        candidate = Path(grid_path)
        if not candidate.is_file():
            raise GridValidationError(f"Grid file not found: {candidate}")
        return candidate

    env_path = os.environ.get(_GRID_ENV_VAR)
    if env_path:
        candidate = Path(env_path)
        if not candidate.is_file():
            raise GridValidationError(
                f"Grid file from {_GRID_ENV_VAR} not found: {candidate}"
            )
        return candidate

    repo_root = Path(__file__).resolve().parent.parent.parent
    local_candidate = repo_root / "config" / _GRID_FILENAME
    if local_candidate.is_file():
        return local_candidate

    share_candidate = Path(sys.prefix).joinpath(*_SHARE_SUBPATH)
    if share_candidate.is_file():
        return share_candidate

    raise GridValidationError(
        f"Unable to locate {_GRID_FILENAME}; set {_GRID_ENV_VAR} to a valid path."
    )


def resolve_presets_dir() -> Path:
    """Locate built-in example blueprint directory in source checkout or installed share dir."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    local_candidate = repo_root / "examples" / "blueprints"
    if local_candidate.is_dir():
        return local_candidate

    share_candidate = Path(sys.prefix).joinpath(*_PRESETS_SHARE_SUBPATH)
    if share_candidate.is_dir():
        return share_candidate

    raise GridValidationError("Unable to locate built-in preset blueprints directory.")


def load_grid(grid_path: str | Path | None = None) -> NodeGrid:
    """Load and validate a NodeGrid from JSON."""
    path = resolve_grid_path(grid_path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GridValidationError(f"Failed to read grid file {path}: {exc}") from exc
    return NodeGrid(raw, source_path=path)


def load_config(
    regime: str | None = None,
    grid_path: str | Path | None = None,
) -> ResolvedConfig:
    """Load grid JSON and resolve a named regime configuration."""
    return load_grid(grid_path).resolve_regime(regime)
