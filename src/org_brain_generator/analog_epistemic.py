"""Pure-stdlib analog epistemic scoring, contention, comment, mention, and ranking engine.

Replaces binary epistemic judgments (yes/no, pass/fail, answered/unanswered) with
grid-governed 0-to-scale analog profiles, dual-channel support/refutation contention
tracking, echo-collapsed mention lineage, uncertainty intervals, anti-gaming ceilings,
overlapping dominance bands, and Pareto frontiers. Structural/security invariants
remain fail-closed boundaries outside analog averaging.
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

_ANALOG_GRID_ENV_VAR = "ORG_BRAIN_ANALOG_GRID_PATH"
_ANALOG_GRID_FILENAME = "analog_epistemic_grid.json"
_ANALOG_SHARE_SUBPATH = ("share", "org_brain_generator", "config", _ANALOG_GRID_FILENAME)
_FIRST_INDEX = 0


class AnalogConfigError(ValueError):
    """Raised when an analog epistemic grid or input record violates schema rules."""


@dataclass(frozen=True)
class AnalogAxisReading:
    """Single analog measurement preserving None (unknown) distinct from zero."""

    axis: str
    value: float | None
    origin: str = "unknown"

    @property
    def observed(self) -> bool:
        return self.value is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "value": self.value,
            "origin": self.origin,
            "observed": self.observed,
        }


def resolve_analog_grid_path(grid_path: str | Path | None = None) -> Path:
    """Locate analog_epistemic_grid.json via explicit arg, env var, repo tree, or share dir."""
    if grid_path is not None:
        candidate = Path(grid_path)
        if not candidate.is_file():
            raise AnalogConfigError(f"Analog grid file not found: {candidate}")
        return candidate

    env_path = os.environ.get(_ANALOG_GRID_ENV_VAR)
    if env_path:
        candidate = Path(env_path)
        if not candidate.is_file():
            raise AnalogConfigError(
                f"Analog grid file from {_ANALOG_GRID_ENV_VAR} not found: {candidate}"
            )
        return candidate

    repo_root = Path(__file__).resolve().parent.parent.parent
    local_candidate = repo_root / "config" / _ANALOG_GRID_FILENAME
    if local_candidate.is_file():
        return local_candidate

    share_candidate = Path(sys.prefix).joinpath(*_ANALOG_SHARE_SUBPATH)
    if share_candidate.is_file():
        return share_candidate

    raise AnalogConfigError(
        f"Unable to locate {_ANALOG_GRID_FILENAME}; set {_ANALOG_GRID_ENV_VAR} to a valid path."
    )


def load_analog_grid(grid_path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the declarative analog epistemic configuration grid."""
    path = resolve_analog_grid_path(grid_path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AnalogConfigError(f"Failed to read analog grid {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise AnalogConfigError("Analog grid root must be a JSON object.")
    for key in ("scale", "axes", "regimes", "dimension_sets", "constants"):
        if key not in raw:
            raise AnalogConfigError(f"Analog grid missing required key '{key}'.")
    return raw


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _round_val(value: float, digits: int) -> float:
    return round(float(value), digits)


def _clamp_axis_param(spec: Mapping[str, Any], value: Any, axis_name: str) -> float | int:
    kind = spec.get("type")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnalogConfigError(f"Parameter '{axis_name}' must be numeric.")
    low = float(spec["low"])
    high = float(spec["high"])
    clamped = _clamp(float(value), low, high)
    if kind == "integer_range":
        return int(round(clamped))
    return clamped


def resolve_analog_regime(
    grid: Mapping[str, Any] | None = None,
    regime: str | None = None,
) -> dict[str, Any]:
    """Resolve and clamp all tunable parameters and ranking weights for a named regime."""
    active_grid = dict(grid) if grid is not None else load_analog_grid()
    regimes = active_grid["regimes"]
    name = regime or str(active_grid["default_regime"])
    if name not in regimes:
        raise AnalogConfigError(f"Unknown analog regime '{name}'. Available: {sorted(regimes)}")

    entry = regimes[name]
    overrides = dict(entry.get("params", {}))
    params: dict[str, float | int] = {}
    for axis_name, spec in active_grid["axes"].items():
        raw_val = overrides.get(axis_name, spec["default"])
        params[axis_name] = _clamp_axis_param(spec, raw_val, axis_name)

    ranking_weights = {
        str(k): float(v)
        for k, v in dict(entry.get("ranking_weights", {})).items()
        if float(v) > 0.0
    }
    return {
        "regime": name,
        "description": str(entry.get("description", "")),
        "scale": dict(active_grid["scale"]),
        "params": params,
        "ranking_weights": ranking_weights,
        "question_weights": {
            str(k): float(v) for k, v in dict(active_grid.get("question_weights", {})).items()
        },
        "lower_is_better_axes": set(active_grid.get("lower_is_better_axes", [])),
        "epistemic_origins": set(active_grid.get("epistemic_origins", [])),
        "hard_invariant_keys": list(active_grid.get("hard_invariant_keys", [])),
        "pareto_objectives": list(active_grid.get("pareto_objectives", [])),
        "constants": dict(active_grid.get("constants", {})),
        "dimension_sets": dict(active_grid.get("dimension_sets", {})),
    }


def _parse_reading(
    axis: str,
    raw: Any,
    scale_min: float,
    scale_max: float,
    valid_origins: set[str],
) -> AnalogAxisReading:
    if raw is None:
        return AnalogAxisReading(axis=axis, value=None, origin="unknown")
    if isinstance(raw, Mapping):
        raw_val = raw.get("value")
        origin = str(raw.get("origin", "unknown" if raw_val is None else "inferred"))
        if valid_origins and origin not in valid_origins:
            raise AnalogConfigError(f"Invalid epistemic origin '{origin}' for axis '{axis}'.")
        if raw_val is None:
            return AnalogAxisReading(axis=axis, value=None, origin=origin)
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise AnalogConfigError(f"Axis '{axis}' value must be numeric or null.")
        return AnalogAxisReading(
            axis=axis,
            value=_clamp(float(raw_val), scale_min, scale_max),
            origin=origin,
        )
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise AnalogConfigError(f"Axis '{axis}' value must be numeric or null.")
    return AnalogAxisReading(
        axis=axis,
        value=_clamp(float(raw), scale_min, scale_max),
        origin="inferred",
    )


def _compute_tension(
    support: float,
    refutation: float,
    params: Mapping[str, float | int],
    scale: Mapping[str, Any],
) -> float:
    scale_min = float(scale["min"])
    scale_max = float(scale["max"])
    harmonic_factor = float(scale["harmonic_factor"])
    min_blend = float(params["tension_min_blend"])
    total = support + refutation
    if total <= 0.0:
        return scale_min
    min_side = min(support, refutation)
    harmonic = (harmonic_factor * support * refutation) / total
    raw = (min_blend * min_side) + ((1.0 - min_blend) * harmonic)
    return _clamp(raw, scale_min, scale_max)


def _saturation_score(effective_count: float, scale_max: float, half_k: float) -> float:
    if effective_count <= 0.0:
        return 0.0
    return _clamp(scale_max * (effective_count / (effective_count + half_k)), 0.0, scale_max)


def collapse_echo_mentions(
    mentions: Sequence[Mapping[str, Any]],
    *,
    regime: str | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collapse syndicated/echoed mentions by root lineage so copies cannot inflate strength."""
    resolved = resolve_analog_regime(grid=grid, regime=regime)
    scale = resolved["scale"]
    params = resolved["params"]
    scale_min = float(scale["min"])
    scale_max = float(scale["max"])
    digits = int(scale["rounding_digits"])
    echo_decay = float(params["echo_decay_factor"])
    half_k = float(params["source_half_saturation"])

    if not mentions:
        return {
            "raw_count": 0,
            "unique_roots": 0,
            "effective_independent_sources": 0.0,
            "echo_duplication_ratio_0_100": None,
            "strength_0_100": 0.0,
            "independence_0_100": None,
            "lineages": {},
        }

    grouped: dict[str, list[float]] = {}
    for item in mentions:
        root_id = str(item.get("root_source_id") or item.get("source_id") or "unspecified_root")
        raw_strength = item.get("strength", scale_max)
        if raw_strength is None:
            norm_strength = 0.0
        elif isinstance(raw_strength, bool) or not isinstance(raw_strength, (int, float)):
            raise AnalogConfigError("Mention 'strength' must be numeric or null.")
        else:
            norm_strength = _clamp(float(raw_strength), scale_min, scale_max) / scale_max
        grouped.setdefault(root_id, []).append(norm_strength)

    effective_total = 0.0
    lineage_summary: dict[str, dict[str, Any]] = {}
    for root_id in sorted(grouped):
        strengths = sorted(grouped[root_id], reverse=True)
        root_eff = 0.0
        for rank, val in enumerate(strengths):
            root_eff += val * (echo_decay ** rank)
        effective_total += root_eff
        lineage_summary[root_id] = {
            "raw_mentions": len(strengths),
            "effective_contribution": _round_val(root_eff, digits),
        }

    raw_count = len(mentions)
    raw_mass = sum(sum(vals) for vals in grouped.values())
    if raw_mass <= 0.0:
        echo_ratio = scale_min
        independence = scale_min
    else:
        ratio = _clamp(1.0 - (effective_total / raw_mass), 0.0, 1.0)
        echo_ratio = scale_max * ratio
        independence = scale_max * (1.0 - ratio)

    strength_score = _saturation_score(effective_total, scale_max, half_k)
    return {
        "raw_count": raw_count,
        "unique_roots": len(grouped),
        "effective_independent_sources": _round_val(effective_total, digits),
        "echo_duplication_ratio_0_100": _round_val(echo_ratio, digits),
        "strength_0_100": _round_val(strength_score, digits),
        "independence_0_100": _round_val(independence, digits),
        "lineages": lineage_summary,
    }


def aggregate_comments(
    comments: Sequence[Mapping[str, Any]],
    *,
    regime: str | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate weighted annotations with author-echo decay and dual support/refutation mass."""
    resolved = resolve_analog_regime(grid=grid, regime=regime)
    scale = resolved["scale"]
    params = resolved["params"]
    scale_min = float(scale["min"])
    scale_max = float(scale["max"])
    signed_min = float(scale["signed_min"])
    signed_max = float(scale["signed_max"])
    digits = int(scale["rounding_digits"])
    echo_decay = float(params["echo_decay_factor"])
    half_k = float(params["source_half_saturation"])

    if not comments:
        return {
            "comment_count_raw": 0,
            "author_count_unique": 0,
            "support_mass_0_100": 0.0,
            "refutation_mass_0_100": 0.0,
            "signal_intensity_0_100": 0.0,
            "mean_salience_0_100": None,
            "consensus_convergence_0_100": None,
            "dominant_stance_signed": 0.0,
        }

    w_sal = float(params["comment_weight_salience"])
    w_auth = float(params["comment_weight_authority"])
    w_spec = float(params["comment_weight_specificity"])
    w_fresh = float(params["comment_weight_freshness"])
    w_cons = float(params["comment_weight_constructiveness"])
    w_sum = w_sal + w_auth + w_spec + w_fresh + w_cons
    if w_sum <= 0.0:
        raise AnalogConfigError("Comment axis weights must sum to a positive value.")

    by_author: dict[str, list[tuple[float, float, float]]] = {}
    salience_values: list[float] = []
    for item in comments:
        author_id = str(item.get("author_id") or "anonymous_author")
        stance_raw = item.get("stance_signed", 0.0)
        if isinstance(stance_raw, bool) or not isinstance(stance_raw, (int, float)):
            raise AnalogConfigError("Comment 'stance_signed' must be numeric.")
        stance = _clamp(float(stance_raw), signed_min, signed_max) / scale_max

        def _norm_field(field_name: str) -> float:
            raw = item.get(field_name, scale["half"])
            if raw is None:
                return float(scale["half"]) / scale_max
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise AnalogConfigError(f"Comment '{field_name}' must be numeric or null.")
            return _clamp(float(raw), scale_min, scale_max) / scale_max

        sal = _norm_field("salience")
        auth = _norm_field("author_authority")
        spec = _norm_field("specificity")
        fresh = _norm_field("freshness")
        cons = _norm_field("constructiveness")
        salience_values.append(sal * scale_max)

        weight = (
            (w_sal * sal)
            + (w_auth * auth)
            + (w_spec * spec)
            + (w_fresh * fresh)
            + (w_cons * cons)
        ) / w_sum
        by_author.setdefault(author_id, []).append((weight, stance, sal))

    support_eff = 0.0
    refute_eff = 0.0
    weighted_stances: list[tuple[float, float]] = []
    for author_id in sorted(by_author):
        entries = sorted(by_author[author_id], key=lambda row: row[0], reverse=True)
        for rank, (base_w, stance, _sal) in enumerate(entries):
            eff_w = base_w * (echo_decay ** rank)
            if stance > 0.0:
                support_eff += eff_w * stance
            elif stance < 0.0:
                refute_eff += eff_w * abs(stance)
            weighted_stances.append((eff_w, stance))

    total_w = sum(w for w, _ in weighted_stances)
    if total_w <= 0.0:
        mean_stance = 0.0
        convergence = scale_min
    else:
        mean_stance = sum(w * s for w, s in weighted_stances) / total_w
        variance = sum(
            w * (s - mean_stance) * (s - mean_stance) for w, s in weighted_stances
        ) / total_w
        dispersion_w = float(params["comment_dispersion_weight"])
        convergence = scale_max * _clamp(1.0 - (dispersion_w * math.sqrt(variance)), 0.0, 1.0)

    support_score = _saturation_score(support_eff, scale_max, half_k)
    refute_score = _saturation_score(refute_eff, scale_max, half_k)
    intensity = _saturation_score(support_eff + refute_eff, scale_max, half_k)
    mean_sal = sum(salience_values) / len(salience_values)
    return {
        "comment_count_raw": len(comments),
        "author_count_unique": len(by_author),
        "support_mass_0_100": _round_val(support_score, digits),
        "refutation_mass_0_100": _round_val(refute_score, digits),
        "signal_intensity_0_100": _round_val(intensity, digits),
        "mean_salience_0_100": _round_val(mean_sal, digits),
        "consensus_convergence_0_100": _round_val(convergence, digits),
        "dominant_stance_signed": _round_val(mean_stance * scale_max, digits),
    }


def _combine_channels(parts: Sequence[tuple[float, float]]) -> float:
    total_w = sum(w for _val, w in parts if w > 0.0)
    if total_w <= 0.0:
        return 0.0
    return sum(val * w for val, w in parts if w > 0.0) / total_w


def evaluate_contention(
    contention_id: str,
    *,
    support_0_100: float | None = None,
    refutation_0_100: float | None = None,
    support_mentions: Sequence[Mapping[str, Any]] | None = None,
    refutation_mentions: Sequence[Mapping[str, Any]] | None = None,
    comments: Sequence[Mapping[str, Any]] | None = None,
    regime: str | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a dual-channel contention without collapsing ignorance into conflict."""
    resolved = resolve_analog_regime(grid=grid, regime=regime)
    scale = resolved["scale"]
    params = resolved["params"]
    states = resolved["constants"]["contention_states"]
    scale_min = float(scale["min"])
    scale_max = float(scale["max"])
    digits = int(scale["rounding_digits"])

    sup_mention_res = collapse_echo_mentions(support_mentions or [], grid=grid, regime=regime)
    ref_mention_res = collapse_echo_mentions(refutation_mentions or [], grid=grid, regime=regime)
    comment_res = aggregate_comments(comments or [], grid=grid, regime=regime)

    sup_parts: list[tuple[float, float]] = []
    ref_parts: list[tuple[float, float]] = []
    if support_0_100 is not None:
        sup_parts.append((_clamp(float(support_0_100), scale_min, scale_max), 1.0))
    if refutation_0_100 is not None:
        ref_parts.append((_clamp(float(refutation_0_100), scale_min, scale_max), 1.0))
    if support_mentions:
        sup_parts.append((float(sup_mention_res["strength_0_100"]), float(params["mention_blend_weight"])))
    if refutation_mentions:
        ref_parts.append((float(ref_mention_res["strength_0_100"]), float(params["mention_blend_weight"])))
    if comments:
        cw = float(params["comment_blend_weight"])
        sup_parts.append((float(comment_res["support_mass_0_100"]), cw))
        ref_parts.append((float(comment_res["refutation_mass_0_100"]), cw))

    has_any_signal = bool(sup_parts or ref_parts)
    support_final = _combine_channels(sup_parts) if sup_parts else scale_min
    refutation_final = _combine_channels(ref_parts) if ref_parts else scale_min
    tension = _compute_tension(support_final, refutation_final, params, scale)
    balance = support_final - refutation_final
    margin = abs(balance)
    peak_side = max(support_final, refutation_final)

    if (not has_any_signal) or peak_side <= float(params["sparse_signal_max"]):
        state_band = str(states["unobserved"])
    elif tension >= float(params["contested_tension_min"]):
        state_band = str(states["contested"])
    elif balance >= float(params["strong_balance_min"]):
        state_band = str(states["supported"])
    elif balance <= -float(params["strong_balance_min"]):
        state_band = str(states["refuted"])
    elif balance >= float(params["leaning_balance_min"]):
        state_band = str(states["lean_supported"])
    elif balance <= -float(params["leaning_balance_min"]):
        state_band = str(states["lean_refuted"])
    else:
        state_band = str(states["mixed"])

    ind_candidates: list[float] = []
    if support_mentions and sup_mention_res["independence_0_100"] is not None:
        ind_candidates.append(float(sup_mention_res["independence_0_100"]))
    if refutation_mentions and ref_mention_res["independence_0_100"] is not None:
        ind_candidates.append(float(ref_mention_res["independence_0_100"]))
    min_independence = min(ind_candidates) if ind_candidates else None

    return {
        "contention_id": contention_id,
        "regime": resolved["regime"],
        "observed_signal": has_any_signal,
        "support_strength_0_100": _round_val(support_final, digits),
        "refutation_strength_0_100": _round_val(refutation_final, digits),
        "signed_balance": _round_val(balance, digits),
        "dominance_margin_0_100": _round_val(margin, digits),
        "tension_index_0_100": _round_val(tension, digits),
        "state_band": state_band,
        "min_source_independence_0_100": _round_val(min_independence, digits)
        if min_independence is not None
        else None,
        "support_mentions": sup_mention_res,
        "refutation_mentions": ref_mention_res,
        "comments": comment_res,
    }


def score_question(
    question_id: str,
    dimensions: Mapping[str, Any],
    *,
    abstained_with_reason: bool = False,
    has_missing_ref: bool = False,
    regime: str | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Score an interrogatory question analogly without binary answered/unanswered logic."""
    resolved = resolve_analog_regime(grid=grid, regime=regime)
    scale = resolved["scale"]
    params = resolved["params"]
    bands = resolved["constants"]["question_bands"]
    scale_min = float(scale["min"])
    scale_max = float(scale["max"])
    digits = int(scale["rounding_digits"])
    valid_origins = resolved["epistemic_origins"]
    weights = dict(resolved["question_weights"])

    readings: dict[str, AnalogAxisReading] = {}
    for axis in weights:
        readings[axis] = _parse_reading(axis, dimensions.get(axis), scale_min, scale_max, valid_origins)

    if abstained_with_reason and not readings["abstention_honesty"].observed:
        bonus_val = (
            float(params["abstention_honesty_with_ref"])
            if has_missing_ref
            else float(params["abstention_honesty_floor"])
        )
        readings["abstention_honesty"] = AnalogAxisReading(
            axis="abstention_honesty",
            value=_clamp(bonus_val, scale_min, scale_max),
            origin="measured",
        )

    total_w = sum(max(0.0, w) for w in weights.values())
    observed_w = 0.0
    weighted_sum = 0.0
    missing_axes: list[str] = []
    for axis, w in weights.items():
        if w <= 0.0:
            continue
        reading = readings[axis]
        if reading.observed and reading.value is not None:
            observed_w += w
            weighted_sum += reading.value * w
        else:
            missing_axes.append(axis)

    coverage_frac = (observed_w / total_w) if total_w > 0.0 else 0.0
    coverage_score = coverage_frac * scale_max
    raw_score = (weighted_sum / observed_w) if observed_w > 0.0 else None

    missing_spread = float(params["interval_missing_spread"])
    half_width = (1.0 - coverage_frac) * missing_spread
    if raw_score is None:
        readiness = None
        low_b = scale_min
        high_b = scale_max
        band = str(bands["open"])
    else:
        ev_reading = readings["evidence_sufficiency"]
        capped_score = raw_score
        if ev_reading.observed and ev_reading.value is not None and ev_reading.value <= 0.0:
            capped_score = min(capped_score, float(params["unverified_ceiling"]))
        readiness = _clamp(capped_score, scale_min, scale_max)
        low_b = _clamp(readiness - half_width, scale_min, scale_max)
        high_b = _clamp(readiness + half_width, scale_min, scale_max)

        dep_reading = readings["dependency_satisfaction"]
        if (
            dep_reading.observed
            and dep_reading.value is not None
            and dep_reading.value <= float(params["blocked_dep_max"])
        ):
            band = str(bands["blocked"])
        elif readiness >= float(params["action_ready_min"]):
            band = str(bands["ready"])
        elif readiness >= float(params["usable_caveat_min"]):
            band = str(bands["caveat"])
        elif readiness >= float(params["needs_evidence_min"]):
            band = str(bands["needs_evidence"])
        else:
            band = str(bands["open"])

    return {
        "question_id": question_id,
        "regime": resolved["regime"],
        "readiness_score_0_100": _round_val(readiness, digits) if readiness is not None else None,
        "interval_low": _round_val(low_b, digits),
        "interval_high": _round_val(high_b, digits),
        "coverage_0_100": _round_val(coverage_score, digits),
        "readiness_band": band,
        "missing_axes": sorted(missing_axes),
        "per_axis": {k: v.to_dict() for k, v in readings.items()},
    }


def score_profile(
    entity_id: str,
    dimensions: Mapping[str, Any],
    *,
    contention: Mapping[str, Any] | None = None,
    hard_invariants: Mapping[str, Any] | None = None,
    regime: str | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute a decomposable 0-100 profile with interval bounds and anti-gaming ceilings."""
    resolved = resolve_analog_regime(grid=grid, regime=regime)
    scale = resolved["scale"]
    params = resolved["params"]
    bands = resolved["constants"]["rank_bands"]
    scale_min = float(scale["min"])
    scale_max = float(scale["max"])
    digits = int(scale["rounding_digits"])
    valid_origins = resolved["epistemic_origins"]
    lower_better = resolved["lower_is_better_axes"]
    weights = resolved["ranking_weights"]

    block_reasons: list[str] = []
    if hard_invariants:
        for key in resolved["hard_invariant_keys"]:
            if bool(hard_invariants.get(key, False)):
                block_reasons.append(key)
    invariant_blocked = bool(block_reasons)

    all_keys = set(weights.keys()) | set(dimensions.keys())
    readings: dict[str, AnalogAxisReading] = {
        axis: _parse_reading(axis, dimensions.get(axis), scale_min, scale_max, valid_origins)
        for axis in sorted(all_keys)
    }

    tension_val = 0.0
    tension_observed = False
    if contention is not None and contention.get("tension_index_0_100") is not None:
        tension_val = _clamp(float(contention["tension_index_0_100"]), scale_min, scale_max)
        tension_observed = True
    elif readings.get("tension_index") and readings["tension_index"].observed:
        tension_val = float(readings["tension_index"].value or 0.0)
        tension_observed = True

    independence_val: float | None = None
    if contention is not None and contention.get("min_source_independence_0_100") is not None:
        independence_val = float(contention["min_source_independence_0_100"])
    elif readings.get("source_independence") and readings["source_independence"].observed:
        independence_val = readings["source_independence"].value

    total_w = sum(weights.values())
    observed_w = 0.0
    weighted_sum = 0.0
    missing_axes: list[str] = []
    contributions: dict[str, dict[str, Any]] = {}
    origin_mix: dict[str, int] = {}

    for axis, w in weights.items():
        reading = readings[axis]
        origin_mix[reading.origin] = origin_mix.get(reading.origin, 0) + 1
        if reading.observed and reading.value is not None:
            oriented = (scale_max - reading.value) if axis in lower_better else reading.value
            observed_w += w
            weighted_sum += oriented * w
            contributions[axis] = {
                "raw_value": _round_val(reading.value, digits),
                "oriented_value": _round_val(oriented, digits),
                "weight": _round_val(w, digits),
                "origin": reading.origin,
                "inverted": axis in lower_better,
            }
        else:
            missing_axes.append(axis)
            contributions[axis] = {
                "raw_value": None,
                "oriented_value": None,
                "weight": _round_val(w, digits),
                "origin": reading.origin,
                "inverted": axis in lower_better,
            }

    coverage_frac = (observed_w / total_w) if total_w > 0.0 else 0.0
    coverage_score = coverage_frac * scale_max
    missing_frac = 1.0 - coverage_frac

    applied_caps: list[dict[str, Any]] = []
    if observed_w <= 0.0:
        raw_composite = None
        adjusted_score = 0.0
        low_b = scale_min
        high_b = scale_max
        band = str(bands["blocked"]) if invariant_blocked else str(bands["sparse"])
    else:
        raw_composite = weighted_sum / observed_w
        tension_penalty = (tension_val / scale_max) * float(params["tension_penalty_weight"]) * scale_max

        fresh_reading = readings.get("freshness")
        if fresh_reading and fresh_reading.observed and fresh_reading.value is not None:
            staleness_frac = (scale_max - fresh_reading.value) / scale_max
        else:
            staleness_frac = 0.0
        staleness_penalty = staleness_frac * float(params["staleness_penalty_weight"]) * scale_max

        adjusted_score = raw_composite - tension_penalty - staleness_penalty

        if independence_val is not None and independence_val < float(params["low_independence_threshold"]):
            ceiling = float(params["low_independence_ceiling"])
            if adjusted_score > ceiling:
                adjusted_score = ceiling
                applied_caps.append(
                    {"cap": "low_independence_ceiling", "ceiling": _round_val(ceiling, digits)}
                )

        ev_reading = readings.get("evidence_coverage")
        if ev_reading and ev_reading.observed and ev_reading.value is not None and ev_reading.value <= 0.0:
            ceiling = float(params["unverified_ceiling"])
            if adjusted_score > ceiling:
                adjusted_score = ceiling
                applied_caps.append(
                    {"cap": "unverified_ceiling", "ceiling": _round_val(ceiling, digits)}
                )

        obj_reading = readings.get("unresolved_objections")
        if (
            obj_reading
            and obj_reading.observed
            and obj_reading.value is not None
            and obj_reading.value >= float(params["high_objection_threshold"])
        ):
            ceiling = float(params["high_objection_ceiling"])
            if adjusted_score > ceiling:
                adjusted_score = ceiling
                applied_caps.append(
                    {"cap": "high_objection_ceiling", "ceiling": _round_val(ceiling, digits)}
                )

        adjusted_score = _clamp(adjusted_score, scale_min, scale_max)

        ind_penalty_frac = (
            (scale_max - independence_val) / scale_max if independence_val is not None else 0.0
        )
        half_width = (
            (missing_frac * float(params["interval_missing_spread"]))
            + ((tension_val / scale_max) * float(params["interval_tension_spread"]))
            + (ind_penalty_frac * float(params["interval_echo_spread"]))
        )
        low_b = _clamp(adjusted_score - half_width, scale_min, scale_max)
        high_b = _clamp(adjusted_score + half_width, scale_min, scale_max)

        if invariant_blocked:
            band = str(bands["blocked"])
        elif tension_observed and tension_val >= float(params["contested_tension_min"]):
            band = str(bands["contested"])
        elif adjusted_score >= float(params["leading_score_min"]):
            band = str(bands["leading"])
        elif adjusted_score >= float(params["caveat_score_min"]):
            band = str(bands["caveat"])
        elif adjusted_score <= float(params["weak_score_max"]):
            band = str(bands["weak"])
        else:
            band = str(bands["moderate"])

    pareto_vec: dict[str, float | None] = {}
    for obj in resolved["pareto_objectives"]:
        axis_name = str(obj["axis"])
        if axis_name == "tension_index" and tension_observed:
            pareto_vec[axis_name] = _round_val(tension_val, digits)
        elif axis_name == "source_independence" and independence_val is not None:
            pareto_vec[axis_name] = _round_val(independence_val, digits)
        elif axis_name in readings and readings[axis_name].observed:
            pareto_vec[axis_name] = _round_val(float(readings[axis_name].value or 0.0), digits)
        else:
            pareto_vec[axis_name] = None

    return {
        "entity_id": entity_id,
        "regime": resolved["regime"],
        "invariant_blocked": invariant_blocked,
        "block_reasons": block_reasons,
        "raw_composite_0_100": _round_val(raw_composite, digits) if raw_composite is not None else None,
        "analog_score_0_100": _round_val(adjusted_score, digits) if raw_composite is not None else None,
        "interval_low": _round_val(low_b, digits),
        "interval_high": _round_val(high_b, digits),
        "coverage_0_100": _round_val(coverage_score, digits),
        "tension_index_0_100": _round_val(tension_val, digits) if tension_observed else None,
        "score_band": band,
        "applied_caps": applied_caps,
        "missing_axes": sorted(missing_axes),
        "origin_mix": origin_mix,
        "pareto_vector": pareto_vec,
        "contributions": contributions,
    }


def _dominates(
    vec_a: Mapping[str, float | None],
    vec_b: Mapping[str, float | None],
    objectives: Sequence[Mapping[str, str]],
) -> bool:
    strictly_better = False
    comparable_count = 0
    for obj in objectives:
        axis = obj["axis"]
        direction = obj["direction"]
        va = vec_a.get(axis)
        vb = vec_b.get(axis)
        if va is None or vb is None:
            continue
        comparable_count += 1
        if direction == "min":
            if va > vb:
                return False
            if va < vb:
                strictly_better = True
        else:
            if va < vb:
                return False
            if va > vb:
                strictly_better = True
    return comparable_count > 0 and strictly_better


def rank_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    regime: str | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Rank candidates with overlapping uncertainty bands and Pareto non-dominated frontier."""
    resolved = resolve_analog_regime(grid=grid, regime=regime)
    objectives = resolved["pareto_objectives"]

    scored: list[dict[str, Any]] = []
    for item in candidates:
        res = score_profile(
            entity_id=str(item["entity_id"]),
            dimensions=dict(item.get("dimensions", {})),
            contention=item.get("contention"),
            hard_invariants=item.get("hard_invariants"),
            regime=resolved["regime"],
            grid=grid,
        )
        scored.append(res)

    scored.sort(
        key=lambda row: (
            1 if row["invariant_blocked"] else 0,
            0 if row["analog_score_0_100"] is not None else 1,
            -(float(row["analog_score_0_100"]) if row["analog_score_0_100"] is not None else -1.0),
            -float(row["interval_low"]),
            row["entity_id"],
        )
    )

    band_group = 0
    prev_row: dict[str, Any] | None = None
    for idx, row in enumerate(scored):
        row["rank"] = idx + 1
        overlaps_prev = False
        if prev_row is None:
            band_group = 1
        elif prev_row["invariant_blocked"] != row["invariant_blocked"]:
            band_group += 1
        elif prev_row["analog_score_0_100"] is None or row["analog_score_0_100"] is None:
            band_group += 1
        elif float(row["interval_high"]) >= float(prev_row["interval_low"]):
            overlaps_prev = True
        else:
            band_group += 1
        row["overlaps_previous"] = overlaps_prev
        row["dominance_band_group"] = band_group
        prev_row = row

    pareto_ids: list[str] = []
    eligible = [r for r in scored if not r["invariant_blocked"]]
    for cand in eligible:
        dominated = any(
            other["entity_id"] != cand["entity_id"]
            and _dominates(other["pareto_vector"], cand["pareto_vector"], objectives)
            for other in eligible
        )
        cand["pareto_optimal"] = not dominated
        if not dominated:
            pareto_ids.append(cand["entity_id"])
    for cand in scored:
        if cand["invariant_blocked"]:
            cand["pareto_optimal"] = False

    return {
        "regime": resolved["regime"],
        "candidate_count": len(scored),
        "invariant_blocked_count": sum(1 for r in scored if r["invariant_blocked"]),
        "pareto_frontier_ids": pareto_ids,
        "ranked": scored,
    }


def evaluate_calibration(
    observations: Sequence[Mapping[str, Any]],
    *,
    regime: str | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Brier score, Brier Skill (0-100), ECE, and sharpness for analog forecasts."""
    resolved = resolve_analog_regime(grid=grid, regime=regime)
    scale = resolved["scale"]
    params = resolved["params"]
    scale_max = float(scale["max"])
    digits = int(scale["rounding_digits"])
    n_bins = int(params["calibration_bins"])
    brier_ref = float(params["baseline_brier_reference"])

    if not observations:
        return {
            "sample_count": 0,
            "brier_score": None,
            "brier_skill_0_100": None,
            "ece_0_100": None,
            "calibration_alignment_0_100": None,
            "sharpness_0_100": None,
        }

    pairs: list[tuple[float, float]] = []
    for obs in observations:
        pred_raw = obs.get("predicted_0_100")
        out_raw = obs.get("outcome")
        if pred_raw is None or out_raw is None:
            continue
        if isinstance(pred_raw, bool) or not isinstance(pred_raw, (int, float)):
            raise AnalogConfigError("Observation 'predicted_0_100' must be numeric.")
        if isinstance(out_raw, bool) or out_raw not in (0, 1, 0.0, 1.0):
            raise AnalogConfigError("Observation 'outcome' must be 0 or 1.")
        pairs.append((_clamp(float(pred_raw), 0.0, scale_max) / scale_max, float(out_raw)))

    if not pairs:
        return {
            "sample_count": 0,
            "brier_score": None,
            "brier_skill_0_100": None,
            "ece_0_100": None,
            "calibration_alignment_0_100": None,
            "sharpness_0_100": None,
        }

    n = len(pairs)
    brier = sum((p - y) * (p - y) for p, y in pairs) / n
    brier_skill = _clamp((1.0 - (brier / brier_ref)) * scale_max, 0.0, scale_max)

    bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    for p, y in pairs:
        idx = min(n_bins - 1, int(p * n_bins))
        bins[idx].append((p, y))

    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_p = sum(p for p, _ in bucket) / len(bucket)
        avg_y = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_p - avg_y)

    ece_100 = ece * scale_max
    cal_align = _clamp(scale_max - ece_100, 0.0, scale_max)
    mean_p = sum(p for p, _ in pairs) / n
    variance_p = sum((p - mean_p) * (p - mean_p) for p, _ in pairs) / n
    max_bernoulli_var = float(scale["harmonic_factor"])
    sharpness = _clamp(math.sqrt(variance_p) * max_bernoulli_var * scale_max, 0.0, scale_max)

    return {
        "sample_count": n,
        "brier_score": _round_val(brier, digits + 1),
        "brier_skill_0_100": _round_val(brier_skill, digits),
        "ece_0_100": _round_val(ece_100, digits),
        "calibration_alignment_0_100": _round_val(cal_align, digits),
        "sharpness_0_100": _round_val(sharpness, digits),
    }


def list_dimension_sets(grid: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the full catalog of declared dimension sets and scale metadata."""
    active_grid = dict(grid) if grid is not None else load_analog_grid()
    sets = active_grid["dimension_sets"]
    return {
        "schema_id": active_grid["schema_id"],
        "scale": dict(active_grid["scale"]),
        "dimension_set_count": len(sets),
        "axis_count_total": sum(len(v["axes"]) for v in sets.values()),
        "regimes": sorted(active_grid["regimes"].keys()),
        "dimension_sets": sets,
    }


def validate_analog_payload(payload: Any) -> dict[str, Any]:
    """Validate JSON object input read from disk for CLI invocations."""
    if not isinstance(payload, dict):
        raise AnalogConfigError("Input JSON payload must be an object.")
    return payload
