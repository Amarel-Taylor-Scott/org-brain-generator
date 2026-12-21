"""Non-linear persistent discovery pool, 6-axis analog assertions, and deterministic security scopes."""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from .delta_sync import compute_jcs_sha256

_DEFAULT_GRID_FILENAME = "non_linear_discovery_pool_grid.json"
_ENV_GRID_KEY = "ORG_BRAIN_DISCOVERY_POOL_GRID_PATH"


def resolve_discovery_pool_grid_path(grid_path: str | Path | None = None) -> Path:
    """Resolve config/non_linear_discovery_pool_grid.json from explicit path, env, repo, or share dir."""
    if grid_path is not None:
        return Path(grid_path)
    env_val = os.environ.get(_ENV_GRID_KEY, "").strip()
    if env_val:
        return Path(env_val)
    repo_candidate = Path(__file__).resolve().parent.parent.parent / "config" / _DEFAULT_GRID_FILENAME
    if repo_candidate.is_file():
        return repo_candidate
    import sys

    share_candidate = Path(sys.prefix) / "share" / "org_brain_generator" / "config" / _DEFAULT_GRID_FILENAME
    if share_candidate.is_file():
        return share_candidate
    raise FileNotFoundError(f"Could not locate {_DEFAULT_GRID_FILENAME}")


def load_discovery_pool_grid(grid_path: str | Path | None = None) -> dict[str, Any]:
    """Load the declarative non-linear discovery pool and 6-axis assertion settings grid."""
    return json.loads(resolve_discovery_pool_grid_path(grid_path).read_text(encoding="utf-8"))


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clamp_analog(value: float, grid: Mapping[str, Any]) -> float:
    limits = grid["limits"]
    lo = float(limits["analog_min"])
    hi = float(limits["analog_max"])
    digits = int(limits["round_digits"])
    if value < lo:
        value = lo
    if value > hi:
        value = hi
    return round(float(value), digits)


def build_multidim_assertion(
    *,
    assertion_id: str,
    subject_id: str,
    predicate: str,
    value: Any,
    observed: bool = True,
    confidence_0_100: float = 0.0,
    source_authority_0_100: float = 0.0,
    freshness_0_100: float = 0.0,
    independent_corroboration_0_100: float = 0.0,
    entity_resolution_0_100: float = 0.0,
    operational_relevance_0_100: float = 0.0,
    relationship_strength_0_100: float = 0.0,
    completeness_0_100: float = 0.0,
    evidence_refs: Sequence[str] | None = None,
    role_qualifier: str = "",
    retention_mode: str = "structured_assertions",
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a 6-axis continuous analog assertion distinguishing unknown from zero."""
    cfg = dict(grid) if grid is not None else load_discovery_pool_grid()
    limits = cfg["limits"]
    states = cfg["epistemic_states"]
    thresholds = cfg["thresholds"]

    valid_modes = {str(m["mode_id"]) for m in cfg["retention_modes"]}
    if retention_mode not in valid_modes:
        raise ValueError(f"Unsupported retention_mode: {retention_mode}")

    aid = str(assertion_id).strip()
    sid = str(subject_id).strip()
    pred = str(predicate).strip()
    if not aid or not sid or not pred:
        raise ValueError("assertion_id, subject_id, and predicate are required")

    if not observed:
        return {
            "assertion_id": aid,
            "subject_id": sid,
            "predicate": pred,
            "value": None,
            "role_qualifier": str(role_qualifier).strip(),
            "retention_mode": retention_mode,
            "epistemic_state": str(states["unknown_unobserved"]),
            "composite_score_0_100": None,
            "uncertainty_interval_0_100": [
                float(limits["unknown_interval_low_0_100"]),
                float(limits["unknown_interval_high_0_100"]),
            ],
            "axes": {
                "confidence_0_100": None,
                "source_authority_0_100": None,
                "freshness_0_100": None,
                "independent_corroboration_0_100": None,
                "entity_resolution_0_100": None,
                "operational_relevance_0_100": None,
            },
            "relationship_strength_0_100": None,
            "completeness_0_100": float(limits["analog_min"]),
            "evidence_refs": [],
        }

    axes = {
        "confidence_0_100": _clamp_analog(confidence_0_100, cfg),
        "source_authority_0_100": _clamp_analog(source_authority_0_100, cfg),
        "freshness_0_100": _clamp_analog(freshness_0_100, cfg),
        "independent_corroboration_0_100": _clamp_analog(independent_corroboration_0_100, cfg),
        "entity_resolution_0_100": _clamp_analog(entity_resolution_0_100, cfg),
        "operational_relevance_0_100": _clamp_analog(operational_relevance_0_100, cfg),
    }
    weighted_sum = 0.0
    total_w = 0.0
    for dim in cfg["assertion_dimensions"]:
        ax = str(dim["axis_id"])
        w = float(dim["weight"])
        weighted_sum += float(axes[ax]) * w
        total_w += w
    composite = _clamp_analog(weighted_sum / total_w if total_w > 0.0 else 0.0, cfg)

    analog_max = float(limits["analog_max"])
    half_div = float(limits["default_half_width_divisor"])
    raw_half = (analog_max - float(axes["independent_corroboration_0_100"])) / half_div
    min_hw = float(limits["min_half_width_0_100"])
    max_hw = float(limits["max_half_width_0_100"])
    half_w = min(max_hw, max(min_hw, raw_half))
    ci_low = _clamp_analog(composite - half_w, cfg)
    ci_high = _clamp_analog(composite + half_w, cfg)

    ep_state = (
        str(states["stale_needs_refresh"])
        if float(axes["freshness_0_100"]) < float(thresholds["stale_freshness_floor_0_100"])
        else str(states["observed_supported"])
    )

    return {
        "assertion_id": aid,
        "subject_id": sid,
        "predicate": pred,
        "value": value,
        "role_qualifier": str(role_qualifier).strip(),
        "retention_mode": retention_mode,
        "epistemic_state": ep_state,
        "composite_score_0_100": composite,
        "uncertainty_interval_0_100": [ci_low, ci_high],
        "axes": axes,
        "relationship_strength_0_100": _clamp_analog(relationship_strength_0_100, cfg),
        "completeness_0_100": _clamp_analog(completeness_0_100, cfg),
        "evidence_refs": [str(r) for r in (evidence_refs or []) if str(r).strip()],
    }


def reconcile_competing_assertions(
    assertions: Sequence[Mapping[str, Any]],
    *,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Preserve competing assertions (never silently overwrite) and emit disambiguation tasks."""
    cfg = dict(grid) if grid is not None else load_discovery_pool_grid()
    states = cfg["epistemic_states"]
    comp_min = float(cfg["thresholds"]["competing_min_strength_0_100"])
    analog_max = float(cfg["limits"]["analog_max"])

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in assertions:
        key = (str(row.get("subject_id") or ""), str(row.get("predicate") or ""))
        grouped.setdefault(key, []).append(dict(row))

    groups_out: list[dict[str, Any]] = []
    disambiguation_triggers: list[dict[str, Any]] = []

    for (subj, pred), items in sorted(grouped.items()):
        observed_items = [
            it for it in items if str(it.get("epistemic_state")) != str(states["unknown_unobserved"])
        ]
        distinct_vals = {
            json.dumps(it.get("value"), sort_keys=True)
            for it in observed_items
            if float(it.get("composite_score_0_100") or 0.0) >= comp_min
        }
        distinct_roles = {str(it.get("role_qualifier") or "").strip() for it in observed_items if str(it.get("role_qualifier") or "").strip()}
        is_contested = len(distinct_vals) > 1 and len(distinct_roles) < len(distinct_vals)

        preserved: list[dict[str, Any]] = []
        for it in items:
            copy_it = dict(it)
            if is_contested and str(copy_it.get("epistemic_state")) != str(states["unknown_unobserved"]):
                copy_it["epistemic_state"] = str(states["contested_competing"])
            preserved.append(copy_it)

        preserved.sort(
            key=lambda x: (
                0 if x.get("composite_score_0_100") is not None else 1,
                -float(x.get("composite_score_0_100") or 0.0),
                str(x.get("assertion_id") or ""),
            )
        )
        contention_0_100 = (
            _clamp_analog(float(preserved[1].get("composite_score_0_100") or 0.0), cfg)
            if is_contested and len(preserved) > 1
            else float(cfg["limits"]["analog_min"])
        )
        groups_out.append(
            {
                "subject_id": subj,
                "predicate": pred,
                "preserved_count": len(preserved),
                "distinct_observed_values": len(distinct_vals),
                "competing_preserved": is_contested,
                "contention_0_100": contention_0_100,
                "assertions": preserved,
            }
        )
        if is_contested:
            disambiguation_triggers.append(
                {
                    "signal_tag": "competing_location_records",
                    "subject_id": subj,
                    "predicate": pred,
                    "contention_0_100": contention_0_100,
                    "epistemic_gap_0_100": _clamp_analog(analog_max - contention_0_100, cfg),
                }
            )

    receipt: dict[str, Any] = {
        "schema_id": str(cfg["assertion_receipt_schema_id"]),
        "recorded_at_utc": _utc_now_iso(),
        "total_assertions_preserved": sum(g["preserved_count"] for g in groups_out),
        "contested_group_count": sum(1 for g in groups_out if g["competing_preserved"]),
        "groups": groups_out,
        "disambiguation_triggers": disambiguation_triggers,
    }
    receipt["assertion_graph_sha256"] = compute_jcs_sha256(receipt)
    return receipt


def score_discovery_priority(
    *,
    business_value_0_100: float,
    info_gain_0_100: float,
    resolution_prob_0_100: float,
    urgency_0_100: float,
    execution_cost: float,
    grid: Mapping[str, Any] | None = None,
) -> float:
    """Compute P(q) = (V(q) * I(q) * R(q) * U(q)) / (C(q) + eps) normalized to readable priority score."""
    cfg = dict(grid) if grid is not None else load_discovery_pool_grid()
    limits = cfg["limits"]
    scale = float(limits["analog_max"])
    eps = float(limits["priority_epsilon"])
    digits = int(limits["round_digits"])

    v = _clamp_analog(business_value_0_100, cfg) / scale
    i = _clamp_analog(info_gain_0_100, cfg) / scale
    r = _clamp_analog(resolution_prob_0_100, cfg) / scale
    u = _clamp_analog(urgency_0_100, cfg) / scale
    c = max(0.0, float(execution_cost))
    raw = ((v * i * r * u) / (c + eps)) * scale
    return round(raw, digits)


def plan_non_linear_discovery_pool(
    *,
    entity_id: str,
    representation_tier: str = "public_data_twin",
    observed_signals: Sequence[Mapping[str, Any]] | None = None,
    candidate_tasks: Sequence[Mapping[str, Any]] | None = None,
    authorized_scopes: Sequence[str] | None = None,
    retention_mode: str = "structured_assertions",
    batch_size: int | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate and rank a non-linear concurrent discovery pool with deterministic security scopes."""
    cfg = dict(grid) if grid is not None else load_discovery_pool_grid()
    limits = cfg["limits"]
    if representation_tier not in set(cfg["representation_tiers"]):
        raise ValueError(f"Unsupported representation_tier: {representation_tier}")
    valid_modes = {str(m["mode_id"]) for m in cfg["retention_modes"]}
    if retention_mode not in valid_modes:
        raise ValueError(f"Unsupported retention_mode: {retention_mode}")

    eid = str(entity_id).strip()
    if not eid:
        raise ValueError("entity_id is required")

    granted = {str(s).strip() for s in (authorized_scopes or ["public_read_only", "metadata_index_read"])}
    min_trig = float(cfg["thresholds"]["recursive_trigger_min_confidence_0_100"])

    # Index active signals above recursive trigger floor
    active_tags: dict[str, float] = {}
    for sig in observed_signals or []:
        tag = str(sig.get("signal_tag") or "").strip()
        conf = float(sig.get("confidence_0_100") or 0.0)
        if tag and conf >= min_trig and conf > active_tags.get(tag, 0.0):
            active_tags[tag] = conf

    pool: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # 1. Recursively spawned tasks from observed signals (non-linear, zero fixed stage order!)
    for rule in cfg["recursive_trigger_rules"]:
        stag = str(rule["signal_tag"])
        if stag not in active_tags:
            continue
        tid = f"rec::{eid}::{rule['rule_id']}"
        seen_ids.add(tid)
        req_scope = str(rule["required_scope"])
        authorized = req_scope in granted
        prio = score_discovery_priority(
            business_value_0_100=float(rule["business_value_0_100"]),
            info_gain_0_100=float(rule["info_gain_0_100"]),
            resolution_prob_0_100=float(rule["resolution_prob_0_100"]),
            urgency_0_100=float(rule["urgency_0_100"]),
            execution_cost=float(rule["execution_cost"]),
            grid=cfg,
        )
        pool.append(
            {
                "task_id": tid,
                "source": "recursive_signal_spawn",
                "trigger_signal_tag": stag,
                "trigger_confidence_0_100": _clamp_analog(active_tags[stag], cfg),
                "question_family": str(rule["spawns_family"]),
                "title": str(rule["task_title"]),
                "priority_score": prio,
                "business_value_0_100": float(rule["business_value_0_100"]),
                "info_gain_0_100": float(rule["info_gain_0_100"]),
                "resolution_prob_0_100": float(rule["resolution_prob_0_100"]),
                "urgency_0_100": float(rule["urgency_0_100"]),
                "execution_cost": float(rule["execution_cost"]),
                "execution_mechanisms": list(rule["execution_mechanisms"]),
                "required_scope": req_scope,
                "authorization_allowed": authorized,
                "ledger_status": "queued_executable" if authorized else "blocked_requires_authorization",
            }
        )

    # 2. Caller-supplied candidate tasks merged into the exact same concurrent pool
    for idx, raw_t in enumerate(candidate_tasks or []):
        tid = str(raw_t.get("task_id") or f"cand::{eid}::{idx}").strip()
        if tid in seen_ids:
            continue
        seen_ids.add(tid)
        req_scope = str(raw_t.get("required_scope") or "public_read_only").strip()
        authorized = req_scope in granted
        bv = float(raw_t.get("business_value_0_100") or cfg["thresholds"]["default_urgency_0_100"])
        ig = float(raw_t.get("info_gain_0_100") or cfg["thresholds"]["default_urgency_0_100"])
        rp = float(raw_t.get("resolution_prob_0_100") or cfg["default_usable_confidence_0_100"])
        ug = float(raw_t.get("urgency_0_100") or cfg["thresholds"]["default_urgency_0_100"])
        ec = float(raw_t.get("execution_cost") or 1.0)
        prio = score_discovery_priority(
            business_value_0_100=bv,
            info_gain_0_100=ig,
            resolution_prob_0_100=rp,
            urgency_0_100=ug,
            execution_cost=ec,
            grid=cfg,
        )
        pool.append(
            {
                "task_id": tid,
                "source": "candidate_pool_entry",
                "trigger_signal_tag": str(raw_t.get("trigger_signal_tag") or ""),
                "question_family": str(raw_t.get("question_family") or "knowledge_gap_discovery"),
                "title": str(raw_t.get("title") or tid),
                "priority_score": prio,
                "business_value_0_100": _clamp_analog(bv, cfg),
                "info_gain_0_100": _clamp_analog(ig, cfg),
                "resolution_prob_0_100": _clamp_analog(rp, cfg),
                "urgency_0_100": _clamp_analog(ug, cfg),
                "execution_cost": ec,
                "execution_mechanisms": list(raw_t.get("execution_mechanisms") or ["hybrid_dual_loop"]),
                "required_scope": req_scope,
                "authorization_allowed": authorized,
                "ledger_status": "queued_executable" if authorized else "blocked_requires_authorization",
            }
        )

    max_pool = int(limits["max_pool_tasks"])
    pool.sort(
        key=lambda t: (
            0 if bool(t["authorization_allowed"]) else 1,
            -float(t["priority_score"]),
            str(t["task_id"]),
        )
    )
    pool = pool[:max_pool]

    limit_n = int(batch_size if batch_size is not None else limits["default_batch_size"])
    max_b = int(limits["max_batch_size"])
    if limit_n < 1:
        limit_n = 1
    if limit_n > max_b:
        limit_n = max_b

    executable = [t for t in pool if bool(t["authorization_allowed"])]
    blocked = [t for t in pool if not bool(t["authorization_allowed"])]
    next_batch = executable[:limit_n]

    receipt: dict[str, Any] = {
        "schema_id": str(cfg["pool_receipt_schema_id"]),
        "planned_at_utc": _utc_now_iso(),
        "entity_id": eid,
        "representation_tier": representation_tier,
        "retention_mode": retention_mode,
        "authorized_scopes": sorted(granted),
        "question_families_count": len(cfg["question_families_12"]),
        "total_pool_tasks": len(pool),
        "executable_count": len(executable),
        "blocked_authorization_count": len(blocked),
        "next_concurrent_batch": next_batch,
        "blocked_tasks": blocked,
        "all_pool_tasks": pool,
    }
    receipt["pool_sha256"] = compute_jcs_sha256(receipt)
    return receipt


def compute_brier_and_ece(
    predictions: Sequence[Mapping[str, Any]],
    *,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Brier score and Expected Calibration Error (ECE) over 0-100 confidence predictions."""
    cfg = dict(grid) if grid is not None else load_discovery_pool_grid()
    limits = cfg["limits"]
    divisor = float(limits["brier_scale_divisor"])
    bins_n = int(limits["ece_bin_count"])
    digits = int(limits["round_digits"])

    rows = list(predictions or [])
    if not rows:
        return {"count": 0, "brier_score": None, "ece": None}

    brier_sum = 0.0
    bin_counts = [0] * bins_n
    bin_conf = [0.0] * bins_n
    bin_acc = [0.0] * bins_n

    for row in rows:
        prob = _clamp_analog(float(row["confidence_0_100"]), cfg) / divisor
        outcome = 1.0 if bool(row["correct"]) else 0.0
        diff = prob - outcome
        brier_sum += diff * diff
        b_idx = int(prob * bins_n)
        if b_idx >= bins_n:
            b_idx = bins_n - 1
        bin_counts[b_idx] += 1
        bin_conf[b_idx] += prob
        bin_acc[b_idx] += outcome

    n = float(len(rows))
    ece = 0.0
    for idx in range(bins_n):
        cnt = bin_counts[idx]
        if cnt > 0:
            avg_c = bin_conf[idx] / float(cnt)
            avg_a = bin_acc[idx] / float(cnt)
            ece += (float(cnt) / n) * abs(avg_c - avg_a)

    return {
        "count": len(rows),
        "brier_score": round(brier_sum / n, digits + digits),
        "ece": round(ece, digits + digits),
    }
