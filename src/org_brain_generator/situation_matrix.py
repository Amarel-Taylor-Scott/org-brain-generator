"""Pure-stdlib combinatorial situation, role-personality, stack, and business-fit prioritizer.

Generates thousands of stratified organizational situations with paired explicit and implicit
0-100 analog questions across job positions, working-style archetypes, technology stacks,
and org profiles. Supports analog context diffs, personality friction detection, SQLite FTS5
catalog export, and business-fit prioritization with honest measured-vs-modeled origin labels.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from pathlib import Path
from typing import Any, Mapping, Sequence

from .analog_epistemic import AnalogConfigError, _clamp, _round_val
from .analog_tagging import _load_json_object, _resolve_config_file

_AXES_FILE = "situation_matrix_axes.json"
_GRID_FILE = "situation_matrix_grid.json"
_AXES_ENV = "ORG_BRAIN_SITUATION_AXES_PATH"
_GRID_ENV = "ORG_BRAIN_SITUATION_GRID_PATH"


def load_situation_axes(path: str | Path | None = None) -> dict[str, Any]:
    """Load declarative roles, personalities, tech stacks, situations, and org profiles."""
    return _load_json_object(
        _resolve_config_file(_AXES_FILE, _AXES_ENV, path),
        ("schema_id", "roles", "personalities", "tech_stacks", "situations", "org_profiles"),
    )


def load_situation_grid(path: str | Path | None = None) -> dict[str, Any]:
    """Load declarative scoring and generation parameters for the situation matrix."""
    return _load_json_object(
        _resolve_config_file(_GRID_FILE, _GRID_ENV, path),
        ("schema_id", "scale", "generation_defaults", "scoring_weights", "comparison"),
    )


def describe_matrix_universe(axes: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Report axis cardinalities and full combinatorial context universe size."""
    data = dict(axes) if axes is not None else load_situation_axes()
    n_roles = len(data["roles"])
    n_pers = len(data["personalities"])
    n_stacks = len(data["tech_stacks"])
    n_sits = len(data["situations"])
    n_orgs = len(data["org_profiles"])
    universe = n_roles * n_pers * n_stacks * n_sits * n_orgs
    return {
        "schema_id": str(data["schema_id"]),
        "roles_count": n_roles,
        "personalities_count": n_pers,
        "tech_stacks_count": n_stacks,
        "situations_count": n_sits,
        "org_profiles_count": n_orgs,
        "role_personality_personas": n_roles * n_pers,
        "stack_situation_org_contexts": n_stacks * n_sits * n_orgs,
        "total_theoretical_contexts": universe,
    }


def _personality_distance_0_100(
    pers_a: Mapping[str, Any],
    pers_b: Mapping[str, Any],
    vector_keys: Sequence[str],
    scale_max: float,
) -> float:
    if not vector_keys:
        return 0.0
    va = pers_a["vector"]
    vb = pers_b["vector"]
    sq_sum = 0.0
    for key in vector_keys:
        diff = float(va.get(key, 0.0)) - float(vb.get(key, 0.0))
        sq_sum += diff * diff
    max_sq = float(len(vector_keys)) * scale_max * scale_max
    if max_sq <= 0.0:
        return 0.0
    return _clamp((math.sqrt(sq_sum) / math.sqrt(max_sq)) * scale_max, 0.0, scale_max)


def _persona_stack_friction(
    role: Mapping[str, Any],
    personality: Mapping[str, Any],
    stack: Mapping[str, Any],
    weights: Mapping[str, Any],
    scale_max: float,
) -> float:
    vec = personality["vector"]
    speed_norm = float(vec["speed"]) / scale_max
    rigor_norm = float(vec["rigor"]) / scale_max
    caution_norm = float(vec["risk_caution"]) / scale_max
    complexity = float(stack["complexity_0_100"])
    coupling = float(stack["coupling_risk_0_100"])
    role_risk = float(role["base_risk_0_100"])

    # Speed bias against high coupling creates sharp hidden friction; low rigor compounds it.
    speed_vs_coupling = speed_norm * (coupling / scale_max) * scale_max
    rigor_gap = (1.0 - rigor_norm) * (complexity / scale_max) * scale_max
    caution_relief = caution_norm * (role_risk / scale_max) * scale_max
    blended = (
        (float(weights["coupling_risk_weight"]) * speed_vs_coupling)
        + (float(weights["complexity_weight"]) * rigor_gap)
        + (float(weights["role_risk_weight"]) * abs(role_risk - caution_relief))
    )
    denom = (
        float(weights["coupling_risk_weight"])
        + float(weights["complexity_weight"])
        + float(weights["role_risk_weight"])
    )
    return _clamp(blended / denom if denom > 0.0 else 0.0, 0.0, scale_max)


def _stable_id(prefix: str, key: str, digest_bytes: int) -> str:
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=digest_bytes).hexdigest()
    return f"{prefix}_{digest}"


def _build_situation_record(
    *,
    role: Mapping[str, Any],
    personality: Mapping[str, Any],
    stack: Mapping[str, Any],
    situation: Mapping[str, Any],
    org: Mapping[str, Any],
    weights: Mapping[str, Any],
    scale_max: float,
    digits: int,
    digest_bytes: int,
) -> dict[str, Any]:
    raw_key = f"{org['id']}|{situation['id']}|{stack['id']}|{role['id']}|{personality['id']}"
    sit_uid = _stable_id("ctx", raw_key, digest_bytes)
    friction = _persona_stack_friction(role, personality, stack, weights, scale_max)
    sit_sev = float(situation["severity_0_100"])
    stack_coup = float(stack["coupling_risk_0_100"])
    stack_comp = float(stack["complexity_0_100"])
    role_risk = float(role["base_risk_0_100"])

    risk_base = (
        (float(weights["severity_weight"]) * sit_sev)
        + (float(weights["coupling_risk_weight"]) * stack_coup)
        + (float(weights["complexity_weight"]) * stack_comp)
        + (float(weights["personality_friction_weight"]) * friction)
        + (float(weights["role_risk_weight"]) * role_risk)
    )
    risk_score = _clamp(risk_base, 0.0, scale_max)
    stack_risk_hint = ", ".join(stack["risk_axes"])
    stack_strength_hint = ", ".join(stack["strength_axes"])
    role_focus_hint = ", ".join(role["focus_axes"])
    high_friction = friction >= float(weights["friction_high_threshold"])
    implicit_priority = _clamp(
        risk_score + (float(weights["implicit_bonus_when_friction_high"]) if high_friction else 0.0),
        0.0,
        scale_max,
    )

    explicit_q = {
        "question_id": f"{sit_uid}_exp",
        "context_id": sit_uid,
        "question_mode": "explicit",
        "prompt": (
            f"[{role['id']} / {personality['label']} on {stack['id']} in {org['id']}] "
            f"{situation['explicit_stem']} (Stack risks: {stack_risk_hint}; focus axes: {role_focus_hint})."
        ),
        "primary_dimensions": list(dict.fromkeys(list(situation["dimensions"]) + list(role["focus_axes"]))),
        "priority_0_100": _round_val(risk_score, digits),
        "origin": "modeled",
    }
    implicit_q = {
        "question_id": f"{sit_uid}_imp",
        "context_id": sit_uid,
        "question_mode": "implicit",
        "prompt": (
            f"[Implicit blind spot for {role['id']} with {personality['label']} style on {stack['id']}] "
            f"{situation['implicit_stem']} Also check: {personality['implicit_probe']} "
            f"(Role bias: {role['implicit_bias']}; stack strengths that may mask risk: {stack_strength_hint})."
        ),
        "primary_dimensions": list(dict.fromkeys(list(situation["dimensions"]) + ["abstention_honesty", "tension_index"])),
        "priority_0_100": _round_val(implicit_priority, digits),
        "origin": "modeled",
    }
    return {
        "context_id": sit_uid,
        "org_profile_id": str(org["id"]),
        "situation_id": str(situation["id"]),
        "situation_label": str(situation["label"]),
        "stack_id": str(stack["id"]),
        "role_id": str(role["id"]),
        "role_tier": str(role["tier"]),
        "personality_id": str(personality["id"]),
        "risk_score_0_100": _round_val(risk_score, digits),
        "personality_friction_0_100": _round_val(friction, digits),
        "implicit_bonus_active": high_friction,
        "severity_0_100": _round_val(sit_sev, digits),
        "coupling_risk_0_100": _round_val(stack_coup, digits),
        "complexity_0_100": _round_val(stack_comp, digits),
        "questions": [explicit_q, implicit_q],
    }


def generate_situation_catalog(
    *,
    target_situations: int | None = None,
    axes: Mapping[str, Any] | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a stratified deterministic catalog covering every role, personality, stack, situation, and org."""
    ax = dict(axes) if axes is not None else load_situation_axes()
    gr = dict(grid) if grid is not None else load_situation_grid()
    defaults = gr["generation_defaults"]
    scale_max = float(gr["scale"]["max"])
    digits = int(gr["scale"]["rounding_digits"])
    weights = gr["scoring_weights"]

    target = int(target_situations) if target_situations is not None else int(defaults["default_target_situations"])
    max_target = int(defaults["max_target_situations"])
    if target <= 0 or target > max_target:
        raise AnalogConfigError(f"target_situations must be between 1 and {max_target}.")

    roles = list(ax["roles"])
    pers = list(ax["personalities"])
    stacks = list(ax["tech_stacks"])
    sits = list(ax["situations"])
    orgs = list(ax["org_profiles"])
    n_r, n_p, n_st, n_si, n_o = len(roles), len(pers), len(stacks), len(sits), len(orgs)

    seen_keys: set[tuple[int, int, int, int, int]] = set()
    records: list[dict[str, Any]] = []
    idx = 0
    # Use coprime-offset deterministic traversal so every axis cycles evenly with zero dupes.
    while len(records) < target:
        ir = idx % n_r
        ip = (idx + (idx // n_r)) % n_p
        ist = (idx + (idx // n_p)) % n_st
        isi = (idx + (idx // n_st)) % n_si
        io = (idx + (idx // n_si)) % n_o
        combo = (ir, ip, ist, isi, io)
        idx += 1
        if combo in seen_keys:
            ir = (ir + idx) % n_r
            ip = (ip + (idx // n_r) + 1) % n_p
            ist = (ist + (idx // n_p) + 1) % n_st
            isi = (isi + (idx // n_st) + 1) % n_si
            io = (io + (idx // n_si) + 1) % n_o
            combo = (ir, ip, ist, isi, io)
            if combo in seen_keys:
                continue
        seen_keys.add(combo)
        records.append(
            _build_situation_record(
                role=roles[ir],
                personality=pers[ip],
                stack=stacks[ist],
                situation=sits[isi],
                org=orgs[io],
                weights=weights,
                scale_max=scale_max,
                digits=digits,
                digest_bytes=int(defaults["id_digest_bytes"]),
            )
        )

    coverage = {
        "roles_covered": len({r["role_id"] for r in records}),
        "personalities_covered": len({r["personality_id"] for r in records}),
        "stacks_covered": len({r["stack_id"] for r in records}),
        "situations_covered": len({r["situation_id"] for r in records}),
        "org_profiles_covered": len({r["org_profile_id"] for r in records}),
    }
    return {
        "schema_id": "universal.situation_catalog.v1",
        "origin_note": "All generated risk and priority scores are modeled priors until paired with measured outcome feedback.",
        "situation_count": len(records),
        "question_count": sum(len(r["questions"]) for r in records),
        "explicit_question_count": len(records),
        "implicit_question_count": len(records),
        "coverage": coverage,
        "records": records,
    }


def export_catalog_sqlite(
    catalog: Mapping[str, Any],
    sqlite_path: str | Path,
) -> dict[str, Any]:
    """Export generated situations and explicit/implicit questions into a searchable SQLite FTS5 DB."""
    target = Path(sqlite_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    conn = sqlite3.connect(str(target))
    try:
        conn.execute(
            """
            CREATE TABLE contexts (
                context_id TEXT PRIMARY KEY,
                org_profile_id TEXT,
                situation_id TEXT,
                stack_id TEXT,
                role_id TEXT,
                role_tier TEXT,
                personality_id TEXT,
                risk_score_0_100 REAL,
                personality_friction_0_100 REAL,
                implicit_bonus_active INTEGER
            )
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE questions_fts USING fts5(
                question_id,
                context_id,
                question_mode,
                org_profile_id,
                stack_id,
                role_id,
                personality_id,
                situation_id,
                prompt
            )
            """
        )
        ctx_rows = []
        q_rows = []
        for rec in catalog["records"]:
            ctx_rows.append(
                (
                    rec["context_id"],
                    rec["org_profile_id"],
                    rec["situation_id"],
                    rec["stack_id"],
                    rec["role_id"],
                    rec["role_tier"],
                    rec["personality_id"],
                    float(rec["risk_score_0_100"]),
                    float(rec["personality_friction_0_100"]),
                    1 if rec["implicit_bonus_active"] else 0,
                )
            )
            for q in rec["questions"]:
                q_rows.append(
                    (
                        q["question_id"],
                        rec["context_id"],
                        q["question_mode"],
                        rec["org_profile_id"],
                        rec["stack_id"],
                        rec["role_id"],
                        rec["personality_id"],
                        rec["situation_id"],
                        q["prompt"],
                    )
                )
        conn.executemany("INSERT INTO contexts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", ctx_rows)
        conn.executemany("INSERT INTO questions_fts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", q_rows)
        conn.commit()
    finally:
        conn.close()
    return {
        "sqlite_path": str(target),
        "bytes": target.stat().st_size,
        "contexts_indexed": len(ctx_rows),
        "questions_indexed": len(q_rows),
    }


def _lookup(items: Sequence[Mapping[str, Any]], item_id: str, label: str) -> Mapping[str, Any]:
    for entry in items:
        if str(entry["id"]) == item_id:
            return entry
    raise AnalogConfigError(f"Unknown {label} '{item_id}'.")


def compare_contexts(
    ctx_a: Mapping[str, Any],
    ctx_b: Mapping[str, Any],
    *,
    axes: Mapping[str, Any] | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare two role/personality/stack/situation/org contexts with analog deltas and friction."""
    ax = dict(axes) if axes is not None else load_situation_axes()
    gr = dict(grid) if grid is not None else load_situation_grid()
    scale_max = float(gr["scale"]["max"])
    digits = int(gr["scale"]["rounding_digits"])
    weights = gr["scoring_weights"]
    cmp_cfg = gr["comparison"]
    digest_bytes = int(gr["generation_defaults"]["id_digest_bytes"])

    def _hydrate(raw: Mapping[str, Any]) -> dict[str, Any]:
        role = _lookup(ax["roles"], str(raw["role_id"]), "role_id")
        pers = _lookup(ax["personalities"], str(raw["personality_id"]), "personality_id")
        stack = _lookup(ax["tech_stacks"], str(raw["stack_id"]), "stack_id")
        sit = _lookup(ax["situations"], str(raw["situation_id"]), "situation_id")
        org = _lookup(ax["org_profiles"], str(raw["org_profile_id"]), "org_profile_id")
        rec = _build_situation_record(
            role=role,
            personality=pers,
            stack=stack,
            situation=sit,
            org=org,
            weights=weights,
            scale_max=scale_max,
            digits=digits,
            digest_bytes=digest_bytes,
        )
        return {"role": role, "pers": pers, "stack": stack, "sit": sit, "org": org, "rec": rec}

    ha = _hydrate(ctx_a)
    hb = _hydrate(ctx_b)
    p_dist = _personality_distance_0_100(ha["pers"], hb["pers"], cmp_cfg["vector_keys"], scale_max)
    risk_delta = float(ha["rec"]["risk_score_0_100"]) - float(hb["rec"]["risk_score_0_100"])
    coupling_delta = float(ha["stack"]["coupling_risk_0_100"]) - float(hb["stack"]["coupling_risk_0_100"])
    complexity_delta = float(ha["stack"]["complexity_0_100"]) - float(hb["stack"]["complexity_0_100"])
    focus_a = set(ha["role"]["focus_axes"]) | set(ha["sit"]["dimensions"])
    focus_b = set(hb["role"]["focus_axes"]) | set(hb["sit"]["dimensions"])
    union_len = len(focus_a | focus_b)
    shared_axes = sorted(focus_a & focus_b)
    overlap_score = (len(shared_axes) / union_len) * scale_max if union_len > 0 else 0.0

    unique_implicit_a = [
        ha["pers"]["implicit_probe"],
        f"Check stack risk unique to {ha['stack']['id']}: {', '.join(ha['stack']['risk_axes'])}.",
    ]
    unique_implicit_b = [
        hb["pers"]["implicit_probe"],
        f"Check stack risk unique to {hb['stack']['id']}: {', '.join(hb['stack']['risk_axes'])}.",
    ]

    friction_alert = p_dist >= float(cmp_cfg["friction_pair_min"])
    return {
        "context_a_id": ha["rec"]["context_id"],
        "context_b_id": hb["rec"]["context_id"],
        "personality_divergence_0_100": _round_val(p_dist, digits),
        "friction_alert": friction_alert,
        "risk_delta_a_minus_b": _round_val(risk_delta, digits),
        "coupling_delta_a_minus_b": _round_val(coupling_delta, digits),
        "complexity_delta_a_minus_b": _round_val(complexity_delta, digits),
        "shared_dimension_overlap_0_100": _round_val(overlap_score, digits),
        "shared_axes": shared_axes,
        "only_in_a_axes": sorted(focus_a - focus_b),
        "only_in_b_axes": sorted(focus_b - focus_a),
        "unique_implicit_questions_a": unique_implicit_a,
        "unique_implicit_questions_b": unique_implicit_b,
        "risk_band_a": _risk_band(float(ha["rec"]["risk_score_0_100"]), weights),
        "risk_band_b": _risk_band(float(hb["rec"]["risk_score_0_100"]), weights),
    }


def _risk_band(score: float, weights: Mapping[str, Any]) -> str:
    if score >= float(weights["band_critical_min"]):
        return "critical_priority"
    if score >= float(weights["band_high_min"]):
        return "high_priority"
    if score >= float(weights["band_moderate_min"]):
        return "moderate_priority"
    return "monitor_baseline"


def prioritize_for_business(
    business_profile: Mapping[str, Any],
    *,
    outcome_feedback: Sequence[Mapping[str, Any]] | None = None,
    top_k: int | None = None,
    axes: Mapping[str, Any] | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Rank situations, explicit+implicit questions, and role-personality clashes for one business."""
    ax = dict(axes) if axes is not None else load_situation_axes()
    gr = dict(grid) if grid is not None else load_situation_grid()
    scale_max = float(gr["scale"]["max"])
    digits = int(gr["scale"]["rounding_digits"])
    weights = gr["scoring_weights"]
    cmp_cfg = gr["comparison"]
    k = int(top_k) if top_k is not None else int(gr["generation_defaults"]["default_top_k_prioritized"])

    org_id = str(business_profile["org_profile_id"])
    org = _lookup(ax["org_profiles"], org_id, "org_profile_id")
    stack_ids = list(business_profile.get("stack_ids") or org["preferred_stacks"])
    role_ids = list(business_profile.get("active_roles") or org["key_roles"])
    pers_ids = list(business_profile.get("personality_mix") or [p["id"] for p in ax["personalities"]])
    compliance_p = _clamp(float(business_profile.get("compliance_pressure_0_100", org["risk_weight"])), 0.0, scale_max)
    speed_p = _clamp(float(business_profile.get("speed_pressure_0_100", org["speed_weight"])), 0.0, scale_max)
    cost_p = _clamp(float(business_profile.get("cost_sensitivity_0_100", org["cost_weight"])), 0.0, scale_max)

    feedback_map: dict[str, list[float]] = {}
    for fb in outcome_feedback or []:
        sid = str(fb.get("situation_id", ""))
        helped = fb.get("helped_0_100")
        if sid and isinstance(helped, (int, float)) and not isinstance(helped, bool):
            feedback_map.setdefault(sid, []).append(_clamp(float(helped), 0.0, scale_max))

    stacks = [_lookup(ax["tech_stacks"], sid, "stack_id") for sid in stack_ids]
    roles = [_lookup(ax["roles"], rid, "role_id") for rid in role_ids]
    personalities = [_lookup(ax["personalities"], pid, "personality_id") for pid in pers_ids]
    org_sit_set = set(org["key_situations"]) | set(business_profile.get("active_situations", []))
    org_stack_set = set(org["preferred_stacks"])
    org_role_set = set(org["key_roles"])

    scored_contexts: list[dict[str, Any]] = []
    for sit in ax["situations"]:
        # Select highest-risk stack and role pairing for each situation so ranking surfaces real exposure.
        best_entry: dict[str, Any] | None = None
        for stack in stacks:
            for role in roles:
                for pers in personalities:
                    rec = _build_situation_record(
                        role=role,
                        personality=pers,
                        stack=stack,
                        situation=sit,
                        org=org,
                        weights=weights,
                        scale_max=scale_max,
                        digits=digits,
                        digest_bytes=int(gr["generation_defaults"]["id_digest_bytes"]),
                    )
                    base_score = float(rec["risk_score_0_100"])
                    w_base = float(weights["base_risk_fit_weight"])
                    w_sit = float(weights["org_situation_match_boost"])
                    w_stk = float(weights["org_stack_match_boost"])
                    w_rol = float(weights["org_role_match_boost"])
                    w_prs = float(weights["pressure_fit_weight"])
                    sit_fit = scale_max if sit["id"] in org_sit_set else float(weights["unmatched_situation_floor"])
                    stk_fit = scale_max if stack["id"] in org_stack_set else float(weights["unmatched_stack_floor"])
                    rol_fit = scale_max if role["id"] in org_role_set else float(weights["unmatched_role_floor"])
                    wc = float(weights["compliance_pressure_boost"])
                    ws = float(weights["speed_pressure_boost"])
                    wk = float(weights["cost_sensitivity_boost"])
                    p_num = (
                        (compliance_p * (float(sit["severity_0_100"]) / scale_max) * wc)
                        + (speed_p * (float(rec["personality_friction_0_100"]) / scale_max) * ws)
                        + (cost_p * (float(stack["complexity_0_100"]) / scale_max) * wk)
                    )
                    p_den = wc + ws + wk
                    pressure_term = (p_num / p_den) if p_den > 0.0 else 0.0
                    total_w = w_base + w_sit + w_stk + w_rol + w_prs
                    fit_modeled = _clamp(
                        (
                            (base_score * w_base)
                            + (sit_fit * w_sit)
                            + (stk_fit * w_stk)
                            + (rol_fit * w_rol)
                            + (pressure_term * w_prs)
                        )
                        / total_w
                        if total_w > 0.0
                        else base_score,
                        0.0,
                        scale_max,
                    )
                    fb_vals = feedback_map.get(str(sit["id"]), [])
                    if fb_vals:
                        fb_mean = sum(fb_vals) / len(fb_vals)
                        blend = float(weights["outcome_feedback_blend"])
                        final_fit = _clamp(((1.0 - blend) * fit_modeled) + (blend * fb_mean), 0.0, scale_max)
                        origin = "measured_blended"
                        half_w = float(weights["measured_feedback_interval_spread"])
                    else:
                        final_fit = fit_modeled
                        origin = "modeled"
                        half_w = float(weights["missing_feedback_interval_spread"])
                    candidate = {
                        "situation_id": rec["situation_id"],
                        "situation_label": rec["situation_label"],
                        "stack_id": rec["stack_id"],
                        "role_id": rec["role_id"],
                        "personality_id": rec["personality_id"],
                        "business_fit_0_100": _round_val(final_fit, digits),
                        "interval_low": _round_val(_clamp(final_fit - half_w, 0.0, scale_max), digits),
                        "interval_high": _round_val(_clamp(final_fit + half_w, 0.0, scale_max), digits),
                        "priority_band": _risk_band(final_fit, weights),
                        "personality_friction_0_100": rec["personality_friction_0_100"],
                        "origin": origin,
                        "measured_feedback_count": len(fb_vals),
                        "explicit_question": rec["questions"][0],
                        "implicit_question": rec["questions"][1],
                    }
                    if best_entry is None or candidate["business_fit_0_100"] > best_entry["business_fit_0_100"]:
                        best_entry = candidate
        if best_entry is not None:
            scored_contexts.append(best_entry)

    scored_contexts.sort(
        key=lambda row: (-float(row["business_fit_0_100"]), row["situation_id"])
    )

    friction_pairs: list[dict[str, Any]] = []
    for i in range(len(personalities)):
        for j in range(i + 1, len(personalities)):
            dist = _personality_distance_0_100(
                personalities[i], personalities[j], cmp_cfg["vector_keys"], scale_max
            )
            if dist >= float(cmp_cfg["friction_pair_min"]):
                friction_pairs.append(
                    {
                        "personality_a": str(personalities[i]["id"]),
                        "personality_b": str(personalities[j]["id"]),
                        "divergence_0_100": _round_val(dist, digits),
                        "probe_a": str(personalities[i]["implicit_probe"]),
                        "probe_b": str(personalities[j]["implicit_probe"]),
                    }
                )
    friction_pairs.sort(key=lambda x: (-float(x["divergence_0_100"]), x["personality_a"], x["personality_b"]))

    return {
        "schema_id": "universal.business_situation_priority.v1",
        "org_profile_id": org_id,
        "stack_ids": stack_ids,
        "active_roles": role_ids,
        "personality_mix_count": len(personalities),
        "situations_evaluated": len(scored_contexts),
        "measured_feedback_situations": sum(1 for r in scored_contexts if r["measured_feedback_count"] > 0),
        "top_priorities": scored_contexts[:k],
        "top_personality_friction_pairs": friction_pairs[: int(gr["generation_defaults"]["default_top_k_differences"])],
    }
