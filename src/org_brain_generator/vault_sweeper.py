"""Grid-governed Computer-Use Multi-Source Vault Sweeper and Synthetic Persona QA Evaluator.

Enables Computer-Use desktop and browser agents to sweep multi-folder file trees,
stitch paginated or virtualized UI table scroll frames with primary-key deduplication
and cross-silo contention scoring, distill demonstrated workflows into procedural
Org Brain nodes, and evaluate multi-persona startup-to-finish QA runs on a continuous
0-100% analog confidence scale anchored at the 70% default usable confidence floor.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from .analog_tagging import _load_json_object, _resolve_config_file
from .entity_extractor import _canonical_jcs_serialize
from .screen_harvester import (
    _detect_screen_auth_or_challenge,
    load_screen_harvester_grid,
    scrub_screen_capture_text,
)

_VAULT_SWEEPER_GRID_FILE = "vault_sweeper_grid.json"
_VAULT_SWEEPER_GRID_ENV = "ORG_BRAIN_VAULT_SWEEPER_GRID_PATH"

_SEGMENT_SPLIT_RE = re.compile(r"[/\\]+")
_CLEAN_TAG_RE = re.compile(r"[^a-zA-Z0-9_\-]+")


def load_vault_sweeper_grid(path: str | Path | None = None) -> dict[str, Any]:
    """Load declarative Computer-Use Vault Sweeper and Persona QA configuration grid."""
    return _load_json_object(
        _resolve_config_file(_VAULT_SWEEPER_GRID_FILE, _VAULT_SWEEPER_GRID_ENV, path),
        (
            "schema_id",
            "vault_receipt_schema_id",
            "persona_qa_receipt_schema_id",
            "default_usable_confidence_0_100",
            "limits",
            "weights",
            "prompt_injection_patterns",
        ),
    )


def _clamp_analog(value: float, grid: Mapping[str, Any]) -> float:
    limits = grid["limits"]
    low = float(limits["analog_min"])
    high = float(limits["analog_max"])
    digits = int(limits["round_digits"])
    clamped = float(value)
    if clamped < low:
        clamped = low
    if clamped > high:
        clamped = high
    return round(clamped, digits)


def _extract_folder_tags(raw_path: str, grid: Mapping[str, Any]) -> list[str]:
    min_chars = int(grid["limits"]["min_folder_token_chars"])
    parts = [p.strip() for p in _SEGMENT_SPLIT_RE.split(raw_path) if p.strip()]
    folder_parts = parts[:-1] if len(parts) > 1 else []
    tags: list[str] = []
    for seg in folder_parts:
        cleaned = _CLEAN_TAG_RE.sub("_", seg.lower()).strip("_")
        if len(cleaned) >= min_chars and cleaned not in tags:
            tags.append(cleaned)
    return tags


def _has_injection(text: str, compiled_patterns: Sequence[re.Pattern[str]]) -> bool:
    return any(rx.search(text) for rx in compiled_patterns)


def sweep_computer_use_vault(
    manifest: Mapping[str, Any],
    *,
    sweep_id: str = "sweep_01",
    source_ref: str = "urn:vault:sweep",
    fencing_token: int = 1,
    usable_confidence_0_100: float | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Sweep files, paginated UI table frames, and demonstrated routines into 0-100 analog Org Brain nodes."""
    if not isinstance(manifest, Mapping):
        raise ValueError("manifest must be a mapping")

    active_grid = dict(grid) if grid is not None else load_vault_sweeper_grid()
    harvester_grid = load_screen_harvester_grid()
    limits = active_grid["limits"]
    weights = active_grid["weights"]
    analog_max = float(limits["analog_max"])
    digits = int(limits["round_digits"])

    clean_sweep_id = str(sweep_id or "").strip()
    clean_source_ref = str(source_ref or "").strip()
    if not clean_sweep_id or not clean_source_ref:
        raise ValueError("sweep_id and source_ref must be non-empty")

    min_fence = int(limits["fencing_token_min"])
    if int(fencing_token) < min_fence:
        raise ValueError(f"fencing_token must be >= {min_fence}")

    usable_floor = _clamp_analog(
        float(
            usable_confidence_0_100
            if usable_confidence_0_100 is not None
            else active_grid["default_usable_confidence_0_100"]
        ),
        active_grid,
    )

    raw_files = list(manifest.get("files") or [])[: int(limits["max_files"])]
    raw_frames = list(manifest.get("table_frames") or [])[: int(limits["max_table_frames"])]
    raw_demos = list(manifest.get("watch_demonstrations") or [])[: int(limits["max_demonstrations"])]
    max_excerpt = int(limits["max_excerpt_chars"])

    # Fail-closed check for authentication, MFA, or anti-bot gates across any input surface
    probe_chunks: list[str] = []
    for f_item in raw_files:
        if isinstance(f_item, Mapping):
            probe_chunks.append(str(f_item.get("excerpt") or "")[:max_excerpt])
            probe_chunks.append(str(f_item.get("window_title") or ""))
    for t_frame in raw_frames:
        if isinstance(t_frame, Mapping):
            probe_chunks.append(str(t_frame.get("window_title") or ""))
            probe_chunks.append(str(t_frame.get("banner_text") or "")[:max_excerpt])
    for d_item in raw_demos:
        if isinstance(d_item, Mapping):
            probe_chunks.append(str(d_item.get("title") or ""))
            for st in list(d_item.get("steps") or [])[: int(limits["max_steps_per_demo"])]:
                if isinstance(st, Mapping):
                    probe_chunks.append(str(st.get("window_title") or ""))
                    probe_chunks.append(str(st.get("note") or "")[:max_excerpt])

    handoff = _detect_screen_auth_or_challenge(
        clean_source_ref,
        clean_sweep_id,
        "\n".join(probe_chunks),
        harvester_grid,
    )
    if bool(handoff["handoff_required"]):
        paused: dict[str, Any] = {
            "ok": True,
            "schema_id": str(active_grid["vault_receipt_schema_id"]),
            "sweep_id": clean_sweep_id,
            "source_ref": clean_source_ref,
            "fencing_token": int(fencing_token),
            "handoff_state": "human_handoff_required",
            "handoff_reason": str(handoff["reason"]),
            "default_usable_confidence_0_100": float(active_grid["default_usable_confidence_0_100"]),
            "usable_confidence_floor_0_100": usable_floor,
            "overall_sweep_confidence_0_100": 0.0,
            "meets_usable_floor": False,
            "calibration_band": "human_handoff_paused",
            "os14_redactions_count": 0,
            "duplicate_scroll_rows_collapsed": 0,
            "usable_nodes_count": 0,
            "retained_manifold_nodes_count": 0,
            "record_contentions_count": 0,
            "usable_nodes": [],
            "retained_manifold_nodes": [],
            "org_brain_edges": [],
            "record_contentions": [],
        }
        paused["receipt_jcs_sha256"] = hashlib.sha256(
            _canonical_jcs_serialize(paused).encode("utf-8")
        ).hexdigest()
        return paused

    injection_rxs = [re.compile(str(pat)) for pat in active_grid["prompt_injection_patterns"]]
    all_nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    redactions_total = 0

    # 1. File & Folder Metadata Channel
    horizon_days = float(limits["freshness_horizon_days"])
    for idx, f_item in enumerate(raw_files):
        if not isinstance(f_item, Mapping):
            continue
        raw_path = str(f_item.get("path") or f"artifact_{idx + 1}").strip()
        silo = str(f_item.get("silo") or "local_vault").strip()
        mime_type = str(f_item.get("mime_type") or "").strip()
        owner_role = str(f_item.get("owner_role") or "").strip()
        raw_excerpt = str(f_item.get("excerpt") or "")[:max_excerpt]

        path_scrub = scrub_screen_capture_text(raw_path, grid=harvester_grid)
        exc_scrub = scrub_screen_capture_text(raw_excerpt, grid=harvester_grid)
        clean_path = str(path_scrub["scrubbed_text"]).strip()
        clean_excerpt = str(exc_scrub["scrubbed_text"]).strip()
        item_redactions = int(path_scrub["redactions_count"]) + int(exc_scrub["redactions_count"])
        redactions_total += item_redactions

        days_ago = max(0.0, float(f_item.get("modified_days_ago") or 0.0))
        freshness = _clamp_analog(analog_max * max(0.0, 1.0 - (days_ago / horizon_days)), active_grid)

        present_fields = sum(
            1
            for val in (clean_path, silo, mime_type, owner_role, clean_excerpt)
            if bool(val)
        )
        meta_score = _clamp_analog(
            float(weights["base_metadata_score_0_100"])
            + (float(present_fields) * float(weights["metadata_field_bonus_0_100"])),
            active_grid,
        )

        inj_hit = _has_injection(f"{clean_path}\n{clean_excerpt}", injection_rxs)
        hygiene = analog_max
        if inj_hit:
            hygiene -= float(weights["injection_penalty_0_100"])
        if item_redactions > 0:
            hygiene -= float(item_redactions) * float(weights["redaction_penalty_0_100"])
        hygiene_score = _clamp_analog(hygiene, active_grid)

        conf = _clamp_analog(
            (freshness * float(weights["file_freshness_weight"]))
            + (meta_score * float(weights["file_metadata_weight"]))
            + (hygiene_score * float(weights["file_hygiene_weight"])),
            active_grid,
        )
        if inj_hit:
            conf = _clamp_analog(min(conf, hygiene_score), active_grid)

        folder_tags = _extract_folder_tags(clean_path, active_grid)
        explicit_tags = [str(t).strip().lower() for t in list(f_item.get("tags") or []) if str(t).strip()]
        merged_tags = list(dict.fromkeys(folder_tags + explicit_tags))
        node_id = f"file::{silo}::{idx + 1}"
        all_nodes.append(
            {
                "node_id": node_id,
                "node_kind": "file_artifact",
                "silo": silo,
                "label": clean_path,
                "mime_type": mime_type or "application/octet-stream",
                "owner_role": owner_role or "unassigned",
                "folder_hierarchy_tags": merged_tags,
                "freshness_0_100": freshness,
                "metadata_completeness_0_100": meta_score,
                "hygiene_0_100": hygiene_score,
                "contention_0_100": 0.0,
                "confidence_0_100": conf,
                "prompt_injection_detected": inj_hit,
                "excerpt": clean_excerpt,
            }
        )
        edges.append(
            {
                "source": f"silo::{silo}",
                "target": node_id,
                "relation": "silo_contains",
                "strength_0_100": conf,
            }
        )

    # 2. Multi-Scroll Virtualized UI Table Stitching & Cross-Silo Contention Channel
    duplicate_scroll_rows = 0
    stitched_by_key: dict[str, dict[str, Any]] = {}
    max_rows = int(limits["max_rows_per_frame"])

    for t_frame in raw_frames:
        if not isinstance(t_frame, Mapping):
            continue
        table_id = str(t_frame.get("table_id") or "grid_table").strip()
        silo = str(t_frame.get("silo") or "ui_grid").strip()
        pk_field = str(t_frame.get("primary_key_field") or "id").strip()
        rows = list(t_frame.get("rows") or [])[:max_rows]

        for r_idx, raw_row in enumerate(rows):
            if not isinstance(raw_row, Mapping):
                continue
            raw_pk = str(raw_row.get(pk_field) or "").strip()
            if not raw_pk:
                raw_pk = f"{table_id}_row_{r_idx + 1}"

            scrubbed_fields: dict[str, str] = {}
            row_redactions = 0
            for k, v in raw_row.items():
                k_clean = str(k).strip()
                if not k_clean:
                    continue
                sc = scrub_screen_capture_text(str(v if v is not None else ""), grid=harvester_grid)
                scrubbed_fields[k_clean] = str(sc["scrubbed_text"]).strip()
                row_redactions += int(sc["redactions_count"])
            redactions_total += row_redactions

            composite_key = f"{table_id}::{raw_pk}"
            existing = stitched_by_key.get(composite_key)
            if existing is None:
                stitched_by_key[composite_key] = {
                    "table_id": table_id,
                    "primary_key": raw_pk,
                    "silos": [silo],
                    "fields": dict(scrubbed_fields),
                    "field_values_by_silo": {
                        fk: {silo: fv} for fk, fv in scrubbed_fields.items() if fv
                    },
                    "redactions": row_redactions,
                }
            else:
                # Exact duplicate across consecutive scroll frames collapses cleanly
                if existing["fields"] == scrubbed_fields and silo in existing["silos"]:
                    duplicate_scroll_rows += 1
                    continue
                if silo not in existing["silos"]:
                    existing["silos"].append(silo)
                existing["redactions"] += row_redactions
                for fk, fv in scrubbed_fields.items():
                    if not fv:
                        continue
                    if not existing["fields"].get(fk):
                        existing["fields"][fk] = fv
                    val_map = existing["field_values_by_silo"].setdefault(fk, {})
                    val_map[silo] = fv

    record_contentions: list[dict[str, Any]] = []
    for rec_idx, (comp_key, rec_state) in enumerate(sorted(stitched_by_key.items())):
        fields_map: dict[str, str] = rec_state["fields"]
        non_empty = sum(1 for v in fields_map.values() if bool(v))
        total_cols = max(1, len(fields_map))
        completeness = _clamp_analog(analog_max * (float(non_empty) / float(total_cols)), active_grid)

        conflicting_fields = 0
        for fk, by_silo in sorted(rec_state["field_values_by_silo"].items()):
            distinct_vals = sorted({val for val in by_silo.values() if val})
            if len(distinct_vals) > 1:
                conflicting_fields += 1
                c_score = _clamp_analog(
                    float(weights["field_contention_penalty_0_100"]) * float(len(distinct_vals) - 1),
                    active_grid,
                )
                record_contentions.append(
                    {
                        "record_key": comp_key,
                        "field_name": fk,
                        "values_by_silo": dict(sorted(by_silo.items())),
                        "contention_0_100": c_score,
                    }
                )

        row_contention = _clamp_analog(
            float(conflicting_fields) * float(weights["field_contention_penalty_0_100"]),
            active_grid,
        )
        consistency = _clamp_analog(analog_max - row_contention, active_grid)
        flat_row_text = " ".join(f"{k}={v}" for k, v in sorted(fields_map.items()))
        inj_hit = _has_injection(flat_row_text, injection_rxs)

        raw_conf = (
            float(weights["table_base_confidence_0_100"])
            * (
                (completeness / analog_max) * float(weights["table_completeness_weight"])
                + (consistency / analog_max) * float(weights["table_consistency_weight"])
            )
        )
        if rec_state["redactions"] > 0:
            raw_conf -= float(rec_state["redactions"]) * float(weights["redaction_penalty_0_100"])
        if inj_hit:
            raw_conf -= float(weights["injection_penalty_0_100"])

        rec_conf = _clamp_analog(raw_conf, active_grid)
        node_id = f"record::{comp_key}"
        primary_silo = rec_state["silos"][0]
        all_nodes.append(
            {
                "node_id": node_id,
                "node_kind": "stitched_table_record",
                "silo": primary_silo,
                "observed_silos": list(rec_state["silos"]),
                "label": comp_key,
                "attributes": fields_map,
                "completeness_0_100": completeness,
                "contention_0_100": row_contention,
                "confidence_0_100": rec_conf,
                "prompt_injection_detected": inj_hit,
            }
        )
        for s_name in rec_state["silos"]:
            edges.append(
                {
                    "source": f"silo::{s_name}",
                    "target": node_id,
                    "relation": "silo_contains",
                    "strength_0_100": rec_conf,
                }
            )
        if row_contention > 0.0:
            edges.append(
                {
                    "source": node_id,
                    "target": f"contention::{rec_idx + 1}",
                    "relation": "contends_with",
                    "strength_0_100": row_contention,
                }
            )

    # 3. Demonstrated "Watch-Me-Once" Procedural Workflows Channel
    max_demo_steps = int(limits["max_steps_per_demo"])
    for d_idx, d_item in enumerate(raw_demos):
        if not isinstance(d_item, Mapping):
            continue
        routine_id = str(d_item.get("routine_id") or f"routine_{d_idx + 1}").strip()
        raw_title = str(d_item.get("title") or routine_id).strip()
        silo = str(d_item.get("silo") or "demonstration_capture").strip()
        steps = list(d_item.get("steps") or [])[:max_demo_steps]

        title_sc = scrub_screen_capture_text(raw_title, grid=harvester_grid)
        clean_title = str(title_sc["scrubbed_text"]).strip()
        demo_redactions = int(title_sc["redactions_count"])

        step_scores: list[float] = []
        scrubbed_steps: list[dict[str, Any]] = []
        demo_blob_parts = [clean_title]
        for s_idx, st in enumerate(steps):
            if not isinstance(st, Mapping):
                continue
            verb = str(st.get("verb") or "observe").strip()
            t_ref = str(st.get("target_ref") or f"ref_{s_idx + 1}").strip()
            note_sc = scrub_screen_capture_text(str(st.get("note") or ""), grid=harvester_grid)
            clean_note = str(note_sc["scrubbed_text"]).strip()
            demo_redactions += int(note_sc["redactions_count"])
            demo_blob_parts.append(clean_note)
            s_conf = _clamp_analog(
                float(st.get("step_confidence_0_100") if st.get("step_confidence_0_100") is not None else weights["demo_base_confidence_0_100"]),
                active_grid,
            )
            step_scores.append(s_conf)
            scrubbed_steps.append(
                {
                    "step_index": s_idx + 1,
                    "verb": verb,
                    "target_ref": t_ref,
                    "note": clean_note,
                    "step_confidence_0_100": s_conf,
                }
            )

        redactions_total += demo_redactions
        inj_hit = _has_injection("\n".join(demo_blob_parts), injection_rxs)
        mean_step = (
            sum(step_scores) / float(len(step_scores))
            if step_scores
            else float(weights["demo_base_confidence_0_100"])
        )
        hygiene = analog_max
        if demo_redactions > 0:
            hygiene -= float(demo_redactions) * float(weights["redaction_penalty_0_100"])
        if inj_hit:
            hygiene -= float(weights["injection_penalty_0_100"])
        hygiene_score = _clamp_analog(hygiene, active_grid)

        demo_conf = _clamp_analog(
            (mean_step * float(weights["demo_step_weight"]))
            + (hygiene_score * float(weights["demo_hygiene_weight"])),
            active_grid,
        )
        if inj_hit:
            demo_conf = _clamp_analog(min(demo_conf, hygiene_score), active_grid)

        node_id = f"routine::{routine_id}"
        all_nodes.append(
            {
                "node_id": node_id,
                "node_kind": "procedural_routine",
                "silo": silo,
                "label": clean_title,
                "step_count": len(scrubbed_steps),
                "steps": scrubbed_steps,
                "hygiene_0_100": hygiene_score,
                "contention_0_100": 0.0,
                "confidence_0_100": demo_conf,
                "prompt_injection_detected": inj_hit,
            }
        )
        edges.append(
            {
                "source": f"silo::{silo}",
                "target": node_id,
                "relation": "silo_contains",
                "strength_0_100": demo_conf,
            }
        )

    usable_nodes = [n for n in all_nodes if float(n["confidence_0_100"]) >= usable_floor]
    retained_nodes = [n for n in all_nodes if float(n["confidence_0_100"]) < usable_floor]

    overall_conf = (
        round(
            sum(float(n["confidence_0_100"]) for n in all_nodes) / float(len(all_nodes)),
            digits,
        )
        if all_nodes
        else 0.0
    )
    meets_floor = len(usable_nodes) > 0 and overall_conf >= usable_floor

    receipt: dict[str, Any] = {
        "ok": True,
        "schema_id": str(active_grid["vault_receipt_schema_id"]),
        "sweep_id": clean_sweep_id,
        "source_ref": clean_source_ref,
        "fencing_token": int(fencing_token),
        "handoff_state": "autonomous_active",
        "handoff_reason": "none",
        "default_usable_confidence_0_100": float(active_grid["default_usable_confidence_0_100"]),
        "usable_confidence_floor_0_100": usable_floor,
        "overall_sweep_confidence_0_100": overall_conf,
        "meets_usable_floor": meets_floor,
        "calibration_band": (
            "usable_above_floor" if meets_floor else "retained_below_floor_review"
        ),
        "os14_redactions_count": redactions_total,
        "duplicate_scroll_rows_collapsed": duplicate_scroll_rows,
        "total_nodes_evaluated": len(all_nodes),
        "usable_nodes_count": len(usable_nodes),
        "retained_manifold_nodes_count": len(retained_nodes),
        "record_contentions_count": len(record_contentions),
        "usable_nodes": usable_nodes,
        "retained_manifold_nodes": retained_nodes,
        "org_brain_edges": edges,
        "record_contentions": record_contentions,
    }
    receipt["receipt_jcs_sha256"] = hashlib.sha256(
        _canonical_jcs_serialize(receipt).encode("utf-8")
    ).hexdigest()
    return receipt


def evaluate_synthetic_qa_personas(
    target_surface: str,
    persona_runs: Sequence[Mapping[str, Any]],
    *,
    qa_run_id: str = "qa_01",
    usable_confidence_0_100: float | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Score multi-persona Computer-Use QA runs on a 0-100 analog confidence scale with JCS receipt."""
    clean_surface = str(target_surface or "").strip()
    clean_run_id = str(qa_run_id or "").strip()
    if not clean_surface or not clean_run_id:
        raise ValueError("target_surface and qa_run_id must be non-empty")

    active_grid = dict(grid) if grid is not None else load_vault_sweeper_grid()
    limits = active_grid["limits"]
    weights = active_grid["weights"]
    analog_max = float(limits["analog_max"])
    digits = int(limits["round_digits"])

    usable_floor = _clamp_analog(
        float(
            usable_confidence_0_100
            if usable_confidence_0_100 is not None
            else active_grid["default_usable_confidence_0_100"]
        ),
        active_grid,
    )

    capped_runs = list(persona_runs)[: int(limits["max_personas"])]
    evaluated_personas: list[dict[str, Any]] = []
    remediations: list[dict[str, Any]] = []

    for idx, run in enumerate(capped_runs):
        if not isinstance(run, Mapping):
            continue
        persona_id = str(run.get("persona_id") or f"persona_{idx + 1}").strip()
        planned = max(1, int(run.get("planned_steps") or 1))
        completed = max(0, min(planned, int(run.get("completed_steps") or 0)))
        completion_score = _clamp_analog(analog_max * (float(completed) / float(planned)), active_grid)

        step_conf = _clamp_analog(
            float(run.get("mean_step_confidence_0_100") if run.get("mean_step_confidence_0_100") is not None else completion_score),
            active_grid,
        )
        alignment = _clamp_analog(
            float(run.get("epistemic_alignment_0_100") if run.get("epistemic_alignment_0_100") is not None else step_conf),
            active_grid,
        )

        console_errors = max(0, int(run.get("console_error_count") or 0))
        overflow_px = max(0.0, float(run.get("layout_overflow_px") or 0.0))
        unhandled_contentions = max(0, int(run.get("unhandled_contention_count") or 0))

        cleanliness = analog_max
        if console_errors > 0:
            cleanliness -= float(console_errors) * float(weights["qa_console_error_penalty_0_100"])
        if overflow_px > 0.0:
            cleanliness -= float(weights["qa_overflow_penalty_0_100"])
        if unhandled_contentions > 0:
            cleanliness -= float(unhandled_contentions) * float(weights["qa_unhandled_contention_penalty_0_100"])
        cleanliness_score = _clamp_analog(cleanliness, active_grid)

        p_conf = _clamp_analog(
            (completion_score * float(weights["qa_completion_weight"]))
            + (step_conf * float(weights["qa_step_confidence_weight"]))
            + (alignment * float(weights["qa_alignment_weight"]))
            + (cleanliness_score * float(weights["qa_cleanliness_weight"])),
            active_grid,
        )
        p_meets = p_conf >= usable_floor
        issues: list[str] = []
        if completed < planned:
            issues.append(f"Incomplete journey ({completed}/{planned} steps).")
        if console_errors > 0:
            issues.append(f"Console/runtime errors observed ({console_errors}).")
        if overflow_px > 0.0:
            issues.append(f"Horizontal layout overflow detected ({round(overflow_px, digits)}px).")
        if unhandled_contentions > 0:
            issues.append(f"Unhandled cross-silo contentions surfaced ({unhandled_contentions}).")

        evaluated_personas.append(
            {
                "persona_id": persona_id,
                "completed_steps": completed,
                "planned_steps": planned,
                "completion_0_100": completion_score,
                "mean_step_confidence_0_100": step_conf,
                "epistemic_alignment_0_100": alignment,
                "cleanliness_0_100": cleanliness_score,
                "persona_confidence_0_100": p_conf,
                "meets_usable_floor": p_meets,
                "issues": issues,
            }
        )
        if not p_meets or issues:
            remediations.append(
                {
                    "persona_id": persona_id,
                    "persona_confidence_0_100": p_conf,
                    "gap_to_usable_floor_0_100": round(max(0.0, usable_floor - p_conf), digits),
                    "issues": issues,
                }
            )

    remediations.sort(key=lambda item: float(item["persona_confidence_0_100"]))
    overall_qa = (
        round(
            sum(float(p["persona_confidence_0_100"]) for p in evaluated_personas)
            / float(len(evaluated_personas)),
            digits,
        )
        if evaluated_personas
        else 0.0
    )
    usable_personas = [p for p in evaluated_personas if bool(p["meets_usable_floor"])]
    subfloor_personas = [p for p in evaluated_personas if not bool(p["meets_usable_floor"])]
    surface_meets = (
        len(evaluated_personas) > 0
        and len(subfloor_personas) == 0
        and overall_qa >= usable_floor
    )

    receipt: dict[str, Any] = {
        "ok": True,
        "schema_id": str(active_grid["persona_qa_receipt_schema_id"]),
        "qa_run_id": clean_run_id,
        "target_surface": clean_surface,
        "default_usable_confidence_0_100": float(active_grid["default_usable_confidence_0_100"]),
        "usable_confidence_floor_0_100": usable_floor,
        "overall_surface_qa_confidence_0_100": overall_qa,
        "meets_usable_floor": surface_meets,
        "calibration_band": (
            "usable_above_floor" if surface_meets else "below_usable_floor_remediate"
        ),
        "personas_evaluated": len(evaluated_personas),
        "usable_personas_count": len(usable_personas),
        "subfloor_personas_count": len(subfloor_personas),
        "persona_results": evaluated_personas,
        "remediation_priorities": remediations,
    }
    receipt["receipt_jcs_sha256"] = hashlib.sha256(
        _canonical_jcs_serialize(receipt).encode("utf-8")
    ).hexdigest()
    return receipt
