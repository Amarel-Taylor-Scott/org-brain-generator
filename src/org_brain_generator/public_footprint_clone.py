"""Public-footprint digital clone synthesizer, explicit transition router, and analog artifact classifier."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from .delta_sync import compute_jcs_sha256
from .screen_harvester import scrub_screen_capture_text

_DEFAULT_GRID_FILENAME = "public_footprint_clone_grid.json"
_ENV_GRID_KEY = "ORG_BRAIN_PUBLIC_CLONE_GRID_PATH"
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_JSON_LD_RE = re.compile(
    r"<script[^>]+type=[\"']application/ld\+json[\"'][^>]*>(.*?)</script>",
    re.IGNORECASE | re.DOTALL,
)


def resolve_public_clone_grid_path(grid_path: str | Path | None = None) -> Path:
    """Resolve config/public_footprint_clone_grid.json from explicit path, env, repo, or share dir."""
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


def load_public_clone_grid(grid_path: str | Path | None = None) -> dict[str, Any]:
    """Load the declarative public-footprint clone and explicit transition settings grid."""
    resolved = resolve_public_clone_grid_path(grid_path)
    return json.loads(resolved.read_text(encoding="utf-8"))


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


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_json_ld_blocks(html_text: str) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for match in _JSON_LD_RE.finditer(html_text):
        raw = match.group(1).strip()
        if not raw:
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            blocks.append(parsed)
        elif isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict):
                    blocks.append(item)
    return blocks


def fingerprint_public_footprint(
    *,
    public_url: str = "",
    html_text: str = "",
    http_headers: Mapping[str, Any] | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically fingerprint public web technologies with continuous 0-100 confidence."""
    cfg = dict(grid) if grid is not None else load_public_clone_grid()
    limits = cfg["limits"]
    max_chars = int(limits["max_html_scan_chars"])
    scanned_html = str(html_text or "")[:max_chars]
    low_html = scanned_html.lower()

    header_lines: list[str] = []
    if isinstance(http_headers, Mapping):
        for k, v in http_headers.items():
            header_lines.append(f"{str(k).strip().lower()}: {str(v).strip().lower()}")
    joined_headers = "\n".join(header_lines)

    title_match = _TITLE_RE.search(scanned_html)
    page_title = re.sub(r"\s+", " ", title_match.group(1)).strip() if title_match else ""
    json_ld_blocks = _extract_json_ld_blocks(scanned_html)

    detections: list[dict[str, Any]] = []
    for sig in cfg["technology_signatures"]:
        evidence: list[str] = []
        for pat in sig.get("html_patterns", []):
            if re.search(str(pat), low_html, flags=re.IGNORECASE):
                evidence.append(f"html:{pat}")
        for pat in sig.get("header_patterns", []):
            if re.search(str(pat), joined_headers, flags=re.IGNORECASE):
                evidence.append(f"header:{pat}")
        if not evidence:
            continue
        raw_conf = float(sig["base_confidence_0_100"]) + float(len(evidence)) * float(sig["per_hit_bonus_0_100"])
        cap_conf = float(sig["max_confidence_0_100"])
        conf = _clamp_analog(min(raw_conf, cap_conf), cfg)
        detections.append(
            {
                "technology_id": str(sig["id"]),
                "category": str(sig["category"]),
                "confidence_0_100": conf,
                "evidence_count": len(evidence),
                "evidence_tokens": evidence,
            }
        )

    detections.sort(key=lambda row: (-float(row["confidence_0_100"]), str(row["technology_id"])))

    observed_capabilities: list[str] = []
    for block in json_ld_blocks:
        for key in ("@type", "description", "areaServed"):
            val = block.get(key)
            if isinstance(val, str) and val.strip():
                observed_capabilities.append(val.strip())
            elif isinstance(val, list):
                for entry in val:
                    if isinstance(entry, str) and entry.strip():
                        observed_capabilities.append(entry.strip())

    return {
        "public_url": str(public_url or "").strip(),
        "page_title": page_title,
        "https_detected": str(public_url or "").strip().lower().startswith("https://"),
        "json_ld_count": len(json_ld_blocks),
        "observed_capabilities": observed_capabilities,
        "detected_technologies": detections,
    }


def evaluate_explicit_transition(
    current_stage: str,
    trigger_event: str,
    *,
    readiness_0_100: float = 0.0,
    provided_artifacts: Sequence[str] | None = None,
    execution_topology: str = "hybrid_dual_loop",
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and record a stage transition strictly against the declarative transition table."""
    cfg = dict(grid) if grid is not None else load_public_clone_grid()
    topologies = set(str(x) for x in cfg["execution_topologies"])
    if execution_topology not in topologies:
        raise ValueError(f"Unsupported execution_topology: {execution_topology}")

    cur = str(current_stage).strip()
    trig = str(trigger_event).strip()
    readiness = _clamp_analog(float(readiness_0_100), cfg)
    present = {str(x).strip() for x in (provided_artifacts or []) if str(x).strip()}

    matched_rule: Mapping[str, Any] | None = None
    for rule in cfg["explicit_transition_table"]:
        if str(rule["from_stage"]) == cur and str(rule["trigger_event"]) == trig:
            matched_rule = rule
            break

    if matched_rule is None:
        receipt_body: dict[str, Any] = {
            "schema_id": str(cfg["transition_receipt_schema_id"]),
            "recorded_at_utc": _utc_now_iso(),
            "accepted": False,
            "rejection_reason": "undeclared_transition_pair",
            "from_stage": cur,
            "trigger_event": trig,
            "to_stage": cur,
            "execution_topology": execution_topology,
            "readiness_0_100": readiness,
            "missing_artifacts": [],
        }
        receipt_body["transition_sha256"] = compute_jcs_sha256(receipt_body)
        return receipt_body

    min_req = float(matched_rule["min_readiness_0_100"])
    required = [str(x) for x in matched_rule.get("required_artifacts", [])]
    missing = [item for item in required if item not in present]
    accepted = (len(missing) == 0) and (readiness >= min_req)
    reason = ""
    if missing:
        reason = "missing_required_artifacts"
    elif readiness < min_req:
        reason = "readiness_below_transition_floor"

    receipt_body = {
        "schema_id": str(cfg["transition_receipt_schema_id"]),
        "recorded_at_utc": _utc_now_iso(),
        "transition_id": str(matched_rule["transition_id"]),
        "accepted": accepted,
        "rejection_reason": reason,
        "from_stage": cur,
        "trigger_event": trig,
        "to_stage": str(matched_rule["to_stage"]) if accepted else cur,
        "execution_topology": execution_topology,
        "readiness_0_100": readiness,
        "min_readiness_0_100": min_req,
        "missing_artifacts": missing,
    }
    receipt_body["transition_sha256"] = compute_jcs_sha256(receipt_body)
    return receipt_body


def synthesize_public_clone(
    entity_input: Mapping[str, Any],
    *,
    onboarding_path: str = "crawl_public_footprint",
    execution_topology: str = "hybrid_dual_loop",
    usable_confidence_0_100: float | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Synthesize a skeletal analog Org Brain (Graph + Vector payload + Explicit/Implicit Questions)."""
    cfg = dict(grid) if grid is not None else load_public_clone_grid()
    if onboarding_path not in set(cfg["onboarding_paths"]):
        raise ValueError(f"Unsupported onboarding_path: {onboarding_path}")
    if execution_topology not in set(cfg["execution_topologies"]):
        raise ValueError(f"Unsupported execution_topology: {execution_topology}")

    usable_floor = _clamp_analog(
        float(
            usable_confidence_0_100
            if usable_confidence_0_100 is not None
            else cfg["default_usable_confidence_0_100"]
        ),
        cfg,
    )
    limits = cfg["limits"]
    analog_max = float(limits["analog_max"])
    ref_weights = cfg["refinement_weights"]

    entity_id = str(entity_input.get("entity_id") or "").strip()
    entity_name = str(entity_input.get("entity_name") or entity_id).strip()
    if not entity_id:
        raise ValueError("entity_id is required")

    archetype_id = str(entity_input.get("archetype_id") or "general_operating_entity").strip()
    jurisdiction = str(entity_input.get("jurisdiction") or "").strip()
    public_url = str(entity_input.get("public_url") or "").strip()
    registry_records = list(entity_input.get("registry_records") or [])

    footprint = fingerprint_public_footprint(
        public_url=public_url,
        html_text=str(entity_input.get("html_text") or ""),
        http_headers=entity_input.get("http_headers"),
        grid=cfg,
    )
    detected_tech = footprint["detected_technologies"]
    tech_names = [str(item["technology_id"]) for item in detected_tech]
    detected_stack_summary = ", ".join(tech_names) if tech_names else "no public web stack observed yet"

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    vector_chunks: list[dict[str, Any]] = []

    has_registry = len(registry_records) > 0
    has_web = len(detected_tech) > 0 or bool(public_url)
    entity_conf = float(limits["registry_confidence_bonus"]) if has_registry else float(limits["analog_min"])
    if has_web:
        entity_conf += float(ref_weights["web_stack_pillar_bonus_0_100"])
    if footprint["json_ld_count"] > 0:
        entity_conf += float(limits["json_ld_confidence_bonus"])
    entity_conf = _clamp_analog(entity_conf, cfg)

    org_node_id = f"org::{entity_id}"
    nodes.append(
        {
            "node_id": org_node_id,
            "node_type": "organization",
            "label": entity_name,
            "archetype_id": archetype_id,
            "jurisdiction": jurisdiction,
            "confidence_0_100": entity_conf,
            "provenance": "measured_public_footprint" if (has_registry or has_web) else "template_prior",
        }
    )

    for tech in detected_tech:
        tid = f"tech::{entity_id}::{tech['technology_id']}"
        nodes.append(
            {
                "node_id": tid,
                "node_type": "public_web_technology",
                "label": str(tech["technology_id"]),
                "category": str(tech["category"]),
                "confidence_0_100": float(tech["confidence_0_100"]),
                "provenance": "measured_public_footprint",
            }
        )
        edges.append(
            {
                "source": org_node_id,
                "target": tid,
                "relation": "uses_web_technology",
                "strength_0_100": float(tech["confidence_0_100"]),
                "provenance": "measured_public_footprint",
            }
        )

    for idx, reg in enumerate(registry_records):
        rid = f"reg::{entity_id}::{idx}"
        reg_source = str(reg.get("source_dataset") or "public_registry")
        reg_id_val = str(reg.get("registry_id") or f"entry_{idx}")
        reg_conf = _clamp_analog(
            float(cfg["operational_pillars"][0]["registry_observed_confidence_0_100"]),
            cfg,
        )
        nodes.append(
            {
                "node_id": rid,
                "node_type": "jurisdiction_registry_record",
                "label": f"{reg_source}:{reg_id_val}",
                "jurisdiction": str(reg.get("state") or jurisdiction),
                "entity_type": str(reg.get("entity_type") or ""),
                "confidence_0_100": reg_conf,
                "provenance": "measured_public_registry",
            }
        )
        edges.append(
            {
                "source": org_node_id,
                "target": rid,
                "relation": "registered_in_jurisdiction",
                "strength_0_100": reg_conf,
                "provenance": "measured_public_registry",
            }
        )

    pillar_scores: list[dict[str, Any]] = []
    explicit_questions: list[dict[str, Any]] = []
    implicit_questions: list[dict[str, Any]] = []

    weighted_sum = 0.0
    total_weight = 0.0
    top_web_conf = float(detected_tech[0]["confidence_0_100"]) if detected_tech else 0.0

    for pillar in cfg["operational_pillars"]:
        pid = str(pillar["pillar_id"])
        p_weight = float(pillar["weight"])
        base_conf = (
            float(pillar["registry_observed_confidence_0_100"])
            if has_registry
            else float(pillar["unobserved_baseline_0_100"])
        )
        if pid == "public_web_and_lead_capture_stack" and detected_tech:
            base_conf = max(base_conf, top_web_conf)
        elif pid == "operations_and_dispatch_workflow" and any(
            str(t["technology_id"]) == "scheduling_and_dispatch_embed" for t in detected_tech
        ):
            base_conf = max(base_conf, float(ref_weights["web_stack_pillar_bonus_0_100"]))

        cur_conf = _clamp_analog(base_conf, cfg)
        gap = _clamp_analog(analog_max - cur_conf, cfg)
        eig = _clamp_analog(gap * p_weight, cfg)

        weighted_sum += cur_conf * p_weight
        total_weight += p_weight

        pillar_node_id = f"pillar::{entity_id}::{pid}"
        nodes.append(
            {
                "node_id": pillar_node_id,
                "node_type": "operational_pillar",
                "label": str(pillar["label"]),
                "pillar_id": pid,
                "confidence_0_100": cur_conf,
                "epistemic_gap_0_100": gap,
                "provenance": "skeletal_prior",
            }
        )
        edges.append(
            {
                "source": org_node_id,
                "target": pillar_node_id,
                "relation": "tracks_operational_pillar",
                "strength_0_100": cur_conf,
                "provenance": "skeletal_prior",
            }
        )
        pillar_scores.append(
            {
                "pillar_id": pid,
                "label": str(pillar["label"]),
                "weight": p_weight,
                "confidence_0_100": cur_conf,
                "epistemic_gap_0_100": gap,
                "expected_info_gain_0_100": eig,
                "above_usable_floor": cur_conf >= usable_floor,
            }
        )
        q_text = str(pillar["explicit_question_template"]).format(
            entity_name=entity_name,
            detected_stack_summary=detected_stack_summary,
        )
        explicit_questions.append(
            {
                "question_id": f"exp::{entity_id}::{pid}",
                "pillar_id": pid,
                "mode": "explicit_owner_or_agent_interview",
                "execution_topology": execution_topology,
                "current_confidence_0_100": cur_conf,
                "expected_info_gain_0_100": eig,
                "prompt": q_text,
            }
        )
        implicit_questions.append(
            {
                "question_id": f"imp::{entity_id}::{pid}",
                "pillar_id": pid,
                "mode": "implicit_background_classifier",
                "execution_topology": execution_topology,
                "target_confidence_floor_0_100": usable_floor,
                "probe": str(pillar["implicit_background_probe"]),
            }
        )

    explicit_questions.sort(key=lambda q: (-float(q["expected_info_gain_0_100"]), str(q["pillar_id"])))
    max_q = int(limits["max_questions_returned"])
    explicit_questions = explicit_questions[:max_q]
    implicit_questions = implicit_questions[:max_q]

    skeletal_readiness = _clamp_analog(weighted_sum / total_weight if total_weight > 0.0 else 0.0, cfg)

    vector_chunks.append(
        {
            "chunk_id": f"vec::{entity_id}::public_summary",
            "entity_id": entity_id,
            "text": (
                f"Entity {entity_name} ({archetype_id}) in {jurisdiction or 'unspecified jurisdiction'}. "
                f"Observed web stack: {detected_stack_summary}. "
                f"Registry records: {len(registry_records)}."
            ),
            "confidence_0_100": entity_conf,
        }
    )

    tr_artifacts = ["entity_id"]
    if onboarding_path == "start_from_template":
        tr_artifacts.append("archetype_id")
    elif onboarding_path == "crawl_public_footprint":
        tr_artifacts.append("public_source")

    tr_entry = evaluate_explicit_transition(
        "uninitialized",
        onboarding_path,
        readiness_0_100=skeletal_readiness,
        provided_artifacts=tr_artifacts,
        execution_topology=execution_topology,
        grid=cfg,
    )
    tr_skeleton = evaluate_explicit_transition(
        str(tr_entry["to_stage"]),
        "synthesize_skeletal_graph",
        readiness_0_100=skeletal_readiness,
        provided_artifacts=["skeletal_nodes", "skeletal_edges"],
        execution_topology=execution_topology,
        grid=cfg,
    )
    tr_dispatch = evaluate_explicit_transition(
        str(tr_skeleton["to_stage"]),
        "dispatch_interrogatories",
        readiness_0_100=skeletal_readiness,
        provided_artifacts=["explicit_questions", "implicit_questions"],
        execution_topology=execution_topology,
        grid=cfg,
    )

    receipt: dict[str, Any] = {
        "schema_id": str(cfg["clone_receipt_schema_id"]),
        "generated_at_utc": _utc_now_iso(),
        "entity_id": entity_id,
        "entity_name": entity_name,
        "archetype_id": archetype_id,
        "jurisdiction": jurisdiction,
        "onboarding_path": onboarding_path,
        "execution_topology": execution_topology,
        "usable_confidence_floor_0_100": usable_floor,
        "skeletal_readiness_0_100": skeletal_readiness,
        "current_stage": str(tr_dispatch["to_stage"]),
        "public_footprint": footprint,
        "graph_summary": {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "vector_chunk_count": len(vector_chunks),
        },
        "skeletal_nodes": nodes,
        "skeletal_edges": edges,
        "vector_chunks": vector_chunks,
        "pillar_scores": pillar_scores,
        "explicit_questions": explicit_questions,
        "implicit_questions": implicit_questions,
        "explicit_transitions": [tr_entry, tr_skeleton, tr_dispatch],
    }
    receipt["clone_sha256"] = compute_jcs_sha256(receipt)
    return receipt


def classify_org_artifact(
    artifact_input: Mapping[str, Any],
    *,
    ingestion_mode: str = "manual_metadata_stub",
    usable_confidence_0_100: float | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify a full document or metadata-only stub using continuous 0-100 analog scores."""
    cfg = dict(grid) if grid is not None else load_public_clone_grid()
    if ingestion_mode not in set(cfg["ingestion_modes"]):
        raise ValueError(f"Unsupported ingestion_mode: {ingestion_mode}")

    usable_floor = _clamp_analog(
        float(
            usable_confidence_0_100
            if usable_confidence_0_100 is not None
            else cfg["default_usable_confidence_0_100"]
        ),
        cfg,
    )
    acfg = cfg["artifact_classification"]
    ref_weights = cfg["refinement_weights"]

    artifact_id = str(artifact_input.get("artifact_id") or "").strip()
    filename = str(artifact_input.get("filename") or "").strip()
    folder_path = str(artifact_input.get("folder_path") or "").strip()
    raw_content = str(artifact_input.get("content_text") or "")
    if not artifact_id:
        raise ValueError("artifact_id is required")

    scrub_res = scrub_screen_capture_text(raw_content)
    scrubbed_text = str(scrub_res.get("scrubbed_text") or "")
    redaction_count = int(scrub_res.get("redactions_count") or 0)
    has_full_content = len(scrubbed_text.strip()) > 0
    mode_factor = (
        float(acfg["full_content_confidence_factor"])
        if has_full_content
        else float(acfg["metadata_only_confidence_factor"])
    )

    ext = Path(filename).suffix.lower() if filename else str(artifact_input.get("extension") or "").lower()
    combined_signal = f"{filename} {folder_path} {scrubbed_text}".lower()
    tokens = set(_TOKEN_SPLIT_RE.split(combined_signal))

    class_scores: list[dict[str, Any]] = []
    for cls in acfg["classes"]:
        hits = [kw for kw in cls["keywords"] if str(kw).lower() in combined_signal or str(kw).lower() in tokens]
        raw_score = float(acfg["base_class_score_0_100"]) + float(len(hits)) * float(acfg["per_keyword_bonus_0_100"])
        if ext and ext in set(cls.get("extensions", [])):
            raw_score += float(acfg["extension_bonus_0_100"])
        adj_score = _clamp_analog(
            raw_score * mode_factor - float(redaction_count) * float(ref_weights["redaction_penalty_0_100"]),
            cfg,
        )
        class_scores.append(
            {
                "class_id": str(cls["class_id"]),
                "pillar_id": str(cls["pillar_id"]),
                "confidence_0_100": adj_score,
                "matched_keywords": hits,
            }
        )

    class_scores.sort(key=lambda item: (-float(item["confidence_0_100"]), str(item["class_id"])))
    top_class = class_scores[0]

    canon_hits = [cue for cue in acfg["canonical_cues"] if str(cue).lower() in combined_signal]
    draft_hits = [cue for cue in acfg["draft_cues"] if str(cue).lower() in combined_signal]
    canonical_score = _clamp_analog(
        float(acfg["base_canonical_score_0_100"])
        + float(len(canon_hits)) * float(acfg["canonical_cue_bonus_0_100"])
        - float(len(draft_hits)) * float(acfg["draft_cue_penalty_0_100"]),
        cfg,
    )

    edge_proposals: list[dict[str, Any]] = []
    edge_base = float(acfg["edge_base_strength_0_100"])
    edge_w = float(acfg["edge_class_weight"])
    for cls_row in class_scores:
        if len(cls_row["matched_keywords"]) == 0:
            continue
        strength = _clamp_analog(edge_base + float(cls_row["confidence_0_100"]) * edge_w, cfg)
        edge_proposals.append(
            {
                "source_artifact_id": artifact_id,
                "target_pillar_id": str(cls_row["pillar_id"]),
                "relation": "evidences_operational_pillar",
                "strength_0_100": strength,
                "canonical_vs_draft_0_100": canonical_score,
            }
        )

    receipt: dict[str, Any] = {
        "schema_id": str(cfg["artifact_receipt_schema_id"]),
        "classified_at_utc": _utc_now_iso(),
        "artifact_id": artifact_id,
        "filename": filename,
        "folder_path": folder_path,
        "ingestion_mode": ingestion_mode,
        "metadata_only": not has_full_content,
        "redaction_count": redaction_count,
        "usable_confidence_floor_0_100": usable_floor,
        "primary_class_id": str(top_class["class_id"]),
        "primary_pillar_id": str(top_class["pillar_id"]),
        "primary_confidence_0_100": float(top_class["confidence_0_100"]),
        "above_usable_floor": float(top_class["confidence_0_100"]) >= usable_floor,
        "canonical_vs_draft_0_100": canonical_score,
        "canonical_cues_matched": canon_hits,
        "draft_cues_matched": draft_hits,
        "class_distribution": class_scores,
        "graph_edge_proposals": edge_proposals,
    }
    receipt["artifact_sha256"] = compute_jcs_sha256(receipt)
    return receipt


def run_clone_refinement_trial(
    entity_input: Mapping[str, Any],
    *,
    simulated_answers: Mapping[str, str] | None = None,
    artifacts: Sequence[Mapping[str, Any]] | None = None,
    onboarding_path: str = "crawl_public_footprint",
    execution_topology: str = "hybrid_dual_loop",
    usable_confidence_0_100: float | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a complete explicit-transition digital clone synthesis, interrogation, and classification trial."""
    cfg = dict(grid) if grid is not None else load_public_clone_grid()
    ref_w = cfg["refinement_weights"]
    usable_floor = _clamp_analog(
        float(
            usable_confidence_0_100
            if usable_confidence_0_100 is not None
            else cfg["default_usable_confidence_0_100"]
        ),
        cfg,
    )

    clone = synthesize_public_clone(
        entity_input,
        onboarding_path=onboarding_path,
        execution_topology=execution_topology,
        usable_confidence_0_100=usable_floor,
        grid=cfg,
    )
    before_readiness = float(clone["skeletal_readiness_0_100"])

    max_art = int(cfg["limits"]["max_artifacts_per_trial"])
    classified: list[dict[str, Any]] = []
    for raw_art in list(artifacts or [])[:max_art]:
        ing_mode = str(raw_art.get("ingestion_mode") or "manual_metadata_stub")
        classified.append(
            classify_org_artifact(
                raw_art,
                ingestion_mode=ing_mode,
                usable_confidence_0_100=usable_floor,
                grid=cfg,
            )
        )

    pillar_artifact_best: dict[str, float] = {}
    for cls_res in classified:
        for edge in cls_res.get("graph_edge_proposals", []):
            pid = str(edge["target_pillar_id"])
            val = float(edge["strength_0_100"])
            if val > pillar_artifact_best.get(pid, 0.0):
                pillar_artifact_best[pid] = val

    answers = dict(simulated_answers or {})
    min_chars = int(ref_w["answer_min_chars_for_full_lift"])
    ans_lift = float(ref_w["owner_answer_confidence_lift_0_100"])
    short_factor = float(ref_w["short_answer_lift_factor"])
    art_factor = float(ref_w["artifact_evidence_lift_factor"])

    refined_pillars: list[dict[str, Any]] = []
    weighted_sum = 0.0
    total_weight = 0.0
    for p_row in clone["pillar_scores"]:
        pid = str(p_row["pillar_id"])
        p_weight = float(p_row["weight"])
        score = float(p_row["confidence_0_100"])
        ans_txt = str(answers.get(pid) or "").strip()
        if ans_txt:
            factor = 1.0 if len(ans_txt) >= min_chars else short_factor
            score += ans_lift * factor
        if pid in pillar_artifact_best:
            score += pillar_artifact_best[pid] * art_factor
        final_conf = _clamp_analog(score, cfg)
        weighted_sum += final_conf * p_weight
        total_weight += p_weight
        refined_pillars.append(
            {
                "pillar_id": pid,
                "label": str(p_row["label"]),
                "before_confidence_0_100": float(p_row["confidence_0_100"]),
                "after_confidence_0_100": final_conf,
                "lift_0_100": _clamp_analog(final_conf - float(p_row["confidence_0_100"]), cfg),
                "above_usable_floor": final_conf >= usable_floor,
            }
        )

    after_readiness = _clamp_analog(weighted_sum / total_weight if total_weight > 0.0 else 0.0, cfg)

    transitions = list(clone["explicit_transitions"])
    tr_classify = evaluate_explicit_transition(
        str(clone["current_stage"]),
        "ingest_files_or_metadata",
        readiness_0_100=after_readiness,
        provided_artifacts=["classified_artifacts"] if classified else [],
        execution_topology=execution_topology,
        grid=cfg,
    )
    transitions.append(tr_classify)
    tr_calibrate = evaluate_explicit_transition(
        str(tr_classify["to_stage"]),
        "calibrate_analog_brain",
        readiness_0_100=after_readiness,
        provided_artifacts=["classified_artifacts", "pillar_scores"] if classified else ["pillar_scores"],
        execution_topology=execution_topology,
        grid=cfg,
    )
    transitions.append(tr_calibrate)

    trial_receipt: dict[str, Any] = {
        "schema_id": str(cfg["trial_receipt_schema_id"]),
        "completed_at_utc": _utc_now_iso(),
        "entity_id": str(clone["entity_id"]),
        "entity_name": str(clone["entity_name"]),
        "archetype_id": str(clone["archetype_id"]),
        "jurisdiction": str(clone["jurisdiction"]),
        "onboarding_path": onboarding_path,
        "execution_topology": execution_topology,
        "usable_confidence_floor_0_100": usable_floor,
        "before_readiness_0_100": before_readiness,
        "after_readiness_0_100": after_readiness,
        "confidence_lift_0_100": _clamp_analog(after_readiness - before_readiness, cfg),
        "final_stage": str(tr_calibrate["to_stage"]),
        "detected_technologies": clone["public_footprint"]["detected_technologies"],
        "classified_artifacts_count": len(classified),
        "classified_artifacts": classified,
        "refined_pillars": refined_pillars,
        "explicit_questions": clone["explicit_questions"],
        "implicit_questions": clone["implicit_questions"],
        "explicit_transitions": transitions,
        "skeletal_clone_sha256": str(clone["clone_sha256"]),
    }
    trial_receipt["trial_sha256"] = compute_jcs_sha256(trial_receipt)
    return trial_receipt
