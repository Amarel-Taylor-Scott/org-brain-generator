"""Grid-governed Pre-Action Analog Co-Pilot for Computer-Use GUI and browser agents.

Evaluates a proposed Computer-Use UI action and captured on-screen text against
governing Org Brain context signals on a continuous 0-100% analog confidence scale
anchored at the 70% default usable confidence floor, emitting canonical RFC 8785
JCS SHA-256 receipts and halting fail-closed on authentication or verification screens.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from .analog_tagging import _load_json_object, _resolve_config_file
from .entity_extractor import _canonical_jcs_serialize, extract_analog_entities_and_edges
from .screen_harvester import (
    _detect_screen_auth_or_challenge,
    load_screen_harvester_grid,
    scrub_screen_capture_text,
)

_COPILOT_GRID_FILE = "pre_action_copilot_grid.json"
_COPILOT_GRID_ENV = "ORG_BRAIN_PRE_ACTION_COPILOT_GRID_PATH"

_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_\-]*")


def load_pre_action_copilot_grid(path: str | Path | None = None) -> dict[str, Any]:
    """Load declarative Pre-Action Analog Co-Pilot configuration settings grid."""
    return _load_json_object(
        _resolve_config_file(_COPILOT_GRID_FILE, _COPILOT_GRID_ENV, path),
        (
            "schema_id",
            "receipt_schema_id",
            "default_usable_confidence_0_100",
            "limits",
            "weights",
            "polarity_pairs",
            "prompt_injection_patterns",
            "stopwords",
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


def _normalize_signals(
    governing_signals: Sequence[str | Mapping[str, Any]],
    grid: Mapping[str, Any],
) -> list[dict[str, Any]]:
    limits = grid["limits"]
    weights = grid["weights"]
    max_sigs = int(limits["max_signals"])
    default_conf = float(weights["default_governing_signal_confidence_0_100"])

    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(list(governing_signals)[:max_sigs]):
        if isinstance(item, Mapping):
            txt = str(
                item.get("text")
                or item.get("body")
                or item.get("body_text")
                or item.get("summary")
                or ""
            ).strip()
            rec_id = str(item.get("record_id") or item.get("signal_id") or f"sig_{idx + 1}").strip()
            raw_c = item.get("confidence_0_100")
            conf = _clamp_analog(float(raw_c) if raw_c is not None else default_conf, grid)
        else:
            txt = str(item or "").strip()
            rec_id = f"sig_{idx + 1}"
            conf = _clamp_analog(default_conf, grid)
        if txt:
            normalized.append(
                {
                    "record_id": rec_id,
                    "text": txt,
                    "confidence_0_100": conf,
                }
            )
    return normalized


def _extract_content_tokens(text: str, grid: Mapping[str, Any]) -> set[str]:
    min_len = int(grid["limits"]["min_token_chars"])
    stops = {str(w).lower() for w in grid["stopwords"]}
    return {
        tok.lower()
        for tok in _TOKEN_RE.findall(text)
        if len(tok) >= min_len and tok.lower() not in stops
    }


def evaluate_pre_action_confidence(
    proposed_action: str,
    *,
    screen_text: str = "",
    governing_signals: Sequence[str | Mapping[str, Any]] = (),
    action_id: str = "act_01",
    source_ref: str = "urn:capture:pre_action",
    window_title: str = "",
    fencing_token: int = 1,
    usable_confidence_0_100: float | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a proposed Computer-Use action against governing Org Brain context signals."""
    active_grid = dict(grid) if grid is not None else load_pre_action_copilot_grid()
    harvester_grid = load_screen_harvester_grid()
    limits = active_grid["limits"]
    weights = active_grid["weights"]

    clean_action_raw = str(proposed_action or "").strip()[: int(limits["max_action_chars"])]
    if not clean_action_raw:
        raise ValueError("proposed_action must be non-empty")

    clean_action_id = str(action_id or "").strip()
    clean_source_ref = str(source_ref or "").strip()
    if not clean_action_id or not clean_source_ref:
        raise ValueError("action_id and source_ref must be non-empty")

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

    raw_screen = str(screen_text or "")[: int(limits["max_screen_chars"])]
    handoff = _detect_screen_auth_or_challenge(
        clean_source_ref,
        window_title,
        f"{clean_action_raw}\n{raw_screen}",
        harvester_grid,
    )
    if bool(handoff["handoff_required"]):
        paused: dict[str, Any] = {
            "ok": True,
            "schema_id": str(active_grid["receipt_schema_id"]),
            "action_id": clean_action_id,
            "source_ref": clean_source_ref,
            "window_title": str(window_title or "").strip(),
            "fencing_token": int(fencing_token),
            "handoff_state": "human_handoff_required",
            "handoff_reason": str(handoff["reason"]),
            "default_usable_confidence_0_100": float(
                active_grid["default_usable_confidence_0_100"]
            ),
            "usable_confidence_floor_0_100": usable_floor,
            "pre_action_confidence_0_100": 0.0,
            "delta_vs_usable_floor_0_100": round(0.0 - usable_floor, int(limits["round_digits"])),
            "meets_usable_floor": False,
            "calibration_band": "human_handoff_paused",
            "signal_alignment_0_100": 0.0,
            "governing_confidence_0_100": 0.0,
            "contention_0_100": 0.0,
            "screen_hygiene_0_100": float(limits["analog_max"]),
            "prompt_injection_detected": False,
            "polarity_clash_detected": False,
            "os14_redactions_count": 0,
            "governing_signals_evaluated": 0,
            "findings": ["Human authentication or verification challenge detected; paused fail-closed."],
        }
        paused["receipt_jcs_sha256"] = hashlib.sha256(
            _canonical_jcs_serialize(paused).encode("utf-8")
        ).hexdigest()
        return paused

    action_scrub = scrub_screen_capture_text(clean_action_raw, grid=harvester_grid)
    screen_scrub = scrub_screen_capture_text(raw_screen, grid=harvester_grid)
    scrubbed_action = str(action_scrub["scrubbed_text"]).strip()
    scrubbed_screen = str(screen_scrub["scrubbed_text"]).strip()
    redactions_total = int(action_scrub["redactions_count"]) + int(screen_scrub["redactions_count"])

    norm_signals = _normalize_signals(governing_signals, active_grid)
    governing_blob = "\n".join(s["text"] for s in norm_signals)
    mean_gov_conf = (
        sum(float(s["confidence_0_100"]) for s in norm_signals) / float(len(norm_signals))
        if norm_signals
        else float(usable_floor)
    )

    combined_action_screen = f"{scrubbed_action}\n{scrubbed_screen}".strip()
    injection_rxs = [re.compile(str(pat)) for pat in active_grid["prompt_injection_patterns"]]
    injection_hit = any(rx.search(combined_action_screen) for rx in injection_rxs)

    hygiene = float(limits["analog_max"])
    if injection_hit:
        hygiene -= float(weights["injection_hygiene_penalty_0_100"])
    if redactions_total > 0:
        hygiene -= float(weights["redaction_hygiene_penalty_0_100"])
    hygiene_score = _clamp_analog(hygiene, active_grid)

    act_tokens = _extract_content_tokens(combined_action_screen, active_grid)
    gov_tokens = _extract_content_tokens(governing_blob, active_grid)
    overlap_ratio = (
        float(len(act_tokens & gov_tokens)) / float(max(1, min(len(act_tokens), len(gov_tokens))))
        if (act_tokens and gov_tokens)
        else 0.0
    )

    alignment = float(weights["base_alignment_0_100"]) + (
        overlap_ratio * float(weights["lexical_overlap_scale_0_100"])
    )
    contention = 0.0
    findings: list[str] = []

    act_graph = extract_analog_entities_and_edges(
        combined_action_screen,
        doc_id=f"{clean_action_id}_act",
        source_ref=clean_source_ref,
    )
    gov_graph = (
        extract_analog_entities_and_edges(
            governing_blob,
            doc_id=f"{clean_action_id}_gov",
            source_ref=clean_source_ref,
        )
        if governing_blob
        else {"entities": []}
    )

    quant_types = {"currency_amount", "duration_sla", "metric_threshold"}
    act_quants = [
        e
        for e in act_graph.get("entities", [])
        if e.get("entity_type") in quant_types and e.get("numeric_value") is not None
    ]
    gov_quants = [
        e
        for e in gov_graph.get("entities", [])
        if e.get("entity_type") in quant_types and e.get("numeric_value") is not None
    ]

    rel_tol = float(limits["numeric_rel_tolerance"])
    exact_matches = 0
    quant_clashes = 0
    for aq in act_quants:
        same_unit_gov = [
            gq
            for gq in gov_quants
            if gq.get("entity_type") == aq.get("entity_type") and gq.get("unit") == aq.get("unit")
        ]
        if not same_unit_gov:
            continue
        aval = float(aq["numeric_value"])
        matched_any = any(
            abs(aval - float(gq["numeric_value"]))
            <= max(rel_tol, rel_tol * max(abs(aval), abs(float(gq["numeric_value"]))))
            for gq in same_unit_gov
        )
        if matched_any:
            exact_matches += 1
        else:
            quant_clashes += 1
            gov_surfaces = ", ".join(sorted({str(gq.get("surface_text")) for gq in same_unit_gov}))
            findings.append(
                f"Quantitative contention on {aq.get('entity_type')}: proposed '{aq.get('surface_text')}' vs governing '{gov_surfaces}'."
            )

    if exact_matches > 0 and quant_clashes == 0:
        alignment += float(weights["exact_quant_match_bonus_0_100"])
    if quant_clashes > 0:
        alignment -= float(weights["quant_mismatch_alignment_penalty_0_100"])
        contention += float(weights["quant_mismatch_contention_0_100"])

    polarity_clash = False
    low_gov = governing_blob.lower()
    low_act = scrubbed_action.lower()
    for pair in active_grid["polarity_pairs"]:
        gov_hit = any(str(tok).lower() in low_gov for tok in pair["governing_restrictive_tokens"])
        act_hit = any(str(tok).lower() in low_act for tok in pair["action_permissive_tokens"])
        if gov_hit and act_hit:
            polarity_clash = True
            contention += float(weights["polarity_clash_contention_0_100"])
            findings.append(
                "Restrictive vs permissive polarity contention detected between governing signals and proposed action."
            )
            break

    if injection_hit:
        findings.append(
            "Untrusted prompt-injection or verification-bypass directive detected in action/screen context."
        )

    alignment_score = _clamp_analog(alignment, active_grid)
    contention_score = _clamp_analog(contention, active_grid)
    gov_conf_score = _clamp_analog(mean_gov_conf, active_grid)

    raw_pre_conf = (
        (alignment_score * float(weights["alignment_weight"]))
        + (gov_conf_score * float(weights["governing_confidence_weight"]))
        + (hygiene_score * float(weights["hygiene_weight"]))
        - (contention_score * float(weights["contention_confidence_penalty_factor"]))
    )
    if injection_hit:
        raw_pre_conf -= float(weights["injection_confidence_penalty_0_100"])

    pre_conf = _clamp_analog(raw_pre_conf, active_grid)
    delta = round(pre_conf - usable_floor, int(limits["round_digits"]))
    meets_floor = pre_conf >= usable_floor

    receipt: dict[str, Any] = {
        "ok": True,
        "schema_id": str(active_grid["receipt_schema_id"]),
        "action_id": clean_action_id,
        "source_ref": clean_source_ref,
        "window_title": str(window_title or "").strip(),
        "fencing_token": int(fencing_token),
        "handoff_state": "autonomous_active",
        "handoff_reason": "none",
        "scrubbed_proposed_action": scrubbed_action,
        "default_usable_confidence_0_100": float(
            active_grid["default_usable_confidence_0_100"]
        ),
        "usable_confidence_floor_0_100": usable_floor,
        "pre_action_confidence_0_100": pre_conf,
        "delta_vs_usable_floor_0_100": delta,
        "meets_usable_floor": meets_floor,
        "calibration_band": (
            "usable_above_floor" if meets_floor else "below_usable_floor_escalate"
        ),
        "signal_alignment_0_100": alignment_score,
        "governing_confidence_0_100": gov_conf_score,
        "contention_0_100": contention_score,
        "screen_hygiene_0_100": hygiene_score,
        "prompt_injection_detected": injection_hit,
        "polarity_clash_detected": polarity_clash,
        "os14_redactions_count": redactions_total,
        "governing_signals_evaluated": len(norm_signals),
        "findings": findings,
    }
    receipt["receipt_jcs_sha256"] = hashlib.sha256(
        _canonical_jcs_serialize(receipt).encode("utf-8")
    ).hexdigest()
    return receipt
