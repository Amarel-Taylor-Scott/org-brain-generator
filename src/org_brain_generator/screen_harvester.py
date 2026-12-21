"""Grid-governed Zero-API Computer-Use screen, DOM, and table episode harvester.

Transforms noisy screen/OCR/DOM/clipboard text captured from desktop or browser windows
into PII-scrubbed, bi-temporally anchored 0-100% analog Org Brain context signals
partitioned around the 70% default usable confidence floor (sub-70% signals remain
retained in the analog manifold with their exact 0-100% score and canonical RFC 8785
JCS SHA-256 receipt).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping

from .analog_tagging import _load_json_object, _resolve_config_file
from .computer_use_harness import detect_human_handoff_gate
from .entity_extractor import _canonical_jcs_serialize, extract_analog_entities_and_edges
from .episode_ingest import ingest_bitemporal_episode
from .gates import SecretFirewallGate

_HARVESTER_GRID_FILE = "screen_harvester_grid.json"
_HARVESTER_GRID_ENV = "ORG_BRAIN_SCREEN_HARVESTER_GRID_PATH"

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")
_DIGIT_ONLY_RE = re.compile(r"\D+")
_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
_EM_DASH_CHAR = "\u2014"


def load_screen_harvester_grid(path: str | Path | None = None) -> dict[str, Any]:
    """Load declarative screen harvester configuration settings grid."""
    return _load_json_object(
        _resolve_config_file(_HARVESTER_GRID_FILE, _HARVESTER_GRID_ENV, path),
        (
            "schema_id",
            "receipt_schema_id",
            "default_usable_confidence_0_100",
            "limits",
            "weights",
            "chrome_noise_patterns",
            "redaction_rules",
            "prompt_injection_patterns",
            "tentative_markers",
            "auth_prompt_markers",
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


def _passes_luhn(raw_candidate: str, limits: Mapping[str, Any]) -> bool:
    digits_text = _DIGIT_ONLY_RE.sub("", raw_candidate)
    min_d = int(limits["luhn_min_digits"])
    max_d = int(limits["luhn_max_digits"])
    if len(digits_text) < min_d or len(digits_text) > max_d:
        return False
    if len(set(digits_text)) <= 1:
        return False
    base = int(limits["luhn_base"])
    dbl = int(limits["luhn_double_factor"])
    sub_nine = int(limits["luhn_subtract_nine"])
    total = 0
    parity = 0
    for ch in reversed(digits_text):
        val = int(ch)
        if parity == 1:
            val = val * dbl
            if val > sub_nine:
                val = val - sub_nine
        total += val
        parity = 1 - parity
    return (total % base) == 0


def scrub_screen_capture_text(
    raw_text: str,
    *,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Strip UI chrome lines, normalize em-dashes, and apply OS-14 secret/PII redactions."""
    active_grid = dict(grid) if grid is not None else load_screen_harvester_grid()
    limits = active_grid["limits"]
    max_chars = int(limits["max_raw_chars"])
    clipped = str(raw_text or "")[:max_chars].replace(_EM_DASH_CHAR, " - ")

    chrome_regexes = [
        re.compile(str(pat), re.IGNORECASE) for pat in active_grid["chrome_noise_patterns"]
    ]
    kept_lines: list[str] = []
    stripped_chrome_count = 0
    for line in clipped.splitlines():
        clean_line = line.strip()
        if clean_line and any(rx.search(clean_line) for rx in chrome_regexes):
            stripped_chrome_count += 1
            continue
        kept_lines.append(line)

    working = "\n".join(kept_lines)
    redaction_counts: dict[str, int] = {}
    total_redactions = 0

    for rule in active_grid["redaction_rules"]:
        cat = str(rule["category"])
        repl = str(rule["replacement"])
        use_luhn = bool(rule["use_luhn"])
        rx = re.compile(str(rule["pattern"]))

        def _replace_match(
            match: re.Match[str],
            *,
            _use_luhn: bool = use_luhn,
            _repl: str = repl,
            _cat: str = cat,
        ) -> str:
            nonlocal total_redactions
            candidate = match.group(0)
            if _use_luhn and not _passes_luhn(candidate, limits):
                return candidate
            total_redactions += 1
            redaction_counts[_cat] = redaction_counts.get(_cat, 0) + 1
            return _repl

        working = rx.sub(_replace_match, working)

    firewall_scan = SecretFirewallGate().scan_text(working)
    if not firewall_scan.passed:
        raise ValueError(
            "Residual secret token detected after screen scrubbing; refusing persistence"
        )

    return {
        "scrubbed_text": working,
        "redactions_count": total_redactions,
        "redaction_categories": redaction_counts,
        "stripped_chrome_lines": stripped_chrome_count,
    }


def _detect_screen_auth_or_challenge(
    source_ref: str,
    window_title: str,
    raw_text: str,
    grid: Mapping[str, Any],
) -> dict[str, Any]:
    cu_check = detect_human_handoff_gate(
        url=source_ref,
        title=window_title,
        body_snippet=raw_text,
    )
    if str(cu_check.get("handoff_state")) == "human_handoff_required":
        markers = list(cu_check.get("matched_markers") or [])
        reason_str = ",".join(str(m) for m in markers) if markers else "anti_bot_or_mfa_challenge"
        return {
            "handoff_required": True,
            "handoff_state": "human_handoff_required",
            "reason": reason_str,
        }
    combined_low = f"{window_title}\n{raw_text}".lower()
    for marker in grid["auth_prompt_markers"]:
        tok = str(marker).strip().lower()
        if tok and tok in combined_low:
            return {
                "handoff_required": True,
                "handoff_state": "human_handoff_required",
                "reason": f"auth_prompt:{tok}",
            }
    return {
        "handoff_required": False,
        "handoff_state": "autonomous_active",
        "reason": "none",
    }


def harvest_screen_capture(
    raw_text: str,
    *,
    capture_id: str,
    source_ref: str,
    window_title: str = "",
    captured_at: str | None = None,
    valid_from: str | None = None,
    valid_to: str | None = None,
    fencing_token: int = 1,
    usable_confidence_0_100: float | None = None,
    fmt: str = "auto",
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Harvest structured tables and prose signals from a Computer-Use screen/DOM capture."""
    active_grid = dict(grid) if grid is not None else load_screen_harvester_grid()
    limits = active_grid["limits"]
    weights = active_grid["weights"]

    clean_capture_id = _SLUG_CLEAN_RE.sub("_", str(capture_id or "").strip().lower()).strip("_")
    clean_source_ref = str(source_ref or "").strip()
    if not clean_capture_id:
        raise ValueError("capture_id must be non-empty")
    if not clean_source_ref:
        raise ValueError("source_ref must be non-empty")

    min_fence = int(limits["fencing_token_min"])
    if int(fencing_token) < min_fence:
        raise ValueError(f"fencing_token must be >= {min_fence}")

    clean_capture_id = clean_capture_id[: int(limits["max_id_slug_chars"])]
    usable_floor = _clamp_analog(
        float(
            usable_confidence_0_100
            if usable_confidence_0_100 is not None
            else active_grid["default_usable_confidence_0_100"]
        ),
        active_grid,
    )

    handoff = _detect_screen_auth_or_challenge(
        clean_source_ref,
        window_title,
        str(raw_text or ""),
        active_grid,
    )
    if bool(handoff["handoff_required"]):
        paused_payload: dict[str, Any] = {
            "ok": True,
            "schema_id": str(active_grid["receipt_schema_id"]),
            "capture_id": clean_capture_id,
            "source_ref": clean_source_ref,
            "window_title": str(window_title or "").strip(),
            "fencing_token": int(fencing_token),
            "handoff_state": str(handoff["handoff_state"]),
            "handoff_reason": str(handoff["reason"]),
            "default_usable_confidence_0_100": float(
                active_grid["default_usable_confidence_0_100"]
            ),
            "usable_confidence_floor_0_100": usable_floor,
            "os14_redactions_count": 0,
            "os14_redaction_categories": {},
            "stripped_chrome_lines": 0,
            "table_count": 0,
            "entity_count": 0,
            "contention_count": 0,
            "max_contention_0_100": 0.0,
            "usable_above_floor_count": 0,
            "manifold_retained_below_floor_count": 0,
            "usable_signals": [],
            "manifold_retained_signals": [],
        }
        paused_jcs = _canonical_jcs_serialize(paused_payload).encode("utf-8")
        paused_payload["receipt_jcs_sha256"] = hashlib.sha256(paused_jcs).hexdigest()
        return paused_payload

    scrub_res = scrub_screen_capture_text(raw_text, grid=active_grid)
    scrubbed_text = str(scrub_res["scrubbed_text"])

    episode = ingest_bitemporal_episode(
        scrubbed_text,
        episode_id=clean_capture_id,
        source_ref=clean_source_ref,
        recorded_at=captured_at,
        valid_from=valid_from,
        valid_to=valid_to,
        fmt=fmt,
    )
    entity_graph = extract_analog_entities_and_edges(
        scrubbed_text,
        doc_id=clean_capture_id,
        source_ref=clean_source_ref,
    )

    injection_rxs = [
        re.compile(str(pat)) for pat in active_grid["prompt_injection_patterns"]
    ]
    tentative_set = {str(t).lower() for t in active_grid["tentative_markers"]}
    entities = list(entity_graph.get("entities", []))
    max_doc_contention = float(entity_graph.get("max_contention_0_100", 0.0))

    usable_signals: list[dict[str, Any]] = []
    retained_signals: list[dict[str, Any]] = []
    max_signals = int(limits["max_signals"])
    hash_len = int(limits["hash_prefix_chars"])

    raw_atoms = list(episode.get("atoms", []))[:max_signals]
    for idx, atom in enumerate(raw_atoms):
        atom_kind = str(atom.get("atom_kind") or "prose_assertion")
        text_val = str(
            atom.get("text")
            or atom.get("summary")
            or json.dumps(atom.get("cells") or atom, sort_keys=True)
        ).strip()
        if len(text_val) < int(limits["min_line_chars"]):
            continue

        is_table = atom_kind == "table_row"
        conf = float(
            weights["base_table_row_confidence_0_100"]
            if is_table
            else weights["base_prose_confidence_0_100"]
        )
        strength = float(weights["base_signal_strength_0_100"])
        if is_table:
            strength += float(weights["table_strength_bonus_0_100"])

        low_txt = text_val.lower()
        word_tokens = {w.lower() for w in _WORD_RE.findall(low_txt)}

        matched_ents = [
            ent
            for ent in entities
            if str(ent.get("surface_text") or "").lower() in low_txt
        ]
        has_quant = any(
            ent.get("entity_type") in {"currency_amount", "duration_sla", "metric_threshold"}
            for ent in matched_ents
        )
        has_temporal = any(ent.get("entity_type") == "iso_date" for ent in matched_ents) or bool(
            valid_from
        )
        has_ref = any(ent.get("entity_type") == "reference_link" for ent in matched_ents)

        if has_quant:
            conf += float(weights["quantitative_claim_bonus_0_100"])
            strength += float(weights["entity_strength_bonus_0_100"])
        if has_temporal:
            conf += float(weights["temporal_anchor_bonus_0_100"])
        if has_ref:
            conf += float(weights["explicit_source_ref_bonus_0_100"])

        is_tentative = bool(word_tokens & tentative_set)
        if is_tentative:
            conf -= float(weights["tentative_marker_penalty_0_100"])

        has_redaction_placeholder = "[REDACTED_" in text_val
        if has_redaction_placeholder:
            conf -= float(weights["redacted_secret_penalty_0_100"])

        is_injection = any(rx.search(text_val) for rx in injection_rxs)
        if is_injection:
            conf -= float(weights["injection_hazard_penalty_0_100"])

        local_contention = max(
            [float(ent.get("contention_0_100", 0.0)) for ent in matched_ents] or [0.0]
        )
        if local_contention > 0.0:
            conf -= local_contention * float(weights["contention_penalty_factor"])

        final_conf = _clamp_analog(conf, active_grid)
        final_strength = _clamp_analog(strength, active_grid)
        final_contention = _clamp_analog(local_contention, active_grid)
        above_floor = final_conf >= usable_floor

        sig_digest = hashlib.sha256(
            f"{clean_capture_id}:{idx}:{text_val}".encode("utf-8")
        ).hexdigest()[:hash_len]
        sig_record: dict[str, Any] = {
            "signal_id": f"{clean_capture_id}_sig_{idx}_{sig_digest}",
            "atom_kind": atom_kind,
            "text": text_val,
            "source_ref": clean_source_ref,
            "recorded_at": episode.get("recorded_at"),
            "valid_from": atom.get("valid_from") or episode.get("valid_from"),
            "valid_to": atom.get("valid_to") or episode.get("valid_to"),
            "confidence_0_100": final_conf,
            "signal_strength_0_100": final_strength,
            "contention_0_100": final_contention,
            "meets_usable_floor": above_floor,
            "calibration_band": (
                "usable_above_floor" if above_floor else "retained_in_manifold_below_floor"
            ),
            "tentative_flag": is_tentative,
            "prompt_injection_flag": is_injection,
            "redacted_placeholder_present": has_redaction_placeholder,
        }
        if above_floor:
            usable_signals.append(sig_record)
        else:
            retained_signals.append(sig_record)

    receipt: dict[str, Any] = {
        "ok": True,
        "schema_id": str(active_grid["receipt_schema_id"]),
        "capture_id": clean_capture_id,
        "source_ref": clean_source_ref,
        "window_title": str(window_title or "").strip(),
        "fencing_token": int(fencing_token),
        "handoff_state": "autonomous_active",
        "handoff_reason": "none",
        "default_usable_confidence_0_100": float(
            active_grid["default_usable_confidence_0_100"]
        ),
        "usable_confidence_floor_0_100": usable_floor,
        "recorded_at": episode.get("recorded_at"),
        "valid_from": episode.get("valid_from"),
        "valid_to": episode.get("valid_to"),
        "os14_redactions_count": int(scrub_res["redactions_count"]),
        "os14_redaction_categories": dict(scrub_res["redaction_categories"]),
        "stripped_chrome_lines": int(scrub_res["stripped_chrome_lines"]),
        "table_count": int(episode.get("table_count", 0)),
        "entity_count": int(entity_graph.get("entity_count", 0)),
        "contention_count": int(entity_graph.get("contention_count", 0)),
        "max_contention_0_100": _clamp_analog(max_doc_contention, active_grid),
        "usable_above_floor_count": len(usable_signals),
        "manifold_retained_below_floor_count": len(retained_signals),
        "usable_signals": usable_signals,
        "manifold_retained_signals": retained_signals,
    }
    canonical_bytes = _canonical_jcs_serialize(receipt).encode("utf-8")
    receipt["receipt_jcs_sha256"] = hashlib.sha256(canonical_bytes).hexdigest()
    return receipt
