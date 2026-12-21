"""Deterministic and cloud-first analog entity, threshold, and cross-span contention graph extractor."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
import urllib.parse

from .analog_tagging import _load_json_object, _resolve_config_file
from .gates import SecretFirewallGate

_EXTRACTION_GRID_FILE = "entity_extraction_grid.json"
_EXTRACTION_GRID_ENV = "ORG_BRAIN_ENTITY_EXTRACTION_GRID_PATH"

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")
_WORD_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_]*")
_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_CHARS = frozenset("\n;.")
_SUBCLAUSE_SPLIT_RE = re.compile(r"(?:[,;\n]|\band\b|\bwhile\b|\bwhereas\b)", re.IGNORECASE)

_THRESHOLD_ENTITY_TYPES = frozenset(
    {
        "metric_threshold",
        "currency_amount",
        "duration_sla",
        "iso_date",
    }
)
_SUBJECT_ENTITY_TYPES = frozenset({"actor_role", "system_component"})


def load_entity_extraction_grid(path: str | Path | None = None) -> dict[str, Any]:
    """Load declarative entity extraction patterns, analog weights, and cloud endpoint guards."""
    return _load_json_object(
        _resolve_config_file(_EXTRACTION_GRID_FILE, _EXTRACTION_GRID_ENV, path),
        (
            "schema_id",
            "receipt_schema_id",
            "provider_policy",
            "limits",
            "weights",
            "unit_conversions",
            "subject_resolution",
            "entity_patterns",
        ),
    )


def _safe_slug(raw: str, max_len: int, fallback: str) -> str:
    cleaned = _SLUG_CLEAN_RE.sub("_", str(raw).strip().lower()).strip("_")
    if not cleaned:
        cleaned = fallback
    return cleaned[:max_len]


def _clamp_analog(value: float, grid: Mapping[str, Any]) -> float:
    limits = grid["limits"]
    low = float(limits["analog_min"])
    high = float(limits["analog_max"])
    digits = int(limits["round_digits"])
    clamped = value
    if clamped < low:
        clamped = low
    if clamped > high:
        clamped = high
    return round(clamped, digits)


def _canonical_jcs_serialize(value: Any) -> str:
    """Serialize JSON value deterministically following RFC 8785 JCS ordering and number rules."""
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite float cannot be serialized in canonical JSON")
        if value == 0.0:
            return "0"
        if value.is_integer() and abs(value) < (1.0 / math.ulp(1.0)):
            return str(int(value))
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_canonical_jcs_serialize(item) for item in value) + "]"
    if isinstance(value, Mapping):
        str_items = [(str(k), v) for k, v in value.items()]
        str_items.sort(key=lambda pair: pair[0].encode("utf-16-be"))
        rendered = [
            f"{json.dumps(k, ensure_ascii=False)}:{_canonical_jcs_serialize(v)}"
            for k, v in str_items
        ]
        return "{" + ",".join(rendered) + "}"
    raise TypeError(f"Unsupported type for canonical JSON serialization: {type(value).__name__}")


def _sha256_jcs(payload: Mapping[str, Any]) -> str:
    canonical = _canonical_jcs_serialize(payload).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def validate_extraction_endpoint(
    provider_mode: str,
    endpoint_url: str | None = None,
    *,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate extraction provider mode and fail closed on local/loopback daemons or non-HTTPS URLs."""
    active_grid = dict(grid) if grid is not None else load_entity_extraction_grid()
    policy = active_grid["provider_policy"]

    raw_mode = str(provider_mode or "").strip().lower()
    if not raw_mode:
        raise ValueError("provider_mode must be a non-empty string")

    alias_map: dict[str, str] = {}
    for entry in policy["provider_mode_aliases_hex"]:
        decoded_alias = bytes.fromhex(str(entry["alias_hex"])).decode("utf-8").lower()
        alias_map[decoded_alias] = str(entry["canonical_mode"])

    canonical_mode = alias_map.get(raw_mode, raw_mode)
    allowed_modes = {str(m).lower() for m in policy["allowed_provider_modes"]}
    if canonical_mode not in allowed_modes:
        raise ValueError(
            f"Unsupported provider_mode '{provider_mode}'. Allowed: {', '.join(sorted(allowed_modes))}"
        )

    offline_modes = {str(m).lower() for m in policy["offline_modes"]}
    is_offline = canonical_mode in offline_modes
    clean_url = str(endpoint_url).strip() if endpoint_url is not None else ""

    if not clean_url:
        if not is_offline:
            req_scheme = str(policy["required_cloud_scheme"])
            raise ValueError(
                f"Cloud provider_mode '{provider_mode}' requires a valid {req_scheme} endpoint_url"
            )
        return {
            "ok": True,
            "provider_mode": canonical_mode,
            "requested_provider_mode": raw_mode,
            "network_required": False,
            "endpoint_url": None,
        }

    low_url = clean_url.lower()
    for token_hex in policy["blocked_url_tokens_hex"]:
        forbidden_tok = bytes.fromhex(str(token_hex)).decode("utf-8").lower()
        if forbidden_tok in low_url:
            raise ValueError("Local-inference daemon endpoint token is forbidden")

    parsed = urllib.parse.urlsplit(clean_url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if not scheme or not host:
        raise ValueError("endpoint_url must include scheme and hostname")

    if parsed.username or parsed.password:
        raise ValueError("Embedded credentials in endpoint_url are forbidden")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in endpoint_url: {exc}") from exc

    blocked_ports = {int(p) for p in policy["blocked_ports"]}
    if port is not None and port in blocked_ports:
        raise ValueError(f"Blocked local-inference port {port} is forbidden")

    blocked_hosts = {str(h).lower() for h in policy["blocked_hosts"]}
    blocked_prefixes = tuple(str(p).lower() for p in policy["blocked_host_prefixes"])
    blocked_suffixes = tuple(str(s).lower() for s in policy["blocked_host_suffixes"])
    if (
        host in blocked_hosts
        or host.startswith(blocked_prefixes)
        or host.endswith(blocked_suffixes)
    ):
        raise ValueError(f"Loopback or local host '{host}' is forbidden for extraction endpoints")

    req_scheme = str(policy["required_cloud_scheme"]).lower()
    if scheme != req_scheme:
        raise ValueError(f"Extraction endpoint must use '{req_scheme}' scheme, got '{scheme}'")

    return {
        "ok": True,
        "provider_mode": canonical_mode,
        "requested_provider_mode": raw_mode,
        "network_required": not is_offline,
        "endpoint_url": clean_url,
    }


def _spans_overlap(start_a: int, end_a: int, claimed: list[tuple[int, int]]) -> bool:
    return any(start_a < c_end and end_a > c_start for c_start, c_end in claimed)


def _normalize_operator(raw_op: str | None, grid: Mapping[str, Any]) -> str | None:
    if not raw_op:
        return None
    cleaned = _WHITESPACE_RE.sub(" ", raw_op.strip().lower())
    aliases = grid["unit_conversions"]["operator_aliases"]
    return str(aliases.get(cleaned, cleaned))


def _parse_number(raw_num: str, raw_mag: str | None, grid: Mapping[str, Any]) -> float:
    base = float(raw_num.replace(",", ""))
    if raw_mag:
        mag_map = grid["unit_conversions"]["magnitude_multipliers"]
        mult = float(mag_map.get(raw_mag.strip().lower(), 1.0))
        base = base * mult
    val_digits = int(grid["limits"]["value_round_digits"])
    return round(base, val_digits)


def _validate_iso_date_string(iso_text: str, grid: Mapping[str, Any]) -> str | None:
    prefix_len = int(grid["limits"]["iso_date_prefix_chars"])
    if len(iso_text) < prefix_len:
        return None
    try:
        dt.date.fromisoformat(iso_text[:prefix_len])
    except ValueError:
        return None
    if len(iso_text) == prefix_len:
        return iso_text
    candidate = f"{iso_text[:-1]}+00:00" if iso_text.endswith(("Z", "z")) else iso_text
    try:
        parsed = dt.datetime.fromisoformat(candidate)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    else:
        parsed = parsed.astimezone(dt.timezone.utc)
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")


def _sentence_bounds(raw_text: str, pos: int) -> tuple[int, int]:
    left = pos
    while left > 0 and raw_text[left - 1] not in _SENTENCE_SPLIT_CHARS:
        left -= 1
    right = pos
    total = len(raw_text)
    while right < total and raw_text[right] not in _SENTENCE_SPLIT_CHARS:
        right += 1
    return left, right


def _resolve_subject_key_for_threshold(
    entity: Mapping[str, Any],
    all_entities: Sequence[Mapping[str, Any]],
    raw_text: str,
    grid: Mapping[str, Any],
) -> str:
    limits = grid["limits"]
    subj_cfg = grid["subject_resolution"]
    max_slug = int(limits["max_id_slug_chars"])
    lookback = int(limits["subject_lookback_chars"])
    min_tok_len = int(limits["min_subject_token_chars"])
    max_fallback_toks = int(limits["max_subject_fallback_tokens"])
    stopwords = {str(w).lower() for w in subj_cfg["stopwords"]}
    default_key = str(subj_cfg["default_subject_key"])

    e_start = int(entity["span"]["start_char"])
    sent_start, sent_end = _sentence_bounds(raw_text, e_start)

    # Identify sub-clause preceding e_start inside the enclosing sentence
    prefix_slice = raw_text[sent_start:e_start]
    subclauses = _SUBCLAUSE_SPLIT_RE.split(prefix_slice)
    local_subclause = subclauses[-1] if subclauses else prefix_slice
    subclause_start = e_start - len(local_subclause)

    # 1. Nearest system_component in the same sub-clause (preceding e_start)
    subclause_components = [
        cand
        for cand in all_entities
        if cand["entity_type"] == "system_component"
        and subclause_start <= int(cand["span"]["start_char"])
        and int(cand["span"]["end_char"]) <= e_start
    ]
    if subclause_components:
        subclause_components.sort(key=lambda c: int(c["span"]["end_char"]))
        return str(subclause_components[-1]["canonical_key"])

    # 2. Nearest system_component anywhere in the same sentence within lookback/sentence bounds
    sentence_components = [
        cand
        for cand in all_entities
        if cand["entity_type"] == "system_component"
        and sent_start <= int(cand["span"]["start_char"])
        and int(cand["span"]["end_char"]) <= sent_end
    ]
    if sentence_components:
        sentence_components.sort(
            key=lambda c: (
                0 if int(c["span"]["end_char"]) <= e_start else 1,
                abs(e_start - int(c["span"]["start_char"])),
            )
        )
        return str(sentence_components[0]["canonical_key"])

    # 3. Trailing content noun tokens immediately preceding the entity in the sub-clause
    win_start = max(subclause_start, e_start - lookback)
    local_prefix = raw_text[win_start:e_start]
    content_tokens = [
        tok.lower()
        for tok in _WORD_TOKEN_RE.findall(local_prefix)
        if len(tok) >= min_tok_len and tok.lower() not in stopwords and not tok.isdigit()
    ]
    if not content_tokens and subclause_start > sent_start:
        sent_win_start = max(sent_start, subclause_start - lookback)
        sent_prefix = raw_text[sent_win_start:subclause_start]
        content_tokens = [
            tok.lower()
            for tok in _WORD_TOKEN_RE.findall(sent_prefix)
            if len(tok) >= min_tok_len and tok.lower() not in stopwords and not tok.isdigit()
        ]
    if content_tokens:
        chosen = content_tokens[-max_fallback_toks:]
        return _safe_slug("_".join(chosen), max_slug, default_key)

    # 4. Nearest actor_role in the sentence
    sentence_roles = [
        cand
        for cand in all_entities
        if cand["entity_type"] == "actor_role"
        and sent_start <= int(cand["span"]["start_char"])
        and int(cand["span"]["end_char"]) <= sent_end
    ]
    if sentence_roles:
        sentence_roles.sort(key=lambda c: abs(e_start - int(c["span"]["start_char"])))
        return str(sentence_roles[0]["canonical_key"])

    return default_key


def _is_inline_interval_pair(
    left_ent: Mapping[str, Any],
    right_ent: Mapping[str, Any],
    raw_text: str,
    grid: Mapping[str, Any],
) -> bool:
    if left_ent.get("doc_id") != right_ent.get("doc_id"):
        return False
    l_end = int(left_ent["span"]["end_char"])
    r_start = int(right_ent["span"]["start_char"])
    if r_start < l_end:
        return False
    subj_cfg = grid["subject_resolution"]
    join_tokens = {str(t).lower() for t in subj_cfg["range_join_tokens"]}
    prefix_tokens = {str(t).lower() for t in subj_cfg["range_prefix_tokens"]}

    between_text = raw_text[l_end:r_start].strip().lower()
    if between_text not in join_tokens:
        return False
    if between_text == "and":
        sent_start, _ = _sentence_bounds(raw_text, int(left_ent["span"]["start_char"]))
        before_words = {
            w.lower()
            for w in _WORD_TOKEN_RE.findall(
                raw_text[sent_start : int(left_ent["span"]["start_char"])]
            )
        }
        return bool(before_words & prefix_tokens)
    return True


def _operators_conflict(
    op_a: str | None,
    val_a: float,
    op_b: str | None,
    val_b: float,
    tolerance: float,
) -> bool:
    if abs(val_a - val_b) <= tolerance:
        if (op_a in ("<", "<=") and op_b == ">") or (op_b in ("<", "<=") and op_a == ">"):
            return True
        if (op_a == "<" and op_b in (">", ">=")) or (op_b == "<" and op_a in (">", ">=")):
            return True
        return False
    return True


def _compute_contention_score(
    left_ent: Mapping[str, Any],
    right_ent: Mapping[str, Any],
    grid: Mapping[str, Any],
) -> float:
    limits = grid["limits"]
    c_cfg = grid["weights"]["contention_scoring"]
    tol = float(limits["numeric_tolerance"])
    etype = str(left_ent["entity_type"])

    if etype == "iso_date":
        prefix_len = int(limits["iso_date_prefix_chars"])
        l_norm = str(left_ent["canonical_key"])
        r_norm = str(right_ent["canonical_key"])
        if l_norm == r_norm:
            return 0.0
        d_left = dt.date.fromisoformat(l_norm[:prefix_len])
        d_right = dt.date.fromisoformat(r_norm[:prefix_len])
        day_diff = float(abs((d_right - d_left).days))
        full_days = float(limits["temporal_full_scale_days"])
        ratio = min(1.0, day_diff / full_days) if full_days > 0.0 else 1.0
        if ratio == 0.0:
            # Same calendar day, different UTC timestamp
            raw_score = float(c_cfg["base_temporal_contention_0_100"])
        else:
            raw_score = float(c_cfg["base_temporal_contention_0_100"]) + (
                ratio * float(c_cfg["temporal_divergence_scale_0_100"])
            )
        return _clamp_analog(raw_score, grid)

    val_a = float(left_ent["numeric_value"])
    val_b = float(right_ent["numeric_value"])
    op_a = left_ent.get("operator")
    op_b = right_ent.get("operator")
    if not _operators_conflict(op_a, val_a, op_b, val_b, tol):
        return 0.0

    denom = max(abs(val_a), abs(val_b), tol)
    rel_diff = min(1.0, abs(val_a - val_b) / denom)
    raw_score = float(c_cfg["base_numeric_contention_0_100"]) + (
        rel_diff * float(c_cfg["numeric_divergence_scale_0_100"])
    )
    if (op_a in ("<", "<=") and op_b in (">", ">=") and val_a < val_b) or (
        op_b in ("<", "<=") and op_a in (">", ">=") and val_b < val_a
    ):
        raw_score += float(c_cfg["operator_clash_bonus_0_100"])
    return _clamp_analog(raw_score, grid)


def extract_analog_entities_and_edges(
    raw_text: str,
    *,
    doc_id: str = "doc-1",
    source_ref: str = "inline",
    provider_mode: str = "deterministic_stdlib",
    endpoint_url: str | None = None,
    prior_entities: Sequence[Mapping[str, Any]] | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract typed analog 0-100 entities, governing/reference edges, and cross-span threshold contentions."""
    if not isinstance(raw_text, str):
        raise TypeError("raw_text must be a string")
    clean_doc_id = str(doc_id).strip()
    if not clean_doc_id:
        raise ValueError("doc_id must be a non-empty string")
    clean_source_ref = str(source_ref).strip()
    if not clean_source_ref:
        raise ValueError("source_ref must be a non-empty string")

    active_grid = dict(grid) if grid is not None else load_entity_extraction_grid()
    endpoint_check = validate_extraction_endpoint(
        provider_mode,
        endpoint_url=endpoint_url,
        grid=active_grid,
    )

    firewall = SecretFirewallGate()
    for label, text_val in (
        ("raw_text", raw_text),
        ("doc_id", clean_doc_id),
        ("source_ref", clean_source_ref),
    ):
        scan = firewall.scan_text(text_val, location=label)
        if not scan.passed:
            detail = "; ".join(f.message for f in scan.findings)
            raise ValueError(f"SecretFirewallGate blocked entity extraction ({label}): {detail}")

    limits = active_grid["limits"]
    weights = active_grid["weights"]
    conversions = active_grid["unit_conversions"]
    subj_cfg = active_grid["subject_resolution"]

    max_entities = int(limits["max_entities_per_doc"])
    max_edges = int(limits["max_edges_per_doc"])
    max_slug = int(limits["max_id_slug_chars"])
    hash_prefix = int(limits["hash_prefix_chars"])
    cooccur_win = int(limits["cooccurrence_window_chars"])
    op_bonus = float(weights["explicit_operator_confidence_bonus"])
    stopwords = {str(w).lower() for w in subj_cfg["stopwords"]}
    doc_slug = _safe_slug(clean_doc_id, max_slug, str(subj_cfg["doc_fallback_slug"]))

    claimed_spans: list[tuple[int, int]] = []
    raw_matches: list[dict[str, Any]] = []

    for group_spec in active_grid["entity_patterns"]:
        etype = str(group_spec["entity_type"])
        flags = re.IGNORECASE if bool(group_spec.get("case_insensitive", False)) else 0
        e_defaults = weights["entity_defaults"][etype]
        base_conf = float(e_defaults["confidence_0_100"])
        base_strength = float(e_defaults["signal_strength_0_100"])

        for pat_str in group_spec["patterns"]:
            compiled = re.compile(str(pat_str), flags)
            for match in compiled.finditer(raw_text):
                start_c, end_c = match.start(), match.end()
                if start_c >= end_c or _spans_overlap(start_c, end_c, claimed_spans):
                    continue
                surface = raw_text[start_c:end_c]
                gd = match.groupdict()

                canonical_key = ""
                unit: str | None = None
                raw_unit: str | None = None
                numeric_val: float | None = None
                operator: str | None = None
                conf = base_conf

                if etype == "reference_link":
                    target_raw = str(gd.get("target") or surface).strip()
                    canonical_key = target_raw
                    unit = "reference"
                elif etype == "iso_date":
                    iso_raw = str(gd.get("iso") or surface).strip()
                    norm_iso = _validate_iso_date_string(iso_raw, active_grid)
                    if norm_iso is None:
                        continue
                    canonical_key = norm_iso
                    unit = "iso_8601"
                elif etype == "currency_amount":
                    raw_num = str(gd.get("num") or "")
                    if not raw_num:
                        continue
                    sym_or_code = str(gd.get("code") or gd.get("sym") or "$").strip().lower()
                    curr_code = str(conversions["currency_symbols"].get(sym_or_code, "USD"))
                    numeric_val = _parse_number(raw_num, gd.get("mag"), active_grid)
                    unit = curr_code
                    raw_unit = sym_or_code
                    canonical_key = f"{curr_code.lower()}_{numeric_val}"
                elif etype == "duration_sla":
                    raw_num = str(gd.get("num") or "")
                    u_raw = str(gd.get("unit") or "").strip().lower()
                    if not raw_num or u_raw not in conversions["duration_to_seconds"]:
                        continue
                    factor = float(conversions["duration_to_seconds"][u_raw])
                    raw_parsed = _parse_number(raw_num, None, active_grid)
                    val_digits = int(limits["value_round_digits"])
                    numeric_val = round(raw_parsed * factor, val_digits)
                    unit = "seconds"
                    raw_unit = u_raw
                    operator = _normalize_operator(gd.get("op"), active_grid)
                    if operator is not None:
                        conf += op_bonus
                    canonical_key = f"duration_seconds_{numeric_val}"
                elif etype == "metric_threshold":
                    raw_num = str(gd.get("num") or "")
                    if not raw_num:
                        continue
                    u_raw = str(gd.get("unit") or "").strip().lower()
                    if u_raw in conversions["duration_to_seconds"] or u_raw in conversions["currency_symbols"]:
                        continue
                    unit = str(conversions["metric_unit_aliases"].get(u_raw, u_raw or "scalar"))
                    raw_unit = u_raw or None
                    numeric_val = _parse_number(raw_num, None, active_grid)
                    operator = _normalize_operator(gd.get("op"), active_grid)
                    if operator is not None:
                        conf += op_bonus
                    canonical_key = f"metric_{_safe_slug(unit, max_slug, 'scalar')}_{numeric_val}"
                elif etype == "actor_role":
                    role_raw = str(gd.get("target") or gd.get("handle") or surface).strip()
                    canonical_key = _safe_slug(role_raw, max_slug, "actor_role")
                    unit = "role"
                elif etype == "system_component":
                    comp_raw = str(gd.get("target") or surface).strip()
                    low_comp = comp_raw.lower()
                    if low_comp in stopwords:
                        continue
                    canonical_key = _safe_slug(comp_raw, max_slug, "component")
                    unit = "component"

                claimed_spans.append((start_c, end_c))
                line_no = raw_text.count("\n", 0, start_c) + 1
                raw_matches.append(
                    {
                        "doc_id": clean_doc_id,
                        "source_ref": clean_source_ref,
                        "entity_type": etype,
                        "surface_text": surface,
                        "canonical_key": canonical_key,
                        "unit": unit,
                        "raw_unit": raw_unit,
                        "numeric_value": numeric_val,
                        "operator": operator,
                        "confidence_0_100": _clamp_analog(conf, active_grid),
                        "signal_strength_0_100": _clamp_analog(base_strength, active_grid),
                        "contention_0_100": 0.0,
                        "span": {
                            "start_char": start_c,
                            "end_char": end_c,
                            "line": line_no,
                        },
                    }
                )

    raw_matches.sort(key=lambda item: (int(item["span"]["start_char"]), int(item["span"]["end_char"])))
    entities: list[dict[str, Any]] = raw_matches[:max_entities]

    for idx, ent in enumerate(entities):
        if ent["entity_type"] in _THRESHOLD_ENTITY_TYPES:
            ent["subject_key"] = _resolve_subject_key_for_threshold(ent, entities, raw_text, active_grid)
        else:
            ent["subject_key"] = ent["canonical_key"]
        ent_hash = _sha256_jcs(
            {
                "doc_id": ent["doc_id"],
                "entity_type": ent["entity_type"],
                "canonical_key": ent["canonical_key"],
                "subject_key": ent["subject_key"],
                "span": ent["span"],
            }
        )
        ent["entity_id"] = f"{doc_slug}_ent_{idx}_{ent_hash[:hash_prefix]}"

    edges: list[dict[str, Any]] = []
    seen_edge_keys: set[tuple[str, str, str]] = set()
    edge_defaults = weights["edge_defaults"]

    def _add_edge(
        src_id: str,
        tgt_id: str,
        edge_type: str,
        subject_key: str,
        reason: str,
        contention_val: float = 0.0,
    ) -> str | None:
        if len(edges) >= max_edges or src_id == tgt_id:
            return None
        dedup_key = (src_id, tgt_id, edge_type)
        if dedup_key in seen_edge_keys:
            return None
        seen_edge_keys.add(dedup_key)
        e_def = edge_defaults[edge_type]
        conf = _clamp_analog(float(e_def["confidence_0_100"]), active_grid)
        strength = _clamp_analog(float(e_def["signal_strength_0_100"]), active_grid)
        c_score = _clamp_analog(contention_val, active_grid)
        edge_idx = len(edges)
        edge_digest = _sha256_jcs(
            {
                "source_entity_id": src_id,
                "target_entity_id": tgt_id,
                "edge_type": edge_type,
                "subject_key": subject_key,
                "contention_0_100": c_score,
            }
        )
        edge_id = f"{doc_slug}_edge_{edge_idx}_{edge_digest[:hash_prefix]}"
        edges.append(
            {
                "edge_id": edge_id,
                "source_entity_id": src_id,
                "target_entity_id": tgt_id,
                "edge_type": edge_type,
                "subject_key": subject_key,
                "confidence_0_100": conf,
                "signal_strength_0_100": strength,
                "contention_0_100": c_score,
                "reason": reason,
            }
        )
        return edge_id

    # 1. Co-occurrence & subject-metric edges: governs_threshold and references_target
    for ent in entities:
        e_start = int(ent["span"]["start_char"])
        sent_start, sent_end = _sentence_bounds(raw_text, e_start)

        if ent["entity_type"] in _THRESHOLD_ENTITY_TYPES:
            for cand in entities:
                if cand["entity_type"] not in _SUBJECT_ENTITY_TYPES:
                    continue
                c_start = int(cand["span"]["start_char"])
                in_same_sentence = sent_start <= c_start <= sent_end
                in_window = abs(e_start - c_start) <= cooccur_win
                if in_same_sentence or (
                    in_window and cand["canonical_key"] == ent["subject_key"]
                ):
                    _add_edge(
                        str(cand["entity_id"]),
                        str(ent["entity_id"]),
                        "governs_threshold",
                        str(ent["subject_key"]),
                        f"{cand['entity_type']}:{cand['canonical_key']} governs {ent['entity_type']}",
                    )

        if ent["entity_type"] == "reference_link":
            linked_any = False
            for cand in entities:
                if cand["entity_type"] == "reference_link":
                    continue
                c_start = int(cand["span"]["start_char"])
                if sent_start <= c_start <= sent_end:
                    _add_edge(
                        str(cand["entity_id"]),
                        str(ent["entity_id"]),
                        "references_target",
                        str(cand["subject_key"]),
                        f"{cand['entity_type']} references {ent['canonical_key']}",
                    )
                    linked_any = True
            if not linked_any:
                for cand in entities:
                    if cand["entity_type"] not in _SUBJECT_ENTITY_TYPES:
                        continue
                    if abs(e_start - int(cand["span"]["start_char"])) <= cooccur_win:
                        _add_edge(
                            str(cand["entity_id"]),
                            str(ent["entity_id"]),
                            "references_target",
                            str(cand["subject_key"]),
                            f"{cand['entity_type']} co-occurs with {ent['canonical_key']}",
                        )

    # 2. Cross-span (and cross-episode prior_entities) numeric/temporal contention detection
    comparison_pool: list[Mapping[str, Any]] = []
    if prior_entities:
        for p_ent in prior_entities:
            if str(p_ent.get("entity_type", "")) in _THRESHOLD_ENTITY_TYPES:
                comparison_pool.append(p_ent)
    comparison_pool.extend(
        [ent for ent in entities if ent["entity_type"] in _THRESHOLD_ENTITY_TYPES]
    )

    buckets: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for item in comparison_pool:
        b_key = (
            str(item.get("subject_key", "")),
            str(item.get("entity_type", "")),
            str(item.get("unit", "")),
        )
        buckets.setdefault(b_key, []).append(item)

    entity_by_id: dict[str, dict[str, Any]] = {str(e["entity_id"]): e for e in entities}
    contentions: list[dict[str, Any]] = []

    for (subj_key, etype, unit_key), group in sorted(buckets.items()):
        total_in_group = len(group)
        if total_in_group <= 1:
            continue
        i_idx = 0
        while i_idx < total_in_group:
            j_idx = i_idx + 1
            while j_idx < total_in_group:
                left_item = group[i_idx]
                right_item = group[j_idx]
                j_idx += 1
                if str(left_item.get("entity_id")) == str(right_item.get("entity_id")):
                    continue
                if _is_inline_interval_pair(left_item, right_item, raw_text, active_grid):
                    continue
                c_score = _compute_contention_score(left_item, right_item, active_grid)
                if c_score <= 0.0:
                    continue
                left_id = str(left_item["entity_id"])
                right_id = str(right_item["entity_id"])
                left_repr = (
                    left_item["canonical_key"]
                    if etype == "iso_date"
                    else left_item["numeric_value"]
                )
                right_repr = (
                    right_item["canonical_key"]
                    if etype == "iso_date"
                    else right_item["numeric_value"]
                )
                edge_id = _add_edge(
                    left_id,
                    right_id,
                    "contradicts_threshold",
                    subj_key,
                    f"Conflicting {etype} ({unit_key}) on '{subj_key}': {left_repr} vs {right_repr}",
                    contention_val=c_score,
                )
                if edge_id is not None:
                    if left_id in entity_by_id:
                        entity_by_id[left_id]["contention_0_100"] = max(
                            float(entity_by_id[left_id]["contention_0_100"]),
                            c_score,
                        )
                    if right_id in entity_by_id:
                        entity_by_id[right_id]["contention_0_100"] = max(
                            float(entity_by_id[right_id]["contention_0_100"]),
                            c_score,
                        )
                    contentions.append(
                        {
                            "edge_id": edge_id,
                            "subject_key": subj_key,
                            "entity_type": etype,
                            "unit": unit_key,
                            "left_entity_id": left_id,
                            "right_entity_id": right_id,
                            "left_value": left_repr,
                            "right_value": right_repr,
                            "contention_0_100": c_score,
                        }
                    )
            i_idx += 1

    max_contention = (
        max(float(c["contention_0_100"]) for c in contentions) if contentions else 0.0
    )

    receipt_core: dict[str, Any] = {
        "schema_id": str(active_grid["receipt_schema_id"]),
        "doc_id": clean_doc_id,
        "source_ref": clean_source_ref,
        "provider_mode": endpoint_check["provider_mode"],
        "requested_provider_mode": endpoint_check["requested_provider_mode"],
        "endpoint_url": endpoint_check["endpoint_url"],
        "entity_count": len(entities),
        "edge_count": len(edges),
        "contention_count": len(contentions),
        "max_contention_0_100": max_contention,
        "entities": entities,
        "edges": edges,
        "contentions": contentions,
    }

    payload_scan = firewall.scan_payload(receipt_core, location="entity_graph_receipt")
    if not payload_scan.passed:
        detail = "; ".join(f.message for f in payload_scan.findings)
        raise ValueError(f"SecretFirewallGate blocked extracted entity graph: {detail}")

    extraction_sha256 = _sha256_jcs(receipt_core)
    return {
        "ok": True,
        **receipt_core,
        "extraction_sha256": extraction_sha256,
    }
