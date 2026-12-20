"""Pure-stdlib analog 0-100 multi-label tagging, deterministic embeddings, and question-set routing.

Provides an offline, zero-dependency, deterministic Blake2b feature-hashing embedding
baseline plus swappable cloud embedding slot specifications, dual-channel (support vs.
contradiction) analog multi-label scoring across orthogonal facets, facet ambiguity gap
detection, and analog routing into reusable organizational question sets.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from .analog_epistemic import (
    AnalogConfigError,
    _clamp,
    _compute_tension,
    _round_val,
    load_analog_grid,
    resolve_analog_regime,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_QUESTION_SETS_FILE = "analog_question_sets.json"
_LABEL_TAXONOMY_FILE = "analog_label_taxonomy.json"
_EMBED_ROUTER_FILE = "embedding_router_grid.json"

_QUESTION_SETS_ENV = "ORG_BRAIN_QUESTION_SETS_PATH"
_LABEL_TAXONOMY_ENV = "ORG_BRAIN_LABEL_TAXONOMY_PATH"
_EMBED_ROUTER_ENV = "ORG_BRAIN_EMBED_ROUTER_PATH"


def _resolve_config_file(
    filename: str,
    env_var: str,
    explicit_path: str | Path | None = None,
) -> Path:
    if explicit_path is not None:
        candidate = Path(explicit_path)
        if not candidate.is_file():
            raise AnalogConfigError(f"Config file not found: {candidate}")
        return candidate
    env_path = os.environ.get(env_var)
    if env_path:
        candidate = Path(env_path)
        if not candidate.is_file():
            raise AnalogConfigError(f"Config file from {env_var} not found: {candidate}")
        return candidate
    repo_root = Path(__file__).resolve().parent.parent.parent
    local_candidate = repo_root / "config" / filename
    if local_candidate.is_file():
        return local_candidate
    share_candidate = Path(sys.prefix).joinpath("share", "org_brain_generator", "config", filename)
    if share_candidate.is_file():
        return share_candidate
    raise AnalogConfigError(f"Unable to locate {filename}; set {env_var} to a valid path.")


def _load_json_object(path: Path, required_keys: Sequence[str]) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AnalogConfigError(f"Failed to read JSON file {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise AnalogConfigError(f"Expected JSON object in {path}.")
    for key in required_keys:
        if key not in raw:
            raise AnalogConfigError(f"File {path} missing required key '{key}'.")
    return raw


def load_question_sets(path: str | Path | None = None) -> dict[str, Any]:
    """Load the catalog of reusable analog situation question sets."""
    return _load_json_object(
        _resolve_config_file(_QUESTION_SETS_FILE, _QUESTION_SETS_ENV, path),
        ("schema_id", "question_sets"),
    )


def load_label_taxonomy(path: str | Path | None = None) -> dict[str, Any]:
    """Load the multi-facet analog label taxonomy with positive and contradicting terms."""
    return _load_json_object(
        _resolve_config_file(_LABEL_TAXONOMY_FILE, _LABEL_TAXONOMY_ENV, path),
        ("schema_id", "facets", "labels"),
    )


def load_embedding_router_grid(path: str | Path | None = None) -> dict[str, Any]:
    """Load the declarative embedding router and analog tagging grid."""
    return _load_json_object(
        _resolve_config_file(_EMBED_ROUTER_FILE, _EMBED_ROUTER_ENV, path),
        ("schema_id", "vector", "tagging", "bands", "backend_slots"),
    )


def list_question_sets(
    question_sets: Mapping[str, Any] | None = None,
    *,
    set_id: str | None = None,
) -> dict[str, Any]:
    """List summary metadata for all question sets, or return one full set by ID."""
    catalog = dict(question_sets) if question_sets is not None else load_question_sets()
    sets = list(catalog["question_sets"])
    if set_id is not None:
        for entry in sets:
            if entry["set_id"] == set_id:
                return {"schema_id": catalog["schema_id"], "question_set": entry}
        raise AnalogConfigError(f"Unknown question set '{set_id}'.")
    return {
        "schema_id": catalog["schema_id"],
        "question_set_count": len(sets),
        "question_count_total": sum(len(entry["questions"]) for entry in sets),
        "question_sets": [
            {
                "set_id": entry["set_id"],
                "title": entry["title"],
                "regime_hint": entry["regime_hint"],
                "question_count": len(entry["questions"]),
                "linked_facets": list(entry.get("linked_facets", [])),
            }
            for entry in sets
        ],
    }


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _hash_feature(feature: str, dim: int, digest_bytes: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=digest_bytes).digest()
    raw_int = int.from_bytes(digest, byteorder="big", signed=False)
    bucket = raw_int % dim
    lsb = raw_int & 1
    sign = 1.0 if lsb == 0 else -1.0
    return bucket, sign


def embed_text_deterministic(
    text: str,
    *,
    router_grid: Mapping[str, Any] | None = None,
) -> list[float]:
    """Compute a deterministic, offline L2-normalized dense vector via signed feature hashing."""
    cfg = dict(router_grid) if router_grid is not None else load_embedding_router_grid()
    vec_cfg = cfg["vector"]
    dim = int(vec_cfg["dim"])
    if dim <= 0:
        raise AnalogConfigError("Embedding vector 'dim' must be positive.")
    ng_min = int(vec_cfg["char_ngram_min"])
    ng_max = int(vec_cfg["char_ngram_max"])
    w_uni = float(vec_cfg["word_unigram_weight"])
    w_bi = float(vec_cfg["word_bigram_weight"])
    w_char = float(vec_cfg["char_ngram_weight"])
    digest_bytes = int(vec_cfg["digest_bytes"])
    eps = float(vec_cfg["norm_epsilon"])

    vec = [0.0] * dim
    tokens = _tokenize(text)
    if not tokens:
        return vec

    for tok in tokens:
        bucket, sign = _hash_feature(f"u:{tok}", dim, digest_bytes)
        vec[bucket] += sign * w_uni
        length = len(tok)
        for n in range(ng_min, ng_max + 1):
            if length < n:
                continue
            limit = length - n + 1
            for start in range(limit):
                gram = tok[start : start + n]
                gb, gs = _hash_feature(f"c:{gram}", dim, digest_bytes)
                vec[gb] += gs * w_char

    for idx in range(len(tokens) - 1):
        bigram = f"{tokens[idx]}_{tokens[idx + 1]}"
        bucket, sign = _hash_feature(f"b:{bigram}", dim, digest_bytes)
        vec[bucket] += sign * w_bi

    norm_sq = sum(val * val for val in vec)
    norm = math.sqrt(norm_sq)
    if norm <= eps:
        return [0.0] * dim
    return [val / norm for val in vec]


def cosine_similarity_0_100(
    vec_a: Sequence[float],
    vec_b: Sequence[float],
    *,
    router_grid: Mapping[str, Any] | None = None,
) -> float:
    """Map cosine similarity between two equal-length vectors to a 0-100 analog score."""
    cfg = dict(router_grid) if router_grid is not None else load_embedding_router_grid()
    vec_cfg = cfg["vector"]
    scale_max = float(vec_cfg["similarity_scale_max"])
    eps = float(vec_cfg["norm_epsilon"])
    digits = int(vec_cfg["rounding_digits"])
    if len(vec_a) != len(vec_b):
        raise AnalogConfigError("Vector lengths must match for cosine similarity.")
    dot = 0.0
    na = 0.0
    nb = 0.0
    for a, b in zip(vec_a, vec_b):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        na += fa * fa
        nb += fb * fb
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom <= eps:
        return 0.0
    cos_val = _clamp(dot / denom, 0.0, 1.0)
    return _round_val(cos_val * scale_max, digits)


def _phrase_hits(text_lower: str, token_set: set[str], phrases: Sequence[str]) -> list[str]:
    hits: list[str] = []
    for phrase in phrases:
        needle = phrase.lower().strip()
        if not needle:
            continue
        if " " in needle or "-" in needle:
            if needle in text_lower:
                hits.append(phrase)
        elif needle in token_set:
            hits.append(phrase)
    return hits


def _sat_analog(raw_value: float, scale_max: float, half_k: float) -> float:
    if raw_value <= 0.0:
        return 0.0
    return _clamp(scale_max * (raw_value / (raw_value + half_k)), 0.0, scale_max)


def _classify_band(score: float, bands: Mapping[str, Any]) -> str:
    if score >= float(bands["strong_match_min"]):
        return "strong_match"
    if score >= float(bands["moderate_match_min"]):
        return "moderate_match"
    if score >= float(bands["weak_match_min"]):
        return "weak_match"
    return "minimal_signal"


def build_embedding_slot_plan(
    backend_id: str | None = None,
    *,
    router_grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return swappable embedding backend metadata (env-var slot names only, zero secrets)."""
    cfg = dict(router_grid) if router_grid is not None else load_embedding_router_grid()
    slots = cfg["backend_slots"]
    chosen = backend_id or str(cfg["default_backend"])
    if chosen not in slots:
        raise AnalogConfigError(
            f"Unknown embedding backend '{chosen}'. Available: {sorted(slots)}"
        )
    spec = dict(slots[chosen])
    return {
        "backend_id": chosen,
        "kind": spec["kind"],
        "requires_network": bool(spec["requires_network"]),
        "requires_api_key": bool(spec["requires_api_key"]),
        "env_slots": list(spec["env_slots"]),
        "dimension_default": int(spec["dimension_default"]),
        "notes": str(spec["notes"]),
        "available_backends": sorted(slots.keys()),
    }


def _label_prototype_text(label: Mapping[str, Any]) -> str:
    parts = [
        str(label["label_id"]).replace("_", " "),
        str(label.get("description", "")),
        " ".join(label.get("positive_terms", [])),
    ]
    return " ".join(parts)


def _question_set_prototype_text(entry: Mapping[str, Any]) -> str:
    parts = [
        str(entry["title"]),
        str(entry.get("description", "")),
    ]
    for q in entry.get("questions", []):
        parts.append(str(q.get("prompt", "")))
    return " ".join(parts)


def tag_and_label_analog(
    record_id: str,
    text: str,
    *,
    existing_tags: Sequence[str] | None = None,
    router_grid: Mapping[str, Any] | None = None,
    taxonomy: Mapping[str, Any] | None = None,
    question_sets: Mapping[str, Any] | None = None,
    analog_grid: Mapping[str, Any] | None = None,
    regime: str | None = None,
) -> dict[str, Any]:
    """Assign dual-channel 0-100 multi-labels, facet ambiguity gaps, and question-set routes."""
    r_grid = dict(router_grid) if router_grid is not None else load_embedding_router_grid()
    tax = dict(taxonomy) if taxonomy is not None else load_label_taxonomy()
    q_cat = dict(question_sets) if question_sets is not None else load_question_sets()
    a_grid = dict(analog_grid) if analog_grid is not None else load_analog_grid()
    resolved = resolve_analog_regime(grid=a_grid, regime=regime)

    t_cfg = r_grid["tagging"]
    v_cfg = r_grid["vector"]
    bands = r_grid["bands"]
    scale_max = float(v_cfg["similarity_scale_max"])
    digits = int(v_cfg["rounding_digits"])
    lex_k = float(t_cfg["lexical_saturation_k"])
    con_k = float(t_cfg["contradiction_saturation_k"])
    emb_w = float(t_cfg["embedding_blend_weight"])
    lex_w = float(t_cfg["lexical_blend_weight"])
    blend_sum = emb_w + lex_w
    if blend_sum <= 0.0:
        raise AnalogConfigError("Tagging blend weights must sum to a positive number.")
    min_active = float(t_cfg["min_active_score"])
    top_k_facet = int(t_cfg["top_k_labels_per_facet"])
    top_k_overall = int(t_cfg["top_k_overall_labels"])
    top_k_qs = int(t_cfg["top_k_question_sets"])
    amb_warn = float(t_cfg["ambiguity_gap_warn"])
    tag_boost = float(t_cfg["existing_tag_boost"])

    text_lower = text.lower()
    token_set = set(_tokenize(text))
    prior_tags = {str(t).strip().lower() for t in (existing_tags or []) if str(t).strip()}
    doc_vec = embed_text_deterministic(text, router_grid=r_grid)

    all_labels: list[dict[str, Any]] = []
    label_score_map: dict[str, float] = {}
    for label in tax["labels"]:
        lid = str(label["label_id"])
        proto_vec = embed_text_deterministic(_label_prototype_text(label), router_grid=r_grid)
        sim_score = cosine_similarity_0_100(doc_vec, proto_vec, router_grid=r_grid)
        pos_hits = _phrase_hits(text_lower, token_set, label.get("positive_terms", []))
        con_hits = _phrase_hits(text_lower, token_set, label.get("contradicting_terms", []))

        pos_lex = _sat_analog(float(len(pos_hits)), scale_max, lex_k)
        prior_bonus = tag_boost if lid.lower() in prior_tags else 0.0
        support = _clamp(
            (((emb_w * sim_score) + (lex_w * pos_lex)) / blend_sum) + prior_bonus,
            0.0,
            scale_max,
        )
        contradiction = _sat_analog(float(len(con_hits)), scale_max, con_k)
        tension = _compute_tension(support, contradiction, resolved["params"], resolved["scale"])
        has_signal = bool(pos_hits or con_hits or prior_bonus > 0.0 or sim_score >= min_active)
        origin = "inferred" if has_signal else "unknown"
        confidence = _clamp(support - (tension * (float(con_k) / (con_k + 1.0))), 0.0, scale_max)
        strength = _clamp(max(support, contradiction), 0.0, scale_max)

        entry = {
            "label_id": lid,
            "facet": str(label["facet"]),
            "support_0_100": _round_val(support, digits) if has_signal else None,
            "contradiction_0_100": _round_val(contradiction, digits) if con_hits else 0.0,
            "tension_index_0_100": _round_val(tension, digits),
            "confidence_0_100": _round_val(confidence, digits) if has_signal else None,
            "strength_0_100": _round_val(strength, digits) if has_signal else None,
            "embedding_similarity_0_100": _round_val(sim_score, digits),
            "positive_hits": pos_hits,
            "contradicting_hits": con_hits,
            "origin": origin,
            "match_band": _classify_band(support, bands) if has_signal else "unknown_no_signal",
            "sensitivity_0_100": _round_val(float(label.get("default_sensitivity_0_100", 0.0)), digits),
        }
        all_labels.append(entry)
        label_score_map[lid] = support if has_signal else 0.0

    facet_summary: dict[str, dict[str, Any]] = {}
    for facet in tax["facets"]:
        facet_items = [x for x in all_labels if x["facet"] == facet and x["confidence_0_100"] is not None]
        facet_items.sort(
            key=lambda x: (-(float(x["confidence_0_100"] or 0.0)), x["label_id"])
        )
        top_items = facet_items[:top_k_facet]
        if len(top_items) > 1:
            gap = float(top_items[0]["confidence_0_100"] or 0.0) - float(top_items[1]["confidence_0_100"] or 0.0)
            ambiguous = gap < amb_warn
        elif len(top_items) == 1:
            gap = float(top_items[0]["confidence_0_100"] or 0.0)
            ambiguous = False
        else:
            gap = None
            ambiguous = True
        facet_summary[str(facet)] = {
            "top_labels": top_items,
            "ambiguity_gap_0_100": _round_val(gap, digits) if gap is not None else None,
            "needs_disambiguation": ambiguous,
        }

    active_overall = [
        x for x in all_labels
        if x["support_0_100"] is not None and float(x["support_0_100"]) >= min_active
    ]
    active_overall.sort(key=lambda x: (-(float(x["support_0_100"] or 0.0)), x["label_id"]))

    label_to_qs: dict[str, list[str]] = {
        str(lbl["label_id"]): list(lbl.get("linked_question_set_ids", []))
        for lbl in tax["labels"]
    }
    qs_label_accum: dict[str, list[float]] = {}
    for lid, score_val in label_score_map.items():
        if score_val <= 0.0:
            continue
        for qsid in label_to_qs.get(lid, []):
            qs_label_accum.setdefault(qsid, []).append(score_val)

    qs_lbl_w = float(t_cfg["question_set_label_weight"])
    qs_emb_w = float(t_cfg["question_set_embed_weight"])
    qs_w_sum = qs_lbl_w + qs_emb_w
    qs_routes: list[dict[str, Any]] = []
    for entry in q_cat["question_sets"]:
        qsid = str(entry["set_id"])
        proto_vec = embed_text_deterministic(_question_set_prototype_text(entry), router_grid=r_grid)
        sim_score = cosine_similarity_0_100(doc_vec, proto_vec, router_grid=r_grid)
        linked_scores = qs_label_accum.get(qsid, [])
        lbl_fit = max(linked_scores) if linked_scores else 0.0
        fit_score = ((qs_lbl_w * lbl_fit) + (qs_emb_w * sim_score)) / qs_w_sum
        qs_routes.append(
            {
                "set_id": qsid,
                "title": str(entry["title"]),
                "regime_hint": str(entry["regime_hint"]),
                "fit_score_0_100": _round_val(fit_score, digits),
                "label_fit_0_100": _round_val(lbl_fit, digits),
                "embedding_fit_0_100": _round_val(sim_score, digits),
                "question_count": len(entry["questions"]),
                "match_band": _classify_band(fit_score, bands),
            }
        )
    qs_routes.sort(key=lambda x: (-float(x["fit_score_0_100"]), x["set_id"]))

    return {
        "record_id": record_id,
        "regime": resolved["regime"],
        "embedding_backend": build_embedding_slot_plan(router_grid=r_grid),
        "vector_dim": len(doc_vec),
        "top_labels": active_overall[:top_k_overall],
        "facets": facet_summary,
        "recommended_question_sets": qs_routes[:top_k_qs],
        "total_labels_evaluated": len(all_labels),
    }


def select_question_sets_for_text(
    text: str,
    *,
    top_k: int | None = None,
    router_grid: Mapping[str, Any] | None = None,
    taxonomy: Mapping[str, Any] | None = None,
    question_sets: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Route a free-text business situation to top-k ranked analog question sets."""
    r_grid = dict(router_grid) if router_grid is not None else load_embedding_router_grid()
    tagged = tag_and_label_analog(
        record_id="situation_route_query",
        text=text,
        router_grid=r_grid,
        taxonomy=taxonomy,
        question_sets=question_sets,
    )
    routes = list(tagged["recommended_question_sets"])
    if top_k is not None:
        routes = routes[: max(1, int(top_k))]
    return {
        "query_vector_dim": tagged["vector_dim"],
        "recommended_question_sets": routes,
        "top_labels": tagged["top_labels"],
    }


def batch_tag_and_neighbors(
    records: Sequence[Mapping[str, Any]],
    *,
    router_grid: Mapping[str, Any] | None = None,
    taxonomy: Mapping[str, Any] | None = None,
    question_sets: Mapping[str, Any] | None = None,
    neighbor_top_k: int | None = None,
) -> dict[str, Any]:
    """Tag multiple records analogly and compute graded 0-100 nearest-neighbor edges."""
    r_grid = dict(router_grid) if router_grid is not None else load_embedding_router_grid()
    k = int(neighbor_top_k) if neighbor_top_k is not None else int(r_grid["tagging"]["top_k_question_sets"])
    tagged_rows: list[dict[str, Any]] = []
    vectors: dict[str, list[float]] = {}
    for rec in records:
        rid = str(rec["record_id"])
        txt = str(rec.get("text", ""))
        vectors[rid] = embed_text_deterministic(txt, router_grid=r_grid)
        tagged_rows.append(
            tag_and_label_analog(
                record_id=rid,
                text=txt,
                existing_tags=rec.get("existing_tags"),
                router_grid=r_grid,
                taxonomy=taxonomy,
                question_sets=question_sets,
            )
        )

    neighbors: dict[str, list[dict[str, Any]]] = {}
    ids = sorted(vectors.keys())
    for rid in ids:
        scored = [
            {
                "neighbor_id": other,
                "similarity_0_100": cosine_similarity_0_100(
                    vectors[rid], vectors[other], router_grid=r_grid
                ),
            }
            for other in ids
            if other != rid
        ]
        scored.sort(key=lambda x: (-float(x["similarity_0_100"]), x["neighbor_id"]))
        neighbors[rid] = scored[:k]

    return {
        "record_count": len(tagged_rows),
        "vector_dim": len(next(iter(vectors.values()))) if vectors else int(r_grid["vector"]["dim"]),
        "records": tagged_rows,
        "graded_neighbors": neighbors,
    }
