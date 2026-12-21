"""Pure-stdlib 384-d hybrid vector DB and typed property graph portfolio Org Brain engine."""

from __future__ import annotations

from array import array
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
from typing import Any, Mapping, Sequence

from .analog_tagging import _load_json_object, _resolve_config_file
from .entity_extractor import _canonical_jcs_serialize
from .gates import SecretFirewallGate

_PORTFOLIO_GRID_FILE = "portfolio_brain_grid.json"
_PORTFOLIO_GRID_ENV = "ORG_BRAIN_PORTFOLIO_GRID_PATH"

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def load_portfolio_brain_grid(path: str | Path | None = None) -> dict[str, Any]:
    """Load declarative 384-d hybrid vector and property graph portfolio Org Brain settings."""
    return _load_json_object(
        _resolve_config_file(_PORTFOLIO_GRID_FILE, _PORTFOLIO_GRID_ENV, path),
        (
            "schema_id",
            "build_receipt_schema_id",
            "query_receipt_schema_id",
            "epistemic_defaults",
            "analog_calibration",
            "vector",
            "limits",
            "temporal",
            "scoring",
            "retrieval",
            "boilerplate_filenames",
        ),
    )


def _safe_slug(raw: str, max_len: int, fallback: str) -> str:
    cleaned = _SLUG_RE.sub("_", str(raw).strip().lower()).strip("_")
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


def _sha256_jcs(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_jcs_serialize(payload).encode("utf-8")).hexdigest()


def embed_text_vector(
    text: str,
    *,
    grid: Mapping[str, Any] | None = None,
) -> list[float]:
    """Produce a deterministic L2-normalized 384-d dense float vector via multi-gram signed feature hashing."""
    active_grid = dict(grid) if grid is not None else load_portfolio_brain_grid()
    vec_cfg = active_grid["vector"]
    dim = int(vec_cfg["dimensions"])
    digest_bytes = int(vec_cfg["digest_bytes"])
    slot_bytes = int(vec_cfg["slot_bytes"])
    sign_mod = int(vec_cfg["sign_modulus"])
    round_digits = int(vec_cfg["vector_round_digits"])
    char_min = int(vec_cfg["char_ngram_min"])
    char_max = int(vec_cfg["char_ngram_max"])
    min_word_len = int(vec_cfg["min_char_ngram_word_len"])
    w_uni = float(vec_cfg["unigram_weight"])
    w_bi = float(vec_cfg["bigram_weight"])
    w_char = float(vec_cfg["char_ngram_weight"])

    tokens = _TOKEN_RE.findall(str(text).lower())
    if not tokens:
        return [0.0] * dim

    features: list[tuple[str, float]] = []
    for idx, tok in enumerate(tokens):
        features.append((f"u:{tok}", w_uni))
        if idx + 1 < len(tokens):
            features.append((f"b:{tok}_{tokens[idx + 1]}", w_bi))
        if len(tok) >= min_word_len:
            framed = f"#{tok}#"
            n_len = char_min
            while n_len <= char_max:
                pos = 0
                while pos + n_len <= len(framed):
                    features.append((f"c:{framed[pos : pos + n_len]}", w_char))
                    pos += 1
                n_len += 1

    acc = [0.0] * dim
    for feat_key, weight in features:
        digest = hashlib.blake2b(feat_key.encode("utf-8"), digest_size=digest_bytes).digest()
        slot_primary = int.from_bytes(digest[:slot_bytes], "little") % dim
        sign_primary = 1.0 if (digest[slot_bytes] % sign_mod) == 0 else -1.0
        acc[slot_primary] += sign_primary * weight

        slot_secondary = int.from_bytes(digest[slot_bytes:], "little") % dim
        sign_secondary = 1.0 if (digest[-1] % sign_mod) == 0 else -1.0
        acc[slot_secondary] += sign_secondary * (weight / float(sign_mod))

    norm_sq = sum(val * val for val in acc)
    if norm_sq <= 0.0:
        return [0.0] * dim
    norm = math.sqrt(norm_sq)
    return [round(val / norm, round_digits) for val in acc]


def semantic_affinity_0_100(
    vec_a: Sequence[float],
    vec_b: Sequence[float],
    *,
    grid: Mapping[str, Any] | None = None,
) -> float:
    """Map cosine similarity between two 384-d vectors continuously onto 0-100 analog affinity."""
    active_grid = dict(grid) if grid is not None else load_portfolio_brain_grid()
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(float(a) * float(a) for a in vec_a))
    norm_b = math.sqrt(sum(float(b) * float(b) for b in vec_b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    cosine = max(0.0, min(1.0, dot / (norm_a * norm_b)))
    if cosine <= 0.0:
        return 0.0
    sat_k = float(active_grid["analog_calibration"]["cosine_saturation_k"])
    calibrated = ((1.0 + sat_k) * cosine) / (cosine + sat_k)
    scale_max = float(active_grid["limits"]["analog_max"])
    return _clamp_analog(calibrated * scale_max, active_grid)


def _pack_vector_blob(vec: Sequence[float]) -> bytes:
    return array("f", (float(x) for x in vec)).tobytes()


def _unpack_vector_blob(blob: bytes) -> list[float]:
    arr = array("f")
    arr.frombytes(blob)
    return list(arr)


def _load_manifest_records(
    manifest_source: Sequence[Mapping[str, Any]] | str | Path,
) -> list[dict[str, Any]]:
    if isinstance(manifest_source, (str, Path)):
        path = Path(manifest_source)
        raw_text = path.read_text(encoding="utf-8").strip()
        if not raw_text:
            return []
        if path.suffix.lower() == ".jsonl":
            return [
                dict(json.loads(line))
                for line in raw_text.splitlines()
                if line.strip()
            ]
        decoded = json.loads(raw_text)
        if isinstance(decoded, list):
            return [dict(item) for item in decoded]
        if isinstance(decoded, Mapping):
            for key in ("repositories", "repos", "projects", "items", "records"):
                candidate = decoded.get(key)
                if isinstance(candidate, list):
                    return [dict(item) for item in candidate]
        raise ValueError(f"Manifest file {path} must contain a JSON array or JSONL records")
    return [dict(item) for item in manifest_source]


def _compute_freshness_0_100(pushed_at: str, grid: Mapping[str, Any]) -> float:
    t_cfg = grid["temporal"]
    limits = grid["limits"]
    prefix_len = int(limits["iso_date_prefix_chars"])
    clean = str(pushed_at or "").strip()
    if len(clean) < prefix_len:
        return _clamp_analog(float(t_cfg["default_missing_freshness_0_100"]), grid)
    try:
        pushed_date = dt.date.fromisoformat(clean[:prefix_len])
        ref_date = dt.date.fromisoformat(str(t_cfg["reference_timestamp_utc"])[:prefix_len])
    except ValueError:
        return _clamp_analog(float(t_cfg["default_missing_freshness_0_100"]), grid)

    age_days = max(0.0, float((ref_date - pushed_date).days))
    half_life = float(t_cfg["freshness_half_life_days"])
    min_fresh = float(t_cfg["min_freshness_0_100"])
    max_fresh = float(limits["analog_max"])
    decay = math.exp((-math.log(1.0 + 1.0) * age_days) / half_life) if half_life > 0.0 else 1.0
    score = min_fresh + ((max_fresh - min_fresh) * decay)
    return _clamp_analog(score, grid)


def _normalize_file_entries(raw_files: Any, cap: int) -> list[dict[str, str]]:
    if not isinstance(raw_files, Sequence) or isinstance(raw_files, (str, bytes)):
        return []
    entries: list[dict[str, str]] = []
    for item in list(raw_files)[:cap]:
        if isinstance(item, Mapping):
            fpath = str(item.get("path") or item.get("file") or item.get("name") or "").strip()
            summary = str(item.get("summary") or item.get("description") or item.get("role") or "").strip()
        else:
            fpath = str(item).strip()
            summary = ""
        if fpath:
            entries.append({"path": fpath, "summary": summary})
    return entries


def _normalize_text_list(raw_items: Any, cap: int) -> list[str]:
    if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
        return []
    results: list[str] = []
    for item in list(raw_items)[:cap]:
        if isinstance(item, Mapping):
            title = str(item.get("title") or item.get("name") or item.get("id") or "").strip()
            desc = str(item.get("description") or item.get("summary") or "").strip()
            combined = f"{title}: {desc}" if (title and desc) else (title or desc)
        else:
            combined = str(item).strip()
        if combined and combined not in results:
            results.append(combined)
    return results


def _jaccard_0_100(set_a: set[str], set_b: set[str], scale_max: float) -> float:
    if not set_a or not set_b:
        return 0.0
    union = set_a | set_b
    if not union:
        return 0.0
    return (float(len(set_a & set_b)) / float(len(union))) * scale_max


def _init_portfolio_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        DROP TABLE IF EXISTS portfolio_brain_meta;
        DROP TABLE IF EXISTS portfolio_vectors;
        DROP TABLE IF EXISTS portfolio_fts;
        DROP TABLE IF EXISTS portfolio_graph_nodes;
        DROP TABLE IF EXISTS portfolio_graph_edges;

        CREATE TABLE portfolio_brain_meta (
            meta_key TEXT PRIMARY KEY,
            meta_value TEXT NOT NULL
        );

        CREATE TABLE portfolio_vectors (
            vector_id TEXT PRIMARY KEY,
            node_id TEXT NOT NULL,
            node_type TEXT NOT NULL,
            repo_name TEXT NOT NULL,
            title TEXT NOT NULL,
            embed_text TEXT NOT NULL,
            dimensions INTEGER NOT NULL,
            vector_blob BLOB NOT NULL,
            vector_json TEXT NOT NULL,
            confidence_0_100 REAL NOT NULL,
            signal_strength_0_100 REAL NOT NULL,
            freshness_0_100 REAL NOT NULL
        );

        CREATE INDEX idx_portfolio_vectors_node ON portfolio_vectors(node_id);
        CREATE INDEX idx_portfolio_vectors_repo ON portfolio_vectors(repo_name, node_type);

        CREATE VIRTUAL TABLE portfolio_fts USING fts5(
            node_id UNINDEXED,
            node_type UNINDEXED,
            repo_name,
            title,
            body_text,
            topics_text,
            use_cases_text,
            files_text
        );

        CREATE TABLE portfolio_graph_nodes (
            node_id TEXT PRIMARY KEY,
            node_type TEXT NOT NULL,
            repo_name TEXT NOT NULL,
            label TEXT NOT NULL,
            summary TEXT NOT NULL,
            confidence_0_100 REAL NOT NULL,
            signal_strength_0_100 REAL NOT NULL,
            freshness_0_100 REAL NOT NULL,
            composability_0_100 REAL NOT NULL,
            contention_0_100 REAL NOT NULL,
            properties_json TEXT NOT NULL
        );

        CREATE INDEX idx_portfolio_nodes_type ON portfolio_graph_nodes(node_type);
        CREATE INDEX idx_portfolio_nodes_repo ON portfolio_graph_nodes(repo_name);

        CREATE TABLE portfolio_graph_edges (
            edge_id TEXT PRIMARY KEY,
            source_node_id TEXT NOT NULL,
            target_node_id TEXT NOT NULL,
            edge_type TEXT NOT NULL,
            confidence_0_100 REAL NOT NULL,
            signal_strength_0_100 REAL NOT NULL,
            freshness_0_100 REAL NOT NULL,
            composability_0_100 REAL NOT NULL,
            synergy_0_100 REAL NOT NULL,
            contention_0_100 REAL NOT NULL,
            properties_json TEXT NOT NULL
        );

        CREATE INDEX idx_portfolio_edges_src ON portfolio_graph_edges(source_node_id, edge_type);
        CREATE INDEX idx_portfolio_edges_tgt ON portfolio_graph_edges(target_node_id, edge_type);
        """
    )


def build_portfolio_org_brain(
    manifest_records: Sequence[Mapping[str, Any]] | str | Path,
    db_path: str | Path,
    *,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a SQLite 384-d Vector DB, FTS5 BM25 index, and 0-100 Typed Property Graph DB from repo manifests."""
    active_grid = dict(grid) if grid is not None else load_portfolio_brain_grid()
    records = _load_manifest_records(manifest_records)

    firewall = SecretFirewallGate()
    scan = firewall.scan_payload(records, location="manifest_records")
    if not scan.passed:
        detail = "; ".join(f.message for f in scan.findings)
        raise ValueError(f"SecretFirewallGate blocked portfolio manifest ingestion: {detail}")

    limits = active_grid["limits"]
    scoring = active_grid["scoring"]
    vec_dim = int(active_grid["vector"]["dimensions"])
    scale_max = float(limits["analog_max"])
    max_slug = int(limits["max_id_slug_chars"])
    hash_prefix = int(limits["hash_prefix_chars"])
    max_repos = int(limits["max_repos"])
    max_files = int(limits["max_files_per_repo"])
    max_ucs = int(limits["max_use_cases_per_repo"])
    max_topics = int(limits["max_topics_per_repo"])
    max_surfaces = int(limits["max_surfaces_per_repo"])
    boilerplate = {str(b).lower() for b in active_grid["boilerplate_filenames"]}

    nodes_by_id: dict[str, dict[str, Any]] = {}
    edges_list: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str, str]] = set()
    vectors_list: list[dict[str, Any]] = []
    fts_rows: list[tuple[str, str, str, str, str, str, str, str]] = []
    repo_profiles: list[dict[str, Any]] = []

    child_defs = scoring["child_node_defaults"]
    edge_defs = scoring["edge_defaults"]

    def _register_node(
        node_id: str,
        node_type: str,
        repo_name: str,
        label: str,
        summary: str,
        conf: float,
        strength: float,
        fresh: float,
        comp: float,
        cont: float,
        props: Mapping[str, Any],
        embed_source: str | None = None,
    ) -> None:
        if node_id in nodes_by_id:
            return
        c_val = _clamp_analog(conf, active_grid)
        s_val = _clamp_analog(strength, active_grid)
        f_val = _clamp_analog(fresh, active_grid)
        cp_val = _clamp_analog(comp, active_grid)
        ct_val = _clamp_analog(cont, active_grid)
        nodes_by_id[node_id] = {
            "node_id": node_id,
            "node_type": node_type,
            "repo_name": repo_name,
            "label": label,
            "summary": summary,
            "confidence_0_100": c_val,
            "signal_strength_0_100": s_val,
            "freshness_0_100": f_val,
            "composability_0_100": cp_val,
            "contention_0_100": ct_val,
            "properties": dict(props),
        }
        if embed_source is not None:
            vec = embed_text_vector(embed_source, grid=active_grid)
            vectors_list.append(
                {
                    "vector_id": f"vec::{node_id}",
                    "node_id": node_id,
                    "node_type": node_type,
                    "repo_name": repo_name,
                    "title": label,
                    "embed_text": embed_source,
                    "dimensions": vec_dim,
                    "vector": vec,
                    "confidence_0_100": c_val,
                    "signal_strength_0_100": s_val,
                    "freshness_0_100": f_val,
                }
            )

    def _register_edge(
        src_id: str,
        tgt_id: str,
        edge_type: str,
        *,
        conf: float,
        strength: float,
        fresh: float,
        comp: float,
        synergy: float = 0.0,
        contention: float = 0.0,
        props: Mapping[str, Any] | None = None,
    ) -> None:
        if src_id == tgt_id or (src_id, tgt_id, edge_type) in seen_edges:
            return
        seen_edges.add((src_id, tgt_id, edge_type))
        c_val = _clamp_analog(conf, active_grid)
        s_val = _clamp_analog(strength, active_grid)
        f_val = _clamp_analog(fresh, active_grid)
        cp_val = _clamp_analog(comp, active_grid)
        syn_val = _clamp_analog(synergy, active_grid)
        cnt_val = _clamp_analog(contention, active_grid)
        edge_digest = _sha256_jcs(
            {"src": src_id, "tgt": tgt_id, "type": edge_type}
        )[:hash_prefix]
        edges_list.append(
            {
                "edge_id": f"edge::{edge_type}::{edge_digest}",
                "source_node_id": src_id,
                "target_node_id": tgt_id,
                "edge_type": edge_type,
                "confidence_0_100": c_val,
                "signal_strength_0_100": s_val,
                "freshness_0_100": f_val,
                "composability_0_100": cp_val,
                "synergy_0_100": syn_val,
                "contention_0_100": cnt_val,
                "properties": dict(props or {}),
            }
        )

    for raw_rec in records[:max_repos]:
        repo_name = str(
            raw_rec.get("name") or raw_rec.get("repo_name") or raw_rec.get("id") or ""
        ).strip()
        if not repo_name:
            raise ValueError("Each portfolio manifest record requires a non-empty 'name'")
        repo_slug = _safe_slug(repo_name, max_slug, "repo")
        repo_node_id = f"repo::{repo_slug}"
        if repo_node_id in nodes_by_id:
            continue

        desc = str(raw_rec.get("description") or "").strip()
        url = str(raw_rec.get("url") or "").strip()
        lang = str(raw_rec.get("language") or "").strip()
        pushed_at = str(raw_rec.get("pushed_at") or "").strip()
        files = _normalize_file_entries(raw_rec.get("files"), max_files)
        use_cases = _normalize_text_list(raw_rec.get("use_cases"), max_ucs)
        surfaces = [
            _safe_slug(s, max_slug, "surface")
            for s in _normalize_text_list(raw_rec.get("surfaces"), max_surfaces)
        ]
        topics = [
            _safe_slug(t, max_slug, "topic")
            for t in _normalize_text_list(raw_rec.get("topics"), max_topics)
        ]
        if lang:
            lang_topic = f"lang_{_safe_slug(lang, max_slug, 'lang')}"
            if lang_topic not in topics:
                topics.append(lang_topic)

        conf = float(scoring["repo_base_confidence_0_100"])
        if desc:
            conf += float(scoring["confidence_bonus_description"])
        if url:
            conf += float(scoring["confidence_bonus_url"])
        if lang:
            conf += float(scoring["confidence_bonus_language"])
        if files:
            conf += float(scoring["confidence_bonus_files"])
        if use_cases:
            conf += float(scoring["confidence_bonus_use_cases"])
        if topics:
            conf += float(scoring["confidence_bonus_topics"])
        if surfaces:
            conf += float(scoring["confidence_bonus_surfaces"])

        strength = (
            float(scoring["repo_base_strength_0_100"])
            + min(
                float(scoring["max_file_strength_bonus"]),
                float(len(files)) * float(scoring["strength_per_file"]),
            )
            + min(
                float(scoring["max_use_case_strength_bonus"]),
                float(len(use_cases)) * float(scoring["strength_per_use_case"]),
            )
            + min(
                float(scoring["max_topic_strength_bonus"]),
                float(len(topics)) * float(scoring["strength_per_topic"]),
            )
        )
        fresh = _compute_freshness_0_100(pushed_at, active_grid)
        composability = (
            float(scoring["repo_base_composability_0_100"])
            + min(
                float(scoring["max_surface_composability_bonus"]),
                float(len(surfaces)) * float(scoring["composability_per_surface"]),
            )
            + min(
                float(scoring["max_topic_composability_bonus"]),
                float(len(topics)) * float(scoring["composability_per_topic"]),
            )
        )

        files_joined = " ".join(
            f"{f['path']} {f['summary']}".strip() for f in files
        )
        use_cases_joined = " ; ".join(use_cases)
        topics_joined = " ".join(topics)
        surfaces_joined = " ".join(surfaces)
        full_embed_text = " | ".join(
            part
            for part in (
                repo_name,
                desc,
                lang,
                topics_joined,
                surfaces_joined,
                use_cases_joined,
                files_joined,
            )
            if part
        )

        _register_node(
            repo_node_id,
            "repository",
            repo_name,
            repo_name,
            desc,
            conf,
            strength,
            fresh,
            composability,
            0.0,
            {
                "url": url,
                "language": lang,
                "pushed_at": pushed_at,
                "topics": topics,
                "surfaces": surfaces,
                "file_count": len(files),
                "use_case_count": len(use_cases),
            },
            embed_source=full_embed_text,
        )

        fts_rows.append(
            (
                repo_node_id,
                "repository",
                repo_name,
                repo_name,
                desc,
                topics_joined,
                use_cases_joined,
                files_joined,
            )
        )

        # File artifact nodes + contains_file edges
        f_def = child_defs["file_artifact"]
        cf_edge = edge_defs["contains_file"]
        file_stems: set[str] = set()
        for f_entry in files:
            fpath = f_entry["path"]
            fsummary = f_entry["summary"]
            base_name = Path(fpath).name.lower()
            stem_name = Path(fpath).stem.lower()
            if base_name not in boilerplate and stem_name not in boilerplate:
                file_stems.add(_safe_slug(stem_name, max_slug, "file"))
            f_hash = _sha256_jcs({"repo": repo_slug, "path": fpath})[:hash_prefix]
            f_node_id = f"file::{repo_slug}::{_safe_slug(fpath, max_slug, 'artifact')}_{f_hash}"
            _register_node(
                f_node_id,
                "file_artifact",
                repo_name,
                fpath,
                fsummary,
                float(f_def["confidence_0_100"]),
                float(f_def["signal_strength_0_100"]),
                fresh,
                float(f_def["composability_0_100"]),
                0.0,
                {"path": fpath, "repo_name": repo_name},
                embed_source=f"{repo_name} {fpath} {fsummary}".strip(),
            )
            _register_edge(
                repo_node_id,
                f_node_id,
                "contains_file",
                conf=float(cf_edge["confidence_0_100"]),
                strength=float(cf_edge["signal_strength_0_100"]),
                fresh=fresh,
                comp=float(cf_edge["composability_0_100"]),
                props={"path": fpath},
            )

        # Use-case nodes + solves_use_case edges
        uc_def = child_defs["use_case"]
        su_edge = edge_defs["solves_use_case"]
        for uc_text in use_cases:
            uc_hash = _sha256_jcs({"repo": repo_slug, "use_case": uc_text})[:hash_prefix]
            uc_node_id = f"use_case::{repo_slug}::{_safe_slug(uc_text, max_slug, 'uc')}_{uc_hash}"
            _register_node(
                uc_node_id,
                "use_case",
                repo_name,
                uc_text,
                uc_text,
                float(uc_def["confidence_0_100"]),
                float(uc_def["signal_strength_0_100"]),
                fresh,
                float(uc_def["composability_0_100"]),
                0.0,
                {"repo_name": repo_name},
                embed_source=f"{repo_name} {uc_text}",
            )
            _register_edge(
                repo_node_id,
                uc_node_id,
                "solves_use_case",
                conf=float(su_edge["confidence_0_100"]),
                strength=float(su_edge["signal_strength_0_100"]),
                fresh=fresh,
                comp=float(su_edge["composability_0_100"]),
                props={"use_case": uc_text},
            )

        # Shared domain_cluster nodes + has_domain_affinity edges
        dc_def = child_defs["domain_cluster"]
        da_edge = edge_defs["has_domain_affinity"]
        for topic_slug in topics:
            dc_node_id = f"domain::{topic_slug}"
            _register_node(
                dc_node_id,
                "domain_cluster",
                "",
                topic_slug,
                f"Domain cluster {topic_slug}",
                float(dc_def["confidence_0_100"]),
                float(dc_def["signal_strength_0_100"]),
                float(dc_def["freshness_0_100"]),
                float(dc_def["composability_0_100"]),
                0.0,
                {"domain": topic_slug},
                embed_source=None,
            )
            _register_edge(
                repo_node_id,
                dc_node_id,
                "has_domain_affinity",
                conf=float(da_edge["confidence_0_100"]),
                strength=float(da_edge["signal_strength_0_100"]),
                fresh=fresh,
                comp=float(da_edge["composability_0_100"]),
                props={"domain": topic_slug},
            )

        # Shared surface_primitive nodes + exposes_surface edges
        sp_def = child_defs["surface_primitive"]
        es_edge = edge_defs["exposes_surface"]
        for surf_slug in surfaces:
            sp_node_id = f"surface::{surf_slug}"
            _register_node(
                sp_node_id,
                "surface_primitive",
                "",
                surf_slug,
                f"Execution surface {surf_slug}",
                float(sp_def["confidence_0_100"]),
                float(sp_def["signal_strength_0_100"]),
                float(sp_def["freshness_0_100"]),
                float(sp_def["composability_0_100"]),
                0.0,
                {"surface": surf_slug},
                embed_source=None,
            )
            _register_edge(
                repo_node_id,
                sp_node_id,
                "exposes_surface",
                conf=float(es_edge["confidence_0_100"]),
                strength=float(es_edge["signal_strength_0_100"]),
                fresh=fresh,
                comp=float(es_edge["composability_0_100"]),
                props={"surface": surf_slug},
            )

        uc_purpose_text = f"{desc} {use_cases_joined}".strip() or repo_name
        repo_profiles.append(
            {
                "node_id": repo_node_id,
                "repo_name": repo_name,
                "freshness_0_100": fresh,
                "composability_0_100": nodes_by_id[repo_node_id]["composability_0_100"],
                "full_vec": embed_text_vector(full_embed_text, grid=active_grid),
                "purpose_vec": embed_text_vector(uc_purpose_text, grid=active_grid),
                "topics_set": set(topics),
                "surfaces_set": set(surfaces),
                "file_stems": file_stems,
            }
        )

    # Pairwise composes_with_repo (synergy_0_100) and overlaps_scope_contention (contention_0_100)
    pw = scoring["pairwise_relations"]
    cw_edge = edge_defs["composes_with_repo"]
    oc_edge = edge_defs["overlaps_scope_contention"]
    min_syn = float(pw["min_synergy_edge_threshold_0_100"])
    min_cnt = float(pw["min_contention_edge_threshold_0_100"])
    min_uc_cnt = float(pw["min_use_case_affinity_for_contention_0_100"])

    repo_count = len(repo_profiles)
    i_idx = 0
    while i_idx < repo_count:
        j_idx = i_idx + 1
        while j_idx < repo_count:
            ra = repo_profiles[i_idx]
            rb = repo_profiles[j_idx]
            j_idx += 1

            vec_aff = semantic_affinity_0_100(ra["full_vec"], rb["full_vec"], grid=active_grid)
            purpose_aff = semantic_affinity_0_100(
                ra["purpose_vec"], rb["purpose_vec"], grid=active_grid
            )
            dom_jac = _jaccard_0_100(ra["topics_set"], rb["topics_set"], scale_max)
            surf_jac = _jaccard_0_100(ra["surfaces_set"], rb["surfaces_set"], scale_max)
            stem_jac = _jaccard_0_100(ra["file_stems"], rb["file_stems"], scale_max)

            distinct_surfaces = (ra["surfaces_set"] ^ rb["surfaces_set"])
            complementarity = (
                scale_max
                if (distinct_surfaces and (ra["topics_set"] & rb["topics_set"]))
                else (
                    (float(ra["composability_0_100"]) + float(rb["composability_0_100"]))
                    / (1.0 + 1.0)
                )
            )

            raw_contention = (
                (purpose_aff * float(pw["contention_use_case_vec_weight"]))
                + (vec_aff * float(pw["contention_repo_vec_weight"]))
                + (surf_jac * float(pw["contention_surface_overlap_weight"]))
                + (stem_jac * float(pw["contention_file_stem_overlap_weight"]))
            )
            contention_val = (
                _clamp_analog(raw_contention, active_grid)
                if purpose_aff >= min_uc_cnt
                else 0.0
            )

            raw_synergy = (
                (dom_jac * float(pw["synergy_domain_weight"]))
                + (vec_aff * float(pw["synergy_vector_weight"]))
                + (complementarity * float(pw["synergy_complementarity_weight"]))
                - (contention_val * float(pw["synergy_duplicate_dampener"]))
            )
            synergy_val = _clamp_analog(raw_synergy, active_grid)
            pair_fresh = (float(ra["freshness_0_100"]) + float(rb["freshness_0_100"])) / (1.0 + 1.0)
            pair_comp = (
                float(ra["composability_0_100"]) + float(rb["composability_0_100"])
            ) / (1.0 + 1.0)
            shared_domains = sorted(ra["topics_set"] & rb["topics_set"])

            if synergy_val >= min_syn:
                for src_p, tgt_p in ((ra, rb), (rb, ra)):
                    _register_edge(
                        src_p["node_id"],
                        tgt_p["node_id"],
                        "composes_with_repo",
                        conf=float(cw_edge["confidence_0_100"]),
                        strength=float(cw_edge["signal_strength_0_100"]),
                        fresh=pair_fresh,
                        comp=pair_comp,
                        synergy=synergy_val,
                        contention=contention_val,
                        props={
                            "peer_repo": tgt_p["repo_name"],
                            "shared_domains": shared_domains,
                            "vector_affinity_0_100": vec_aff,
                        },
                    )

            if contention_val >= min_cnt:
                nodes_by_id[ra["node_id"]]["contention_0_100"] = max(
                    float(nodes_by_id[ra["node_id"]]["contention_0_100"]),
                    contention_val,
                )
                nodes_by_id[rb["node_id"]]["contention_0_100"] = max(
                    float(nodes_by_id[rb["node_id"]]["contention_0_100"]),
                    contention_val,
                )
                for src_p, tgt_p in ((ra, rb), (rb, ra)):
                    _register_edge(
                        src_p["node_id"],
                        tgt_p["node_id"],
                        "overlaps_scope_contention",
                        conf=float(oc_edge["confidence_0_100"]),
                        strength=float(oc_edge["signal_strength_0_100"]),
                        fresh=pair_fresh,
                        comp=pair_comp,
                        synergy=synergy_val,
                        contention=contention_val,
                        props={
                            "peer_repo": tgt_p["repo_name"],
                            "purpose_affinity_0_100": purpose_aff,
                            "surface_overlap_0_100": surf_jac,
                            "file_stem_overlap_0_100": stem_jac,
                        },
                    )
        i_idx += 1

    ordered_nodes = [nodes_by_id[k] for k in sorted(nodes_by_id)]
    ordered_edges = sorted(edges_list, key=lambda e: str(e["edge_id"]))
    ordered_vectors = sorted(vectors_list, key=lambda v: str(v["vector_id"]))

    node_counts_by_type: dict[str, int] = {}
    for node in ordered_nodes:
        nt = str(node["node_type"])
        node_counts_by_type[nt] = node_counts_by_type.get(nt, 0) + 1

    edge_counts_by_type: dict[str, int] = {}
    for edge in ordered_edges:
        et = str(edge["edge_type"])
        edge_counts_by_type[et] = edge_counts_by_type.get(et, 0) + 1

    default_usable_conf = _clamp_analog(
        float(active_grid["epistemic_defaults"]["default_usable_confidence_0_100"]),
        active_grid,
    )
    avg_repo_conf = (
        _clamp_analog(
            sum(
                float(n["confidence_0_100"])
                for n in ordered_nodes
                if n["node_type"] == "repository"
            )
            / float(repo_count),
            active_grid,
        )
        if repo_count > 0
        else 0.0
    )

    receipt_core: dict[str, Any] = {
        "schema_id": str(active_grid["build_receipt_schema_id"]),
        "vector_dimensions": vec_dim,
        "default_usable_confidence_0_100": default_usable_conf,
        "mean_repository_confidence_0_100": avg_repo_conf,
        "repository_count": repo_count,
        "vector_count": len(ordered_vectors),
        "node_count": len(ordered_nodes),
        "edge_count": len(ordered_edges),
        "node_counts_by_type": dict(sorted(node_counts_by_type.items())),
        "edge_counts_by_type": dict(sorted(edge_counts_by_type.items())),
        "node_ids_sha256": _sha256_jcs(
            {"nodes": [(n["node_id"], n["confidence_0_100"], n["contention_0_100"]) for n in ordered_nodes]}
        ),
        "edge_ids_sha256": _sha256_jcs(
            {"edges": [(e["edge_id"], e["synergy_0_100"], e["contention_0_100"]) for e in ordered_edges]}
        ),
    }
    build_sha256 = _sha256_jcs(receipt_core)

    target_db = Path(db_path)
    target_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_db))
    try:
        _init_portfolio_schema(conn)
        conn.executemany(
            """
            INSERT INTO portfolio_graph_nodes (
                node_id, node_type, repo_name, label, summary,
                confidence_0_100, signal_strength_0_100, freshness_0_100,
                composability_0_100, contention_0_100, properties_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    n["node_id"],
                    n["node_type"],
                    n["repo_name"],
                    n["label"],
                    n["summary"],
                    n["confidence_0_100"],
                    n["signal_strength_0_100"],
                    n["freshness_0_100"],
                    n["composability_0_100"],
                    n["contention_0_100"],
                    json.dumps(n["properties"], sort_keys=True),
                )
                for n in ordered_nodes
            ],
        )
        conn.executemany(
            """
            INSERT INTO portfolio_graph_edges (
                edge_id, source_node_id, target_node_id, edge_type,
                confidence_0_100, signal_strength_0_100, freshness_0_100,
                composability_0_100, synergy_0_100, contention_0_100, properties_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    e["edge_id"],
                    e["source_node_id"],
                    e["target_node_id"],
                    e["edge_type"],
                    e["confidence_0_100"],
                    e["signal_strength_0_100"],
                    e["freshness_0_100"],
                    e["composability_0_100"],
                    e["synergy_0_100"],
                    e["contention_0_100"],
                    json.dumps(e["properties"], sort_keys=True),
                )
                for e in ordered_edges
            ],
        )
        conn.executemany(
            """
            INSERT INTO portfolio_vectors (
                vector_id, node_id, node_type, repo_name, title, embed_text,
                dimensions, vector_blob, vector_json,
                confidence_0_100, signal_strength_0_100, freshness_0_100
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    v["vector_id"],
                    v["node_id"],
                    v["node_type"],
                    v["repo_name"],
                    v["title"],
                    v["embed_text"],
                    v["dimensions"],
                    _pack_vector_blob(v["vector"]),
                    json.dumps(v["vector"]),
                    v["confidence_0_100"],
                    v["signal_strength_0_100"],
                    v["freshness_0_100"],
                )
                for v in ordered_vectors
            ],
        )
        conn.executemany(
            """
            INSERT INTO portfolio_fts (
                node_id, node_type, repo_name, title, body_text,
                topics_text, use_cases_text, files_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            fts_rows,
        )
        conn.executemany(
            "INSERT INTO portfolio_brain_meta (meta_key, meta_value) VALUES (?, ?)",
            [
                ("schema_id", str(active_grid["build_receipt_schema_id"])),
                ("vector_dimensions", str(vec_dim)),
                ("repository_count", str(repo_count)),
                ("build_sha256", build_sha256),
            ],
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "db_path": str(target_db),
        **receipt_core,
        "build_sha256": build_sha256,
    }


def query_portfolio_org_brain(
    db_path: str | Path,
    query_text: str,
    *,
    top_k: int | None = None,
    min_confidence_0_100: float | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run hybrid 384-d cosine + FTS5 BM25 RRF retrieval and 1-hop typed property graph expansion."""
    active_grid = dict(grid) if grid is not None else load_portfolio_brain_grid()
    clean_query = str(query_text or "").strip()
    if not clean_query:
        raise ValueError("query_text must be a non-empty string")

    firewall = SecretFirewallGate()
    scan = firewall.scan_text(clean_query, location="query_text")
    if not scan.passed:
        detail = "; ".join(f.message for f in scan.findings)
        raise ValueError(f"SecretFirewallGate blocked portfolio query: {detail}")

    target_db = Path(db_path)
    if not target_db.is_file():
        raise FileNotFoundError(f"Portfolio Org Brain SQLite database not found: {target_db}")

    ret_cfg = active_grid["retrieval"]
    scale_max = float(active_grid["limits"]["analog_max"])
    vec_dim = int(active_grid["vector"]["dimensions"])

    max_k = int(ret_cfg["max_top_k"])
    raw_k = int(top_k) if top_k is not None else int(ret_cfg["default_top_k"])
    eff_k = max(1, min(max_k, raw_k))
    default_usable_conf = _clamp_analog(
        float(
            ret_cfg.get(
                "default_usable_confidence_0_100",
                active_grid["epistemic_defaults"]["default_usable_confidence_0_100"],
            )
        ),
        active_grid,
    )
    eff_min_conf = _clamp_analog(
        float(min_confidence_0_100)
        if min_confidence_0_100 is not None
        else default_usable_conf,
        active_grid,
    )

    q_vec = embed_text_vector(clean_query, grid=active_grid)

    conn = sqlite3.connect(str(target_db))
    conn.row_factory = sqlite3.Row
    try:
        repo_rows = conn.execute(
            """
            SELECT node_id, repo_name, label, summary, confidence_0_100,
                   signal_strength_0_100, freshness_0_100, composability_0_100,
                   contention_0_100, properties_json
            FROM portfolio_graph_nodes
            WHERE node_type = 'repository'
            ORDER BY node_id ASC
            """
        ).fetchall()

        vec_rows = conn.execute(
            "SELECT node_id, node_type, repo_name, title, vector_blob FROM portfolio_vectors"
        ).fetchall()
        vec_affinity_by_node: dict[str, float] = {}
        child_best_vec_by_repo: dict[str, float] = {}
        for vrow in vec_rows:
            unpacked = _unpack_vector_blob(bytes(vrow["vector_blob"]))
            aff = semantic_affinity_0_100(q_vec, unpacked, grid=active_grid)
            nid = str(vrow["node_id"])
            vec_affinity_by_node[nid] = aff
            if str(vrow["node_type"]) != "repository":
                rname = str(vrow["repo_name"])
                if aff > child_best_vec_by_repo.get(rname, 0.0):
                    child_best_vec_by_repo[rname] = aff

        # FTS5 BM25 lexical search
        q_tokens = _TOKEN_RE.findall(clean_query.lower())[
            : int(ret_cfg["max_query_fts_tokens"])
        ]
        fts_rank_by_node: dict[str, int] = {}
        fts_score_by_node: dict[str, float] = {}
        if q_tokens:
            fts_expr = " OR ".join(f'"{tok}"*' for tok in q_tokens)
            fts_hits = conn.execute(
                """
                SELECT node_id, bm25(portfolio_fts) AS bm25_raw
                FROM portfolio_fts
                WHERE portfolio_fts MATCH ?
                ORDER BY bm25_raw ASC
                """,
                (fts_expr,),
            ).fetchall()
            bm25_scale = float(ret_cfg["bm25_saturation_scale"])
            bm25_base = float(ret_cfg["lexical_match_base_bm25"])
            for idx, fhit in enumerate(fts_hits):
                fnid = str(fhit["node_id"])
                fts_rank_by_node[fnid] = idx + 1
                pos_bm25 = max(0.0, -float(fhit["bm25_raw"])) + bm25_base
                norm_bm25 = (pos_bm25 / (pos_bm25 + bm25_scale)) * scale_max
                fts_score_by_node[fnid] = _clamp_analog(norm_bm25, active_grid)

        child_boost_w = float(ret_cfg["child_vector_boost_weight"])
        repo_vec_scored: list[tuple[str, float]] = []
        for rrow in repo_rows:
            rnid = str(rrow["node_id"])
            rname = str(rrow["repo_name"])
            direct_vec = vec_affinity_by_node.get(rnid, 0.0)
            child_vec = child_best_vec_by_repo.get(rname, 0.0)
            eff_vec = max(direct_vec, (direct_vec * (1.0 - child_boost_w)) + (child_vec * child_boost_w))
            repo_vec_scored.append((rnid, _clamp_analog(eff_vec, active_grid)))

        repo_vec_scored.sort(key=lambda pair: (-pair[1], pair[0]))
        vec_rank_by_node = {rnid: idx + 1 for idx, (rnid, _) in enumerate(repo_vec_scored)}
        eff_vec_by_node = dict(repo_vec_scored)

        rrf_k = float(ret_cfg["rrf_k"])
        w_v_rrf = float(ret_cfg["vector_rrf_weight"])
        w_l_rrf = float(ret_cfg["lexical_rrf_weight"])
        max_possible_rrf = (w_v_rrf + w_l_rrf) / (rrf_k + 1.0)

        scored_candidates: list[dict[str, Any]] = []
        for rrow in repo_rows:
            rnid = str(rrow["node_id"])
            v_rank = vec_rank_by_node[rnid]
            v_aff = eff_vec_by_node[rnid]
            l_rank = fts_rank_by_node.get(rnid)
            l_score = fts_score_by_node.get(rnid, 0.0)

            rrf_raw = (w_v_rrf / (rrf_k + float(v_rank))) + (
                (w_l_rrf / (rrf_k + float(l_rank))) if l_rank is not None else 0.0
            )
            rrf_0_100 = _clamp_analog((rrf_raw / max_possible_rrf) * scale_max, active_grid)
            node_conf = float(rrow["confidence_0_100"])

            retrieval_conf = _clamp_analog(
                (rrf_0_100 * float(ret_cfg["blend_rrf_weight"]))
                + (v_aff * float(ret_cfg["blend_vector_weight"]))
                + (l_score * float(ret_cfg["blend_lexical_weight"]))
                + (node_conf * float(ret_cfg["blend_node_confidence_weight"])),
                active_grid,
            )
            if retrieval_conf < eff_min_conf:
                continue

            props = json.loads(str(rrow["properties_json"]))
            sig_strength = float(rrow["signal_strength_0_100"])
            freshness = float(rrow["freshness_0_100"])
            composability = float(rrow["composability_0_100"])
            contention = float(rrow["contention_0_100"])
            scored_candidates.append(
                {
                    "node_id": rnid,
                    "repo_name": str(rrow["repo_name"]),
                    "description": str(rrow["summary"]),
                    "url": str(props.get("url") or ""),
                    "language": str(props.get("language") or ""),
                    "confidence_0_100": retrieval_conf,
                    "retrieval_confidence_0_100": retrieval_conf,
                    "node_confidence_0_100": node_conf,
                    "semantic_affinity_0_100": v_aff,
                    "vector_affinity_0_100": v_aff,
                    "lexical_affinity_0_100": l_score,
                    "lexical_bm25_0_100": l_score,
                    "rrf_score_0_100": rrf_0_100,
                    "signal_strength_0_100": sig_strength,
                    "freshness_0_100": freshness,
                    "composability_0_100": composability,
                    "contention_0_100": contention,
                    "analog_confidence_vector": {
                        "confidence_0_100": retrieval_conf,
                        "semantic_affinity_0_100": v_aff,
                        "lexical_affinity_0_100": l_score,
                        "signal_strength_0_100": sig_strength,
                        "freshness_0_100": freshness,
                        "contention_0_100": contention,
                    },
                }
            )

        scored_candidates.sort(
            key=lambda item: (
                -float(item["retrieval_confidence_0_100"]),
                -float(item["vector_affinity_0_100"]),
                str(item["repo_name"]),
            )
        )
        top_results = scored_candidates[:eff_k]

        max_f_res = int(ret_cfg["max_files_per_result"])
        max_uc_res = int(ret_cfg["max_use_cases_per_result"])
        max_rel_res = int(ret_cfg["max_related_repos_per_result"])

        # 1-hop typed property graph expansion for each matched repository
        for res in top_results:
            rnid = str(res["node_id"])
            edge_rows = conn.execute(
                """
                SELECT e.edge_type, e.target_node_id, e.confidence_0_100,
                       e.synergy_0_100, e.contention_0_100, e.properties_json,
                       n.node_type AS target_type, n.repo_name AS target_repo,
                       n.label AS target_label, n.summary AS target_summary
                FROM portfolio_graph_edges e
                JOIN portfolio_graph_nodes n ON n.node_id = e.target_node_id
                WHERE e.source_node_id = ?
                """,
                (rnid,),
            ).fetchall()

            files_exp: list[dict[str, Any]] = []
            ucs_exp: list[dict[str, Any]] = []
            domains_exp: list[str] = []
            surfaces_exp: list[str] = []
            composing_exp: list[dict[str, Any]] = []
            overlapping_exp: list[dict[str, Any]] = []

            for erow in edge_rows:
                etype = str(erow["edge_type"])
                tnid = str(erow["target_node_id"])
                t_aff = vec_affinity_by_node.get(tnid, 0.0)
                e_props = json.loads(str(erow["properties_json"]))

                if etype == "contains_file":
                    files_exp.append(
                        {
                            "path": str(erow["target_label"]),
                            "summary": str(erow["target_summary"]),
                            "query_affinity_0_100": t_aff,
                            "confidence_0_100": float(erow["confidence_0_100"]),
                        }
                    )
                elif etype == "solves_use_case":
                    ucs_exp.append(
                        {
                            "use_case": str(erow["target_label"]),
                            "query_affinity_0_100": t_aff,
                            "confidence_0_100": float(erow["confidence_0_100"]),
                        }
                    )
                elif etype == "has_domain_affinity":
                    domains_exp.append(str(erow["target_label"]))
                elif etype == "exposes_surface":
                    surfaces_exp.append(str(erow["target_label"]))
                elif etype == "composes_with_repo":
                    composing_exp.append(
                        {
                            "repo_name": str(erow["target_repo"]),
                            "node_id": tnid,
                            "synergy_0_100": float(erow["synergy_0_100"]),
                            "confidence_0_100": float(erow["confidence_0_100"]),
                            "shared_domains": list(e_props.get("shared_domains") or []),
                        }
                    )
                elif etype == "overlaps_scope_contention":
                    overlapping_exp.append(
                        {
                            "repo_name": str(erow["target_repo"]),
                            "node_id": tnid,
                            "contention_0_100": float(erow["contention_0_100"]),
                            "confidence_0_100": float(erow["confidence_0_100"]),
                            "purpose_affinity_0_100": float(
                                e_props.get("purpose_affinity_0_100", 0.0)
                            ),
                        }
                    )

            files_exp.sort(key=lambda x: (-float(x["query_affinity_0_100"]), str(x["path"])))
            ucs_exp.sort(key=lambda x: (-float(x["query_affinity_0_100"]), str(x["use_case"])))
            composing_exp.sort(key=lambda x: (-float(x["synergy_0_100"]), str(x["repo_name"])))
            overlapping_exp.sort(
                key=lambda x: (-float(x["contention_0_100"]), str(x["repo_name"]))
            )

            res["relevant_files"] = files_exp[:max_f_res]
            res["use_cases"] = ucs_exp[:max_uc_res]
            res["domains"] = sorted(domains_exp)
            res["surfaces"] = sorted(surfaces_exp)
            res["composing_repos"] = composing_exp[:max_rel_res]
            res["overlapping_repos"] = overlapping_exp[:max_rel_res]
    finally:
        conn.close()

    receipt_core: dict[str, Any] = {
        "schema_id": str(active_grid["query_receipt_schema_id"]),
        "query_text": clean_query,
        "vector_dimensions": vec_dim,
        "top_k": eff_k,
        "default_usable_confidence_0_100": default_usable_conf,
        "min_confidence_0_100": eff_min_conf,
        "result_count": len(top_results),
        "results": top_results,
    }
    query_sha256 = _sha256_jcs(receipt_core)
    return {
        **receipt_core,
        "query_sha256": query_sha256,
    }
