"""Grid-governed 100K+ question-set factory and closed-loop analog adaptation engine.

Generates deterministic, multi-probe question sets (explicit, implicit, and falsifier)
across universal orthogonal axes, indexes them in SQLite FTS5, ingests append-only
0-100 analog answers, computes inter-role contention, adaptively prioritizes follow-up
interviews by expected information gain, and exports portable interview packs and an
offline interactive explorer. Zero binary yes/no verdicts. Zero local model calls.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import html
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

from .analog_tagging import _load_json_object, _resolve_config_file
from .situation_matrix import load_situation_axes

_GRID_FILE = "question_set_factory_grid.json"
_FAMILIES_FILE = "question_set_families.json"
_GRID_ENV = "ORG_BRAIN_QSET_GRID_PATH"
_FAMILIES_ENV = "ORG_BRAIN_QSET_FAMILIES_PATH"


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clamp(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def _round_score(value: float, grid: dict[str, Any]) -> float:
    scale = grid["scale"]
    clamped = _clamp(float(value), float(scale["min"]), float(scale["max"]))
    return round(clamped, int(scale["rounding_digits"]))


def _labelize(raw_id: str) -> str:
    return raw_id.replace("_", " ").strip()


def load_factory_grid(path: Path | None = None) -> dict[str, Any]:
    return _load_json_object(
        _resolve_config_file(_GRID_FILE, _GRID_ENV, path),
        ("schema_id", "scale", "factory_defaults", "stride_primes", "analog_thresholds", "gain_weights"),
    )


def load_families_catalog(path: Path | None = None) -> dict[str, Any]:
    return _load_json_object(
        _resolve_config_file(_FAMILIES_FILE, _FAMILIES_ENV, path),
        ("schema_id", "question_families", "lifecycle_stages", "system_topologies"),
    )


def compute_universe_summary(
    axes: dict[str, Any] | None = None,
    catalog: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ax = axes or load_situation_axes()
    cat = catalog or load_families_catalog()
    roles_n = len(ax["roles"])
    personalities_n = len(ax["personalities"])
    stacks_n = len(ax["tech_stacks"])
    situations_n = len(ax["situations"])
    orgs_n = len(ax["org_profiles"])
    stages_n = len(cat["lifecycle_stages"])
    topologies_n = len(cat["system_topologies"])
    families_n = len(cat["question_families"])
    total_universe = (
        roles_n
        * personalities_n
        * stacks_n
        * situations_n
        * orgs_n
        * stages_n
        * topologies_n
        * families_n
    )
    return {
        "schema_id": "universal.question_set_universe.v1",
        "roles_count": roles_n,
        "personalities_count": personalities_n,
        "tech_stacks_count": stacks_n,
        "situations_count": situations_n,
        "org_profiles_count": orgs_n,
        "lifecycle_stages_count": stages_n,
        "system_topologies_count": topologies_n,
        "question_families_count": families_n,
        "total_addressable_question_sets": total_universe,
    }


def _digest_set_id(key: str, grid: dict[str, Any]) -> str:
    digest_bytes = int(grid["factory_defaults"]["id_digest_bytes"])
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[: digest_bytes + digest_bytes]
    return f"qset_{digest}"


def synthesize_question_set(
    index: int,
    axes: dict[str, Any],
    catalog: dict[str, Any],
    grid: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically materialize one structured multi-probe question set."""
    strides = grid["stride_primes"]
    roles = axes["roles"]
    personalities = axes["personalities"]
    stacks = axes["tech_stacks"]
    situations = axes["situations"]
    orgs = axes["org_profiles"]
    stages = catalog["lifecycle_stages"]
    topologies = catalog["system_topologies"]
    families = catalog["question_families"]

    dims = (
        len(families),
        len(stages),
        len(topologies),
        len(orgs),
        len(personalities),
        len(stacks),
        len(situations),
        len(roles),
    )
    universe = math.prod(dims)
    mult = int(strides["perm_multiplier"])
    while math.gcd(mult, universe) != 1:
        mult += 1
    offset = int(strides["perm_offset"])
    code = (index * mult + offset) % universe

    # Bijective mixed-radix unpacking: zero collisions across the full universe.
    code, fam_i = divmod(code, len(families))
    code, stage_i = divmod(code, len(stages))
    code, topo_i = divmod(code, len(topologies))
    code, org_i = divmod(code, len(orgs))
    code, pers_i = divmod(code, len(personalities))
    code, stack_i = divmod(code, len(stacks))
    code, sit_i = divmod(code, len(situations))
    _, role_i = divmod(code, len(roles))

    # Stratify small-prefix sweeps cleanly across the larger axes via prime rotation.
    min_prime = int(strides["min_coprime_prime"])
    role_pick = (role_i + index) % len(roles)
    sit_pick = (sit_i + index * min_prime) % len(situations)
    stack_pick = (stack_i + index) % len(stacks)
    pers_pick = (pers_i + index * min_prime) % len(personalities)
    org_pick = (org_i + index) % len(orgs)

    role = roles[role_pick]
    personality = personalities[pers_pick]
    stack = stacks[stack_pick]
    situation = situations[sit_pick]
    org = orgs[org_pick]
    stage = stages[stage_i]
    topology = topologies[topo_i]
    family = families[fam_i]

    role_id = role["id"]
    ctx_key = "|".join(
        [
            role_id,
            personality["id"],
            stack["id"],
            situation["id"],
            org["id"],
            stage["id"],
            topology["id"],
            family["id"],
        ]
    )
    set_id = _digest_set_id(ctx_key, grid)
    fmt = {
        "org_label": org["label"],
        "stage_label": stage["label"],
        "topology_label": topology["label"],
        "stack_label": stack["label"],
        "situation_label": situation["label"],
        "role_id": _labelize(role_id),
        "personality_label": personality["label"],
    }
    explicit_probe = family["explicit_template"].format(**fmt)
    implicit_probe = family["implicit_template"].format(**fmt)
    falsifier_probe = family["falsifier_template"].format(**fmt)

    weights = grid["gain_weights"]
    base_priority = (
        float(family["base_priority_0_100"]) * float(weights["base_priority_weight"])
        + float(situation["severity_0_100"]) * float(weights["severity_weight"])
        + float(topology["coupling_pressure_0_100"]) * float(weights["topology_pressure_weight"])
        + float(stage["pressure_0_100"]) * float(weights["topology_pressure_weight"])
        + (float(weights["org_situation_match_bonus"]) if situation["id"] in org["key_situations"] else 0.0)
        + (float(weights["org_stack_match_bonus"]) if stack["id"] in org["preferred_stacks"] else 0.0)
        + (float(weights["org_role_match_bonus"]) if role_id in org["key_roles"] else 0.0)
        + (float(weights["stage_focus_bonus"]) if family["id"] in stage["focus_families"] else 0.0)
    )
    priority_score = _round_score(base_priority, grid)

    return {
        "set_id": set_id,
        "seq_index": index,
        "context_key": ctx_key,
        "family_id": family["id"],
        "family_label": family["label"],
        "primary_axis": family["primary_axis"],
        "org_profile_id": org["id"],
        "stage_id": stage["id"],
        "topology_id": topology["id"],
        "role_id": role_id,
        "personality_id": personality["id"],
        "stack_id": stack["id"],
        "situation_id": situation["id"],
        "priority_0_100": priority_score,
        "severity_0_100": _round_score(float(situation["severity_0_100"]), grid),
        "explicit_probe": explicit_probe,
        "implicit_probe": implicit_probe,
        "falsifier_probe": falsifier_probe,
        "evidence_artifacts": json.dumps(family["evidence_artifacts"], sort_keys=True),
        "routing_tags": json.dumps(family["routing_tags"], sort_keys=True),
        "follow_up_low_conf": family["follow_up_low_conf"],
        "follow_up_contention": family["follow_up_contention"],
    }


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS catalog_meta (
            meta_key TEXT PRIMARY KEY,
            meta_value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS question_sets (
            set_id TEXT PRIMARY KEY,
            seq_index INTEGER NOT NULL,
            context_key TEXT NOT NULL,
            family_id TEXT NOT NULL,
            org_profile_id TEXT NOT NULL,
            stage_id TEXT NOT NULL,
            topology_id TEXT NOT NULL,
            role_id TEXT NOT NULL,
            personality_id TEXT NOT NULL,
            stack_id TEXT NOT NULL,
            situation_id TEXT NOT NULL,
            priority_0_100 REAL NOT NULL,
            severity_0_100 REAL NOT NULL,
            explicit_probe TEXT NOT NULL,
            implicit_probe TEXT NOT NULL,
            falsifier_probe TEXT NOT NULL,
            evidence_artifacts TEXT NOT NULL,
            routing_tags TEXT NOT NULL,
            follow_up_low_conf TEXT NOT NULL,
            follow_up_contention TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_qsets_family ON question_sets(family_id);
        CREATE INDEX IF NOT EXISTS idx_qsets_org_stage ON question_sets(org_profile_id, stage_id);
        CREATE INDEX IF NOT EXISTS idx_qsets_stack ON question_sets(stack_id);
        CREATE INDEX IF NOT EXISTS idx_qsets_priority ON question_sets(priority_0_100 DESC);

        CREATE VIRTUAL TABLE IF NOT EXISTS question_sets_fts USING fts5(
            set_id UNINDEXED,
            family_id,
            org_profile_id,
            stage_id,
            topology_id,
            role_id,
            stack_id,
            situation_id,
            explicit_probe,
            implicit_probe,
            falsifier_probe,
            routing_tags
        );

        CREATE TABLE IF NOT EXISTS answer_events (
            event_id TEXT PRIMARY KEY,
            org_id TEXT NOT NULL,
            set_id TEXT NOT NULL,
            respondent_role TEXT NOT NULL,
            answer_summary TEXT NOT NULL,
            confidence_0_100 REAL NOT NULL,
            strength_0_100 REAL NOT NULL,
            freshness_0_100 REAL NOT NULL,
            evidence_refs_json TEXT NOT NULL,
            recorded_at_utc TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_ans_org_set ON answer_events(org_id, set_id);

        CREATE TABLE IF NOT EXISTS org_adaptation_state (
            org_id TEXT NOT NULL,
            set_id TEXT NOT NULL,
            family_id TEXT NOT NULL,
            answer_count INTEGER NOT NULL,
            distinct_roles INTEGER NOT NULL,
            mean_confidence_0_100 REAL NOT NULL,
            mean_strength_0_100 REAL NOT NULL,
            mean_freshness_0_100 REAL NOT NULL,
            contention_0_100 REAL NOT NULL,
            is_verified INTEGER NOT NULL,
            needs_followup INTEGER NOT NULL,
            updated_at_utc TEXT NOT NULL,
            PRIMARY KEY (org_id, set_id)
        );
        """
    )


def build_question_set_catalog(
    db_path: Path,
    target_sets: int | None = None,
    grid_path: Path | None = None,
    families_path: Path | None = None,
    axes_path: Path | None = None,
) -> dict[str, Any]:
    """Stream deterministic multi-probe question sets into a SQLite FTS5 catalog."""
    grid = load_factory_grid(grid_path)
    catalog = load_families_catalog(families_path)
    axes = load_situation_axes(axes_path)
    defaults = grid["factory_defaults"]
    goal = int(target_sets if target_sets is not None else defaults["default_target_sets"])
    max_allowed = int(defaults["max_target_sets"])
    goal = max(1, min(goal, max_allowed))
    batch_size = int(defaults["batch_insert_size"])
    probes_per_set = int(defaults["probes_per_set"])

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        pragmas = grid["sqlite_build_pragmas"]
        conn.execute(f"PRAGMA journal_mode={pragmas['journal_mode']}")
        conn.execute(f"PRAGMA synchronous={pragmas['synchronous']}")
        conn.execute(f"PRAGMA temp_store={pragmas['temp_store']}")
        conn.execute(f"PRAGMA cache_size={int(pragmas['cache_size'])}")
        _init_schema(conn)

        seen_ids: set[str] = set()
        batch_rows: list[tuple[Any, ...]] = []
        batch_fts: list[tuple[Any, ...]] = []
        inserted = 0
        cursor_idx = 0
        while inserted < goal:
            rec = synthesize_question_set(cursor_idx, axes, catalog, grid)
            cursor_idx += 1
            sid = rec["set_id"]
            if sid in seen_ids:
                continue
            seen_ids.add(sid)
            batch_rows.append(
                (
                    sid,
                    rec["seq_index"],
                    rec["context_key"],
                    rec["family_id"],
                    rec["org_profile_id"],
                    rec["stage_id"],
                    rec["topology_id"],
                    rec["role_id"],
                    rec["personality_id"],
                    rec["stack_id"],
                    rec["situation_id"],
                    rec["priority_0_100"],
                    rec["severity_0_100"],
                    rec["explicit_probe"],
                    rec["implicit_probe"],
                    rec["falsifier_probe"],
                    rec["evidence_artifacts"],
                    rec["routing_tags"],
                    rec["follow_up_low_conf"],
                    rec["follow_up_contention"],
                )
            )
            batch_fts.append(
                (
                    sid,
                    rec["family_id"],
                    rec["org_profile_id"],
                    rec["stage_id"],
                    rec["topology_id"],
                    rec["role_id"],
                    rec["stack_id"],
                    rec["situation_id"],
                    rec["explicit_probe"],
                    rec["implicit_probe"],
                    rec["falsifier_probe"],
                    rec["routing_tags"],
                )
            )
            inserted += 1
            if len(batch_rows) >= batch_size:
                conn.executemany(
                    "INSERT INTO question_sets VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    batch_rows,
                )
                conn.executemany(
                    "INSERT INTO question_sets_fts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    batch_fts,
                )
                batch_rows.clear()
                batch_fts.clear()

        if batch_rows:
            conn.executemany(
                "INSERT INTO question_sets VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                batch_rows,
            )
            conn.executemany(
                "INSERT INTO question_sets_fts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                batch_fts,
            )

        universe = compute_universe_summary(axes, catalog)
        meta_rows = [
            ("schema_id", "universal.question_set_catalog.v1"),
            ("created_at_utc", _utc_now()),
            ("question_sets_indexed", str(inserted)),
            ("total_probes_indexed", str(inserted * probes_per_set)),
            ("theoretical_universe", str(universe["total_addressable_question_sets"])),
            ("grid_id", str(grid["grid_id"])),
        ]
        conn.executemany("INSERT OR REPLACE INTO catalog_meta VALUES (?,?)", meta_rows)
        conn.commit()
    finally:
        conn.close()

    coverage = inspect_catalog_coverage(db_path)
    return {
        "schema_id": "universal.question_set_build_receipt.v1",
        "db_path": str(db_path),
        "bytes": db_path.stat().st_size,
        "question_sets_indexed": inserted,
        "total_probes_indexed": inserted * probes_per_set,
        "universe": universe,
        "coverage": coverage,
    }


def inspect_catalog_coverage(db_path: Path) -> dict[str, int]:
    conn = sqlite3.connect(str(db_path))
    try:
        cols = [
            "family_id",
            "org_profile_id",
            "stage_id",
            "topology_id",
            "role_id",
            "personality_id",
            "stack_id",
            "situation_id",
        ]
        out: dict[str, int] = {}
        for col in cols:
            row = conn.execute(f"SELECT COUNT(DISTINCT {col}) FROM question_sets").fetchone()
            out[col] = int(row[0]) if row else 0
        return out
    finally:
        conn.close()


def search_question_sets(
    db_path: Path,
    query: str,
    org_profile_id: str | None = None,
    family_id: str | None = None,
    stage_id: str | None = None,
    limit: int | None = None,
    grid_path: Path | None = None,
) -> list[dict[str, Any]]:
    grid = load_factory_grid(grid_path)
    max_rows = int(limit if limit is not None else grid["factory_defaults"]["fts_default_limit"])
    clauses = ["question_sets_fts MATCH ?"]
    params: list[Any] = [query]
    if org_profile_id:
        clauses.append("q.org_profile_id = ?")
        params.append(org_profile_id)
    if family_id:
        clauses.append("q.family_id = ?")
        params.append(family_id)
    if stage_id:
        clauses.append("q.stage_id = ?")
        params.append(stage_id)
    params.append(max_rows)
    where_sql = " AND ".join(clauses)
    sql = f"""
        SELECT q.set_id, q.family_id, q.org_profile_id, q.stage_id, q.topology_id,
               q.role_id, q.personality_id, q.stack_id, q.situation_id,
               q.priority_0_100, q.explicit_probe, q.implicit_probe, q.falsifier_probe,
               q.evidence_artifacts, q.routing_tags, bm25(question_sets_fts) AS rank_score
        FROM question_sets_fts
        JOIN question_sets q ON q.set_id = question_sets_fts.set_id
        WHERE {where_sql}
        ORDER BY rank_score ASC, q.priority_0_100 DESC
        LIMIT ?
    """
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(sql, params).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["evidence_artifacts"] = json.loads(item["evidence_artifacts"])
            item["routing_tags"] = json.loads(item["routing_tags"])
            results.append(item)
        return results
    finally:
        conn.close()


def ingest_analog_answer(
    db_path: Path,
    org_id: str,
    set_id: str,
    respondent_role: str,
    answer_summary: str,
    confidence_0_100: float,
    strength_0_100: float,
    freshness_0_100: float,
    evidence_refs: list[str] | None = None,
    grid_path: Path | None = None,
) -> dict[str, Any]:
    """Append an immutable 0-100 analog answer and update contention/readiness state."""
    grid = load_factory_grid(grid_path)
    thresholds = grid["analog_thresholds"]
    conf = _round_score(confidence_0_100, grid)
    strength = _round_score(strength_0_100, grid)
    fresh = _round_score(freshness_0_100, grid)
    now = _utc_now()
    refs_json = json.dumps(list(evidence_refs or []), sort_keys=True)
    digest_bytes = int(grid["factory_defaults"]["id_digest_bytes"])
    raw_key = f"{org_id}|{set_id}|{respondent_role}|{now}|{answer_summary}"
    event_id = f"ans_{hashlib.sha256(raw_key.encode('utf-8')).hexdigest()[: digest_bytes + digest_bytes]}"

    conn = sqlite3.connect(str(db_path))
    try:
        qrow = conn.execute(
            "SELECT family_id, follow_up_low_conf, follow_up_contention FROM question_sets WHERE set_id = ?",
            (set_id,),
        ).fetchone()
        if not qrow:
            raise KeyError(f"Unknown set_id: {set_id}")
        family_id, fu_low_conf, fu_contention = qrow

        conn.execute(
            "INSERT INTO answer_events VALUES (?,?,?,?,?,?,?,?,?,?)",
            (event_id, org_id, set_id, respondent_role, answer_summary, conf, strength, fresh, refs_json, now),
        )
        rows = conn.execute(
            """
            SELECT respondent_role, confidence_0_100, strength_0_100, freshness_0_100
            FROM answer_events
            WHERE org_id = ? AND set_id = ?
            """,
            (org_id, set_id),
        ).fetchall()
        roles_seen = {r for r, _, _, _ in rows}
        confs = [float(c) for _, c, _, _ in rows]
        strengths = [float(s) for _, _, s, _ in rows]
        freshnesses = [float(f) for _, _, _, f in rows]
        distinct_roles = len(roles_seen)
        mean_conf = _round_score(sum(confs) / len(confs), grid)
        mean_strength = _round_score(sum(strengths) / len(strengths), grid)
        mean_fresh = _round_score(sum(freshnesses) / len(freshnesses), grid)
        contention = _round_score(max(confs) - min(confs), grid) if len(confs) > 1 else 0.0

        is_verified = (
            1
            if (
                mean_conf >= float(thresholds["verified_confidence_min"])
                and mean_strength >= float(thresholds["verified_strength_min"])
                and mean_fresh >= float(thresholds["verified_freshness_min"])
                and contention < float(thresholds["hot_contention_min"])
            )
            else 0
        )
        needs_followup = (
            1
            if (
                contention >= float(thresholds["hot_contention_min"])
                or mean_conf < float(thresholds["low_confidence_max"])
                or mean_fresh < float(thresholds["stale_freshness_max"])
            )
            else 0
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO org_adaptation_state
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                org_id,
                set_id,
                family_id,
                len(rows),
                distinct_roles,
                mean_conf,
                mean_strength,
                mean_fresh,
                contention,
                is_verified,
                needs_followup,
                now,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    trigger = "none"
    recommended_action = "record_retained"
    if contention >= float(thresholds["hot_contention_min"]):
        trigger = "high_contention"
        recommended_action = fu_contention
    elif mean_conf < float(thresholds["low_confidence_max"]) or mean_fresh < float(thresholds["stale_freshness_max"]):
        trigger = "low_confidence_or_stale"
        recommended_action = fu_low_conf

    return {
        "event_id": event_id,
        "org_id": org_id,
        "set_id": set_id,
        "family_id": family_id,
        "answer_count": len(rows),
        "distinct_roles": distinct_roles,
        "mean_confidence_0_100": mean_conf,
        "mean_strength_0_100": mean_strength,
        "mean_freshness_0_100": mean_fresh,
        "contention_0_100": contention,
        "is_verified": bool(is_verified),
        "needs_followup": bool(needs_followup),
        "followup_trigger": trigger,
        "recommended_action": recommended_action,
    }


def select_adaptive_next_batch(
    db_path: Path,
    org_id: str,
    org_profile_id: str,
    active_stacks: list[str] | None = None,
    active_roles: list[str] | None = None,
    stage_id: str | None = None,
    topology_id: str | None = None,
    budget: int | None = None,
    grid_path: Path | None = None,
    families_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Select highest expected-information-gain question sets for the org's current state."""
    grid = load_factory_grid(grid_path)
    catalog = load_families_catalog(families_path)
    defaults = grid["factory_defaults"]
    weights = grid["gain_weights"]
    thresholds = grid["analog_thresholds"]
    take = int(budget if budget is not None else defaults["default_interview_budget"])
    pool_size = max(
        int(defaults["min_candidate_pool"]),
        min(
            int(defaults["max_candidate_pool"]),
            take * int(defaults["candidate_pool_multiplier"]),
        ),
    )
    stacks_set = set(active_stacks or [])
    roles_set = set(active_roles or [])
    stage_focus: set[str] = set()
    if stage_id:
        for st in catalog["lifecycle_stages"]:
            if st["id"] == stage_id:
                stage_focus = set(st["focus_families"])
                break

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        state_rows = conn.execute(
            "SELECT * FROM org_adaptation_state WHERE org_id = ?",
            (org_id,),
        ).fetchall()
        state_by_set = {r["set_id"]: dict(r) for r in state_rows}
        seen_families = {r["family_id"] for r in state_rows}

        candidates = conn.execute(
            """
            SELECT * FROM question_sets
            WHERE org_profile_id = ?
            ORDER BY priority_0_100 DESC, seq_index ASC
            LIMIT ?
            """,
            (org_profile_id, pool_size),
        ).fetchall()
        if not candidates:
            candidates = conn.execute(
                "SELECT * FROM question_sets ORDER BY priority_0_100 DESC, seq_index ASC LIMIT ?",
                (pool_size,),
            ).fetchall()

        followup_ids = [
            sid
            for sid, st in state_by_set.items()
            if st["needs_followup"] == 1
        ]
        seen_cand_ids = {r["set_id"] for r in candidates}
        merged = [dict(r) for r in candidates]
        for sid in followup_ids:
            if sid not in seen_cand_ids:
                frow = conn.execute(
                    "SELECT * FROM question_sets WHERE set_id = ?",
                    (sid,),
                ).fetchone()
                if frow:
                    merged.append(dict(frow))
                    seen_cand_ids.add(sid)
    finally:
        conn.close()

    scored: list[dict[str, Any]] = []
    for row in merged:
        sid = row["set_id"]
        st = state_by_set.get(sid)
        gain = float(row["priority_0_100"]) * float(weights["base_priority_weight"]) + float(
            row["severity_0_100"]
        ) * float(weights["severity_weight"])
        reasons: list[str] = []
        if row["family_id"] not in seen_families:
            gain += float(weights["unseen_family_bonus"])
            reasons.append("unseen_family")
        if row["stack_id"] in stacks_set:
            gain += float(weights["org_stack_match_bonus"])
            reasons.append("stack_match")
        if row["role_id"] in roles_set:
            gain += float(weights["org_role_match_bonus"])
            reasons.append("role_match")
        if stage_id and row["stage_id"] == stage_id:
            gain += float(weights["org_situation_match_bonus"])
            reasons.append("stage_match")
        if row["family_id"] in stage_focus:
            gain += float(weights["stage_focus_bonus"])
            reasons.append("stage_focus")
        if topology_id and row["topology_id"] == topology_id:
            gain += float(weights["org_role_match_bonus"])
            reasons.append("topology_match")
        if st:
            if float(st["contention_0_100"]) >= float(thresholds["hot_contention_min"]):
                gain += float(weights["contention_followup_boost"])
                reasons.append("contention_followup")
            if float(st["mean_freshness_0_100"]) < float(thresholds["stale_freshness_max"]):
                gain += float(weights["stale_evidence_boost"])
                reasons.append("stale_evidence")
            if float(st["mean_confidence_0_100"]) < float(thresholds["low_confidence_max"]):
                gain += float(weights["low_confidence_boost"])
                reasons.append("low_confidence")
            if st["is_verified"] == 1:
                gain -= float(weights["already_verified_penalty"])
                reasons.append("already_verified")

        scored.append(
            {
                "set_id": sid,
                "family_id": row["family_id"],
                "org_profile_id": row["org_profile_id"],
                "stage_id": row["stage_id"],
                "topology_id": row["topology_id"],
                "role_id": row["role_id"],
                "personality_id": row["personality_id"],
                "stack_id": row["stack_id"],
                "situation_id": row["situation_id"],
                "information_gain_0_100": _round_score(gain, grid),
                "reasons": reasons,
                "explicit_probe": row["explicit_probe"],
                "implicit_probe": row["implicit_probe"],
                "falsifier_probe": row["falsifier_probe"],
                "evidence_artifacts": json.loads(row["evidence_artifacts"]),
                "routing_tags": json.loads(row["routing_tags"]),
                "answer_schema": {
                    "org_id": org_id,
                    "set_id": sid,
                    "respondent_role": row["role_id"],
                    "answer_summary": "",
                    "confidence_0_100": None,
                    "strength_0_100": None,
                    "freshness_0_100": None,
                    "evidence_refs": [],
                },
            }
        )

    scored.sort(key=lambda x: (-x["information_gain_0_100"], x["set_id"]))
    max_per_family = int(weights["max_per_family_in_batch"])
    family_counts: dict[str, int] = {}
    role_counts: dict[str, int] = {}
    chosen: list[dict[str, Any]] = []
    overflow: list[dict[str, Any]] = []
    for item in scored:
        fam = item["family_id"]
        role = item["role_id"]
        prior_role_hits = role_counts.get(role, 0)
        if prior_role_hits > 0:
            item["information_gain_0_100"] = _round_score(
                item["information_gain_0_100"]
                - prior_role_hits * float(weights["repeat_role_decay"] if "repeat_role_decay" in weights else weights["repeat_role_penalty"]),
                grid,
            )
        if family_counts.get(fam, 0) < max_per_family:
            chosen.append(item)
            family_counts[fam] = family_counts.get(fam, 0) + 1
            role_counts[role] = prior_role_hits + 1
            if len(chosen) >= take:
                break
        else:
            overflow.append(item)
    for item in overflow:
        if len(chosen) >= take:
            break
        chosen.append(item)
    return chosen


def compute_org_readiness_profile(
    db_path: Path,
    org_id: str,
    grid_path: Path | None = None,
    families_path: Path | None = None,
) -> dict[str, Any]:
    """Compute an analog 0-100 readiness vector and hotspot list from recorded answers."""
    grid = load_factory_grid(grid_path)
    catalog = load_families_catalog(families_path)
    thresholds = grid["analog_thresholds"]
    rw = grid["readiness_weights"]
    defaults = grid["factory_defaults"]
    scale_max = float(grid["scale"]["max"])

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM org_adaptation_state WHERE org_id = ?",
                (org_id,),
            ).fetchall()
        ]
    finally:
        conn.close()

    by_family: dict[str, dict[str, Any]] = {}
    for fam in catalog["question_families"]:
        fid = fam["id"]
        frows = [r for r in rows if r["family_id"] == fid]
        if frows:
            mc = _round_score(sum(float(r["mean_confidence_0_100"]) for r in frows) / len(frows), grid)
            ms = _round_score(sum(float(r["mean_strength_0_100"]) for r in frows) / len(frows), grid)
            mf = _round_score(sum(float(r["mean_freshness_0_100"]) for r in frows) / len(frows), grid)
            mx = _round_score(sum(float(r["contention_0_100"]) for r in frows) / len(frows), grid)
            ver = sum(1 for r in frows if r["is_verified"] == 1)
        else:
            mc = 0.0
            ms = 0.0
            mf = 0.0
            mx = 0.0
            ver = 0
        by_family[fid] = {
            "label": fam["label"],
            "answered_sets": len(frows),
            "verified_sets": ver,
            "mean_confidence_0_100": mc,
            "mean_strength_0_100": ms,
            "mean_freshness_0_100": mf,
            "mean_contention_0_100": mx,
        }

    if rows:
        mean_conf = sum(float(r["mean_confidence_0_100"]) for r in rows) / len(rows)
        mean_strength = sum(float(r["mean_strength_0_100"]) for r in rows) / len(rows)
        mean_fresh = sum(float(r["mean_freshness_0_100"]) for r in rows) / len(rows)
        mean_contention = sum(float(r["contention_0_100"]) for r in rows) / len(rows)
        verified_n = sum(1 for r in rows if r["is_verified"] == 1)
    else:
        mean_conf = 0.0
        mean_strength = 0.0
        mean_fresh = 0.0
        mean_contention = 0.0
        verified_n = 0

    coverage_score = min(scale_max, (len(rows) / float(rw["coverage_target_sets"])) * scale_max)
    consensus_score = max(0.0, scale_max - mean_contention)
    overall = (
        coverage_score * float(rw["coverage_weight"])
        + mean_conf * float(rw["confidence_weight"])
        + mean_strength * float(rw["strength_weight"])
        + mean_fresh * float(rw["freshness_weight"])
        + consensus_score * float(rw["consensus_weight"])
    )
    overall_rounded = _round_score(overall, grid)
    if overall_rounded >= float(thresholds["band_critical_min"]):
        band = "strongly_adapted"
    elif overall_rounded >= float(thresholds["band_high_min"]):
        band = "operational_with_gaps"
    elif overall_rounded >= float(thresholds["band_moderate_min"]):
        band = "forming_baseline"
    else:
        band = "early_discovery"

    hotspots = sorted(
        [r for r in rows if float(r["contention_0_100"]) >= float(thresholds["hot_contention_min"])],
        key=lambda x: -float(x["contention_0_100"]),
    )[: int(defaults["contention_hotspot_limit"])]
    low_conf = sorted(
        [r for r in rows if float(r["mean_confidence_0_100"]) < float(thresholds["low_confidence_max"])],
        key=lambda x: float(x["mean_confidence_0_100"]),
    )[: int(defaults["low_confidence_limit"])]
    stale = sorted(
        [r for r in rows if float(r["mean_freshness_0_100"]) < float(thresholds["stale_freshness_max"])],
        key=lambda x: float(x["mean_freshness_0_100"]),
    )[: int(defaults["stale_evidence_limit"])]

    return {
        "schema_id": "universal.org_readiness_profile.v1",
        "org_id": org_id,
        "computed_at_utc": _utc_now(),
        "readiness_0_100": overall_rounded,
        "readiness_band": band,
        "answered_sets": len(rows),
        "verified_sets": verified_n,
        "coverage_score_0_100": _round_score(coverage_score, grid),
        "mean_confidence_0_100": _round_score(mean_conf, grid),
        "mean_strength_0_100": _round_score(mean_strength, grid),
        "mean_freshness_0_100": _round_score(mean_fresh, grid),
        "mean_contention_0_100": _round_score(mean_contention, grid),
        "by_family": by_family,
        "contention_hotspots": hotspots,
        "low_confidence_queue": low_conf,
        "stale_evidence_queue": stale,
    }


def export_interview_pack(
    db_path: Path,
    org_id: str,
    org_profile_id: str,
    out_dir: Path,
    active_stacks: list[str] | None = None,
    active_roles: list[str] | None = None,
    stage_id: str | None = None,
    topology_id: str | None = None,
    budget: int | None = None,
    grid_path: Path | None = None,
    families_path: Path | None = None,
) -> dict[str, Any]:
    """Export a round-trip JSON + Markdown interview pack ready for any agent harness."""
    grid = load_factory_grid(grid_path)
    batch = select_adaptive_next_batch(
        db_path=db_path,
        org_id=org_id,
        org_profile_id=org_profile_id,
        active_stacks=active_stacks,
        active_roles=active_roles,
        stage_id=stage_id,
        topology_id=topology_id,
        budget=budget,
        grid_path=grid_path,
        families_path=families_path,
    )
    readiness = compute_org_readiness_profile(
        db_path=db_path,
        org_id=org_id,
        grid_path=grid_path,
        families_path=families_path,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_id": "universal.org_interview_pack.v1",
        "generated_at_utc": _utc_now(),
        "org_id": org_id,
        "org_profile_id": org_profile_id,
        "stage_id": stage_id or "unspecified",
        "topology_id": topology_id or "unspecified",
        "current_readiness": readiness,
        "instructions": (
            "Respond to every probe using 0-100 analog scores (confidence_0_100, "
            "strength_0_100, freshness_0_100). Never collapse disagreements into binary "
            "yes/no. Attach dated evidence references and ingest each response via qset-ingest."
        ),
        "question_sets": batch,
    }
    json_path = out_dir / f"{org_id}_INTERVIEW_PACK.json"
    json_path.write_text(
        json.dumps(payload, indent=int(grid["scale"]["json_indent"])) + "\n",
        encoding="utf-8",
    )
    lines = [
        f"# Adaptive Org Brain Interview Pack: {org_id}",
        "",
        f"- **Profile:** `{org_profile_id}` | **Stage:** `{stage_id or 'unspecified'}` | **Topology:** `{topology_id or 'unspecified'}`",
        f"- **Current Readiness:** `{readiness['readiness_0_100']} / 100` (`{readiness['readiness_band']}`)",
        f"- **Question Sets In Batch:** `{len(batch)}` (3 probes each = `{len(batch) * int(grid['factory_defaults']['probes_per_set'])}` probes)",
        "",
        "Return each answer with `confidence_0_100`, `strength_0_100`, `freshness_0_100`, and dated `evidence_refs`.",
        "",
    ]
    for idx, item in enumerate(batch, start=1):
        lines.extend(
            [
                f"## {idx}. `{item['set_id']}` ({item['family_id']} | gain `{item['information_gain_0_100']}`)",
                f"- **Context:** role=`{item['role_id']}`, personality=`{item['personality_id']}`, stack=`{item['stack_id']}`, situation=`{item['situation_id']}`",
                f"- **Explicit:** {item['explicit_probe']}",
                f"- **Implicit:** {item['implicit_probe']}",
                f"- **Falsifier:** {item['falsifier_probe']}",
                f"- **Evidence Artifacts:** {', '.join(item['evidence_artifacts'])}",
                "",
            ]
        )
    md_path = out_dir / f"{org_id}_INTERVIEW_PACK.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "json_path": str(json_path),
        "md_path": str(md_path),
        "sets_exported": len(batch),
        "readiness_0_100": readiness["readiness_0_100"],
    }


def export_explorer_html(
    db_path: Path,
    out_html: Path,
    sample_per_family: int | None = None,
    grid_path: Path | None = None,
    families_path: Path | None = None,
) -> dict[str, Any]:
    """Export a zero-dependency offline HTML explorer for the question-set catalog."""
    grid = load_factory_grid(grid_path)
    catalog = load_families_catalog(families_path)
    per_fam = int(
        sample_per_family
        if sample_per_family is not None
        else grid["factory_defaults"]["explorer_sample_per_family"]
    )
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        meta = {r["meta_key"]: r["meta_value"] for r in conn.execute("SELECT * FROM catalog_meta").fetchall()}
        fam_counts = {
            r["family_id"]: int(r["cnt"])
            for r in conn.execute(
                "SELECT family_id, COUNT(*) AS cnt FROM question_sets GROUP BY family_id"
            ).fetchall()
        }
        samples: list[dict[str, Any]] = []
        for fam in catalog["question_families"]:
            rows = conn.execute(
                """
                SELECT set_id, family_id, org_profile_id, stage_id, topology_id,
                       role_id, personality_id, stack_id, situation_id,
                       priority_0_100, explicit_probe, implicit_probe, falsifier_probe
                FROM question_sets
                WHERE family_id = ?
                ORDER BY priority_0_100 DESC, seq_index ASC
                LIMIT ?
                """,
                (fam["id"], per_fam),
            ).fetchall()
            for r in rows:
                samples.append(dict(r))
    finally:
        conn.close()

    total_sets = int(meta.get("question_sets_indexed", "0"))
    total_probes = int(meta.get("total_probes_indexed", "0"))
    universe_n = int(meta.get("theoretical_universe", "0"))
    hot_contention_min = float(grid["analog_thresholds"]["hot_contention_min"])
    coverage = inspect_catalog_coverage(db_path)

    fam_meta_json = json.dumps(
        [
            {"id": f["id"], "label": f["label"], "count": fam_counts.get(f["id"], 0)}
            for f in catalog["question_families"]
        ]
    )
    samples_json = json.dumps(samples)
    title_text = html.escape(f"Analog Org Brain Question-Set Explorer ({total_sets:,} Sets)")
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title_text}</title>
<style>
  :root {{ --bg:#061012; --card:#0d1f23; --line:#214045; --ink:#eef6f5; --muted:#9ab5b3; --accent:#00b88f; --gold:#e8c468; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--ink); font-family:system-ui,-apple-system,sans-serif; }}
  .wrap {{ max-width:1180px; margin:0 auto; }}
  h1 {{ font-family:Georgia,serif; margin:0 0 8px; font-size:28px; color:var(--gold); }}
  .sub {{ color:var(--muted); margin:0 0 20px; font-size:14px; }}
  .stats {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin-bottom:20px; }}
  .stat {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px; }}
  .stat .num {{ font-size:24px; font-weight:700; color:var(--accent); }}
  .stat .lbl {{ font-size:12px; color:var(--muted); margin-top:4px; }}
  .bar {{ display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-bottom:16px; }}
  input, select, button {{ background:var(--card); color:var(--ink); border:1px solid var(--line); border-radius:8px; padding:8px 12px; font-size:13px; }}
  button {{ cursor:pointer; }}
  button.active {{ background:var(--accent); color:#041210; font-weight:700; border-color:var(--accent); }}
  .sim {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px; margin-bottom:18px; display:flex; gap:18px; flex-wrap:wrap; align-items:center; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:12px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px; }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; border:1px solid var(--line); font-size:11px; color:var(--gold); margin-right:6px; }}
  .probe {{ margin:8px 0 0; font-size:13px; line-height:1.45; }}
  .probe strong {{ color:var(--accent); }}
  .meta {{ color:var(--muted); font-size:11px; margin-top:8px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Analog Org Brain Question-Set Explorer</h1>
  <p class="sub">Zero binary yes/no prompts. Every question set pairs explicit, implicit, and falsifier probes scored 0-100 across confidence, strength, freshness, and contention.</p>
  <div class="stats">
    <div class="stat"><div class="num">{total_sets:,}</div><div class="lbl">Indexed Question Sets</div></div>
    <div class="stat"><div class="num">{total_probes:,}</div><div class="lbl">Answerable Probes (3x)</div></div>
    <div class="stat"><div class="num">{universe_n:,}</div><div class="lbl">Addressable Context Universe</div></div>
    <div class="stat"><div class="num">{coverage['family_id']} / {coverage['stage_id']} / {coverage['topology_id']}</div><div class="lbl">Families / Stages / Topologies</div></div>
  </div>
  <div class="sim">
    <strong style="color:var(--gold);">Contention Simulator</strong>
    <label>Role A Confidence: <span id="va">88</span> <input id="ra" type="range" min="0" max="100" value="88"></label>
    <label>Role B Confidence: <span id="vb">32</span> <input id="rb" type="range" min="0" max="100" value="32"></label>
    <div id="simOut" style="font-size:13px;"></div>
  </div>
  <div class="bar" id="famBar">
    <input id="qBox" placeholder="Filter sampled prompts..." style="min-width:240px;">
  </div>
  <div class="grid" id="cards"></div>
</div>
<script>
const FAMS = {fam_meta_json};
const SAMPLES = {samples_json};
let activeFam = "all";
const famBar = document.getElementById("famBar");
const allBtn = document.createElement("button");
allBtn.textContent = "All (" + SAMPLES.length + ")";
allBtn.className = "active";
allBtn.onclick = () => {{ activeFam = "all"; syncBtns(); render(); }};
famBar.appendChild(allBtn);
for (const f of FAMS) {{
  const b = document.createElement("button");
  b.textContent = f.label.split(" ")[0].replace(/,+$/, "") + " (" + f.count.toLocaleString() + ")";
  b.dataset.fid = f.id;
  b.onclick = () => {{ activeFam = f.id; syncBtns(); render(); }};
  famBar.appendChild(b);
}}
function syncBtns() {{
  [...famBar.querySelectorAll("button")].forEach(b => {{
    const fid = b.dataset.fid || "all";
    b.className = fid === activeFam ? "active" : "";
  }});
}}
function esc(s) {{
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}}
function render() {{
  const q = document.getElementById("qBox").value.trim().toLowerCase();
  const list = SAMPLES.filter(s => (activeFam === "all" || s.family_id === activeFam) &&
    (!q || (s.explicit_probe + " " + s.implicit_probe + " " + s.falsifier_probe + " " + s.stack_id + " " + s.role_id).toLowerCase().includes(q)));
  document.getElementById("cards").innerHTML = list.map(s => `
    <div class="card">
      <div><span class="pill">${{esc(s.family_id)}}</span><span class="pill">prio ${{esc(s.priority_0_100)}}</span></div>
      <div class="probe"><strong>Explicit:</strong> ${{esc(s.explicit_probe)}}</div>
      <div class="probe"><strong>Implicit:</strong> ${{esc(s.implicit_probe)}}</div>
      <div class="probe"><strong>Falsifier:</strong> ${{esc(s.falsifier_probe)}}</div>
      <div class="meta">${{esc(s.set_id)}} | ${{esc(s.org_profile_id)}} | ${{esc(s.stage_id)}} | ${{esc(s.topology_id)}} | ${{esc(s.role_id)}} | ${{esc(s.stack_id)}}</div>
    </div>`).join("");
}}
function updSim() {{
  const a = Number(document.getElementById("ra").value);
  const b = Number(document.getElementById("rb").value);
  document.getElementById("va").textContent = a;
  document.getElementById("vb").textContent = b;
  const spread = Math.abs(a - b);
  const status = spread >= {hot_contention_min} ? "HOT CONTENTION: trigger counter-role follow-up & retain both rows" : "ALIGNED BAND: eligible for verification if strength & freshness pass";
  document.getElementById("simOut").textContent = "Spread: " + spread + "/100 | " + status;
}}
document.getElementById("qBox").oninput = render;
document.getElementById("ra").oninput = updSim;
document.getElementById("rb").oninput = updSim;
updSim();
render();
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")
    return {
        "html_path": str(out_html),
        "bytes": out_html.stat().st_size,
        "samples_embedded": len(samples),
    }
