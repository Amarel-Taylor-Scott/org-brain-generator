"""Bridge from canonical multi-tier organization catalogs to runnable Org Brain workspaces.

Reads normalized or hybrid organization testbed rows (public small-entity registries,
public filing entities, or synthetic enterprise fleets), deterministically maps external
identifiers onto `identifier_regex`-safe `brain_id` slugs, separates external tenant
metadata into `universal.tenant_context_envelope.v1` so computational blueprints remain
strictly domain-agnostic, translates topology and stack profiles into validated 6-axis
`universal.org_brain_blueprint.v1` workspaces, normalizes role and personality aliases,
and optionally emits an adaptive multi-probe interview pack plus 6-case smoke receipt.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from .analog_tagging import _load_json_object, _resolve_config_file
from .blueprint import load_preset_raw, validate_blueprint
from .generator import generate_workspace
from .grid_runtime import load_config
from .question_set_engine import export_interview_pack
from .situation_matrix import load_situation_axes
from .smoke_tester import run_smoke_test, write_smoke_report

_BRIDGE_GRID_FILE = "canonical_bridge_grid.json"
_BRIDGE_GRID_ENV = "ORG_BRAIN_CANONICAL_BRIDGE_GRID_PATH"
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_canonical_bridge_grid(path: Path | None = None) -> dict[str, Any]:
    """Load declarative canonical-org bridge settings and alias mappings."""
    return _load_json_object(
        _resolve_config_file(_BRIDGE_GRID_FILE, _BRIDGE_GRID_ENV, path),
        ("schema_id", "limits", "defaults", "topology_to_preset", "role_aliases", "personality_aliases"),
    )


def slugify_canonical_org_id(
    canonical_org_id: str,
    bridge_grid: dict[str, Any] | None = None,
) -> str:
    """Convert an arbitrary canonical_org_id (e.g. 'smb::CT_SOTS_2734026') to a collision-free brain_id."""
    raw = str(canonical_org_id).strip()
    if not raw:
        raise ValueError("canonical_org_id must be a non-empty string")
    grid = bridge_grid or load_canonical_bridge_grid()
    limits = grid["limits"]
    prefix_token = str(grid["defaults"]["id_prefix"])
    digest_bytes = int(limits["digest_bytes"])
    prefix_cap = int(limits["slug_prefix_max_chars"])
    max_len = int(limits["max_identifier_length"])

    digest = hashlib.blake2b(raw.encode("utf-8"), digest_size=digest_bytes).hexdigest()
    cleaned = _NON_ALNUM_RE.sub("_", raw.lower()).strip("_")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"{prefix_token}_{cleaned}" if cleaned else prefix_token
    trimmed = cleaned[:prefix_cap].rstrip("_")
    candidate = f"{trimmed}_{digest}"
    return candidate[:max_len]


def _extract_overlay_signals(
    overlay: dict[str, Any],
    bridge_grid: dict[str, Any],
    valid_roles: set[str],
    valid_personalities: set[str],
    valid_stacks: set[str],
) -> dict[str, Any]:
    role_aliases: dict[str, str] = dict(bridge_grid["role_aliases"])
    pers_aliases: dict[str, str] = dict(bridge_grid["personality_aliases"])
    defaults = bridge_grid["defaults"]

    raw_roles: list[str] = []
    raw_personalities: list[str] = []
    for key in ("synthetic_staff_roster", "sample_synthetic_employees"):
        roster = overlay.get(key)
        if isinstance(roster, list):
            for member in roster:
                if not isinstance(member, dict):
                    continue
                r_val = member.get("role_id") or member.get("role")
                p_val = member.get("personality_id") or member.get("personality")
                if isinstance(r_val, str) and r_val.strip():
                    raw_roles.append(r_val.strip())
                if isinstance(p_val, str) and p_val.strip():
                    raw_personalities.append(p_val.strip())

    mapped_roles: list[str] = []
    for r_item in raw_roles:
        resolved = role_aliases.get(r_item, r_item)
        if resolved in valid_roles and resolved not in mapped_roles:
            mapped_roles.append(resolved)

    mapped_personalities: list[str] = []
    for p_item in raw_personalities:
        resolved = pers_aliases.get(p_item, p_item)
        if resolved in valid_personalities and resolved not in mapped_personalities:
            mapped_personalities.append(resolved)

    stacks: list[str] = []
    for skey in ("primary_stack_id", "secondary_stack_id"):
        sval = overlay.get(skey)
        if isinstance(sval, str) and sval in valid_stacks and sval not in stacks:
            stacks.append(sval)
    if not stacks:
        fallback_stack = str(defaults["fallback_stack_id"])
        if fallback_stack in valid_stacks:
            stacks.append(fallback_stack)

    systems: list[str] = []
    for sys_key in ("smb_systems", "saas_systems"):
        items = overlay.get(sys_key)
        if isinstance(items, list):
            for entry in items:
                val = entry if isinstance(entry, str) else str(entry.get("system_id", "")) if isinstance(entry, dict) else ""
                if val and val not in systems:
                    systems.append(val)

    drives: list[str] = []
    raw_drives = overlay.get("virtual_drives")
    if isinstance(raw_drives, list):
        for d_item in raw_drives:
            if isinstance(d_item, str) and d_item and d_item not in drives:
                drives.append(d_item)

    contradictions_n = 0
    if isinstance(overlay.get("contradiction_count"), int):
        contradictions_n = int(overlay["contradiction_count"])
    else:
        for c_key in ("seeded_smb_contradictions", "seeded_contradictions"):
            c_list = overlay.get(c_key)
            if isinstance(c_list, list):
                contradictions_n += len(c_list)

    stage_id = str(overlay.get("stage_id") or defaults["fallback_stage_id"])
    return {
        "stage_id": stage_id,
        "active_stack_ids": stacks,
        "active_role_ids": mapped_roles,
        "active_personality_ids": mapped_personalities,
        "raw_role_tokens": sorted(set(raw_roles)),
        "raw_personality_tokens": sorted(set(raw_personalities)),
        "source_systems": systems,
        "virtual_drives": drives,
        "seeded_contradiction_count": contradictions_n,
    }


def normalize_canonical_org_row(
    row: dict[str, Any],
    bridge_grid: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize a single organizations row into domain-agnostic blueprint inputs + context envelope."""
    grid = bridge_grid or load_canonical_bridge_grid()
    axes = load_situation_axes()
    valid_roles = {str(r["id"]) for r in axes["roles"]}
    valid_personalities = {str(p["id"]) for p in axes["personalities"]}
    valid_stacks = {str(s["id"]) for s in axes["tech_stacks"]}

    canonical_org_id = str(row["canonical_org_id"])
    brain_id = slugify_canonical_org_id(canonical_org_id, bridge_grid=grid)
    topology_id = str(row["topology_id"])
    org_profile_id = str(row["org_profile_id"])
    source_tier = str(row["source_tier"])

    raw_overlay = row.get("synthetic_overlay_json")
    overlay = json.loads(raw_overlay) if isinstance(raw_overlay, str) and raw_overlay.strip() else (
        raw_overlay if isinstance(raw_overlay, dict) else {}
    )
    raw_facts = row.get("real_public_facts_json")
    public_facts = json.loads(raw_facts) if isinstance(raw_facts, str) and raw_facts.strip() else (
        raw_facts if isinstance(raw_facts, dict) else None
    )

    signals = _extract_overlay_signals(
        overlay=overlay,
        bridge_grid=grid,
        valid_roles=valid_roles,
        valid_personalities=valid_personalities,
        valid_stacks=valid_stacks,
    )
    preset_map: dict[str, str] = dict(grid["topology_to_preset"])
    preset_name = preset_map.get(topology_id, str(grid["defaults"]["fallback_preset"]))

    blueprint_raw = load_preset_raw(preset_name)
    blueprint_raw["brain_id"] = brain_id
    blueprint_raw["description"] = (
        f"Generated Org Brain workspace for canonical profile {brain_id} "
        f"(topology={topology_id}, preset={preset_name})."
    )

    envelope = {
        "schema_id": "universal.tenant_context_envelope.v1",
        "generated_at_utc": _utc_now(),
        "canonical_org_id": canonical_org_id,
        "brain_id": brain_id,
        "epistemic_separation": {
            "origin_facts": str(row.get("origin_facts", "unknown")),
            "origin_overlay": str(row.get("origin_overlay", "unknown")),
            "has_measured_public_facts": public_facts is not None,
            "overlay_is_synthetic": True,
        },
        "external_entity_summary": {
            "source_tier": source_tier,
            "display_name": str(row.get("display_name", "")),
            "state_or_region": str(row.get("state_or_region", "")),
            "city": str(row.get("city", "")),
            "external_classification": str(row.get("vertical_or_sic", "")),
            "staff_count": int(row.get("staff_count", 0)),
        },
        "org_brain_routing": {
            "preset_selected": preset_name,
            "org_profile_id": org_profile_id,
            "stage_id": signals["stage_id"],
            "topology_id": topology_id,
            "active_stack_ids": signals["active_stack_ids"],
            "active_role_ids": signals["active_role_ids"],
            "active_personality_ids": signals["active_personality_ids"],
            "raw_role_tokens": signals["raw_role_tokens"],
            "raw_personality_tokens": signals["raw_personality_tokens"],
            "source_systems": signals["source_systems"],
            "virtual_drives": signals["virtual_drives"],
            "seeded_contradiction_count": signals["seeded_contradiction_count"],
        },
        "measured_public_facts": public_facts,
    }
    return {
        "brain_id": brain_id,
        "preset_selected": preset_name,
        "blueprint_raw": blueprint_raw,
        "tenant_context_envelope": envelope,
    }


def search_canonical_orgs(
    org_db_path: Path,
    query: str | None = None,
    source_tier: str | None = None,
    limit: int | None = None,
    bridge_grid_path: Path | None = None,
) -> dict[str, Any]:
    """Search or list rows in a canonical organization testbed SQLite database."""
    if not org_db_path.is_file():
        raise FileNotFoundError(f"Canonical org database not found: {org_db_path}")
    grid = load_canonical_bridge_grid(bridge_grid_path)
    limits = grid["limits"]
    cap = min(
        max(1, int(limit if limit is not None else limits["default_search_limit"])),
        int(limits["max_search_limit"]),
    )

    conn = sqlite3.connect(str(org_db_path))
    conn.row_factory = sqlite3.Row
    try:
        total_rows = int(conn.execute("SELECT COUNT(*) FROM organizations").fetchone()[0])
        params: list[Any] = []
        if query and query.strip():
            sql = (
                "SELECT o.canonical_org_id, o.source_tier, o.display_name, o.state_or_region, "
                "o.city, o.vertical_or_sic, o.org_profile_id, o.topology_id, o.staff_count "
                "FROM organizations_fts f "
                "JOIN organizations o ON o.canonical_org_id = f.canonical_org_id "
                "WHERE organizations_fts MATCH ?"
            )
            params.append(query.strip())
            if source_tier:
                sql += " AND o.source_tier = ?"
                params.append(source_tier)
            sql += " ORDER BY rank LIMIT ?"
            params.append(cap)
        else:
            sql = (
                "SELECT canonical_org_id, source_tier, display_name, state_or_region, "
                "city, vertical_or_sic, org_profile_id, topology_id, staff_count "
                "FROM organizations"
            )
            if source_tier:
                sql += " WHERE source_tier = ?"
                params.append(source_tier)
            sql += " ORDER BY canonical_org_id LIMIT ?"
            params.append(cap)

        matches = []
        for r in conn.execute(sql, params):
            item = dict(r)
            item["brain_id"] = slugify_canonical_org_id(item["canonical_org_id"], bridge_grid=grid)
            matches.append(item)
    finally:
        conn.close()

    return {
        "org_db_path": str(org_db_path),
        "total_organizations": total_rows,
        "returned_count": len(matches),
        "query": query or "",
        "source_tier": source_tier or "",
        "organizations": matches,
    }


def onboard_canonical_org(
    org_db_path: Path,
    canonical_org_id: str,
    out_dir: Path,
    qset_db_path: Path | None = None,
    regime: str | None = None,
    budget: int | None = None,
    run_smoke: bool = False,
    bridge_grid_path: Path | None = None,
) -> dict[str, Any]:
    """Generate a domain-agnostic Org Brain workspace + context envelope + optional interview pack."""
    if not org_db_path.is_file():
        raise FileNotFoundError(f"Canonical org database not found: {org_db_path}")
    bridge_grid = load_canonical_bridge_grid(bridge_grid_path)
    indent = int(bridge_grid["limits"]["json_indent"])

    conn = sqlite3.connect(str(org_db_path))
    conn.row_factory = sqlite3.Row
    try:
        row_obj = conn.execute(
            "SELECT * FROM organizations WHERE canonical_org_id = ?",
            (canonical_org_id,),
        ).fetchone()
    finally:
        conn.close()

    if row_obj is None:
        raise ValueError(f"canonical_org_id not found in {org_db_path}: {canonical_org_id}")

    normalized = normalize_canonical_org_row(dict(row_obj), bridge_grid=bridge_grid)
    brain_id = normalized["brain_id"]
    cfg = load_config(regime=regime)
    bp = validate_blueprint(normalized["blueprint_raw"], cfg=cfg)

    out_dir.mkdir(parents=True, exist_ok=True)
    blueprint_path = out_dir / f"{brain_id}_blueprint.json"
    envelope_path = out_dir / f"{brain_id}_tenant_context_envelope.json"
    workspace_dir = out_dir / "workspace"

    blueprint_path.write_text(
        json.dumps(normalized["blueprint_raw"], indent=indent, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    envelope_path.write_text(
        json.dumps(normalized["tenant_context_envelope"], indent=indent) + "\n",
        encoding="utf-8",
    )
    gen_summary = generate_workspace(bp, workspace_dir, cfg=cfg)

    routing = normalized["tenant_context_envelope"]["org_brain_routing"]
    interview_summary: dict[str, Any] | None = None
    if qset_db_path is not None:
        if not qset_db_path.is_file():
            raise FileNotFoundError(f"Question-set database not found: {qset_db_path}")
        pack_dir = out_dir / "interview_pack"
        interview_summary = export_interview_pack(
            db_path=qset_db_path,
            org_id=brain_id,
            org_profile_id=routing["org_profile_id"],
            out_dir=pack_dir,
            active_stacks=routing["active_stack_ids"],
            active_roles=routing["active_role_ids"],
            stage_id=routing["stage_id"],
            topology_id=routing["topology_id"],
            budget=budget,
        )

    smoke_summary: dict[str, Any] | None = None
    if run_smoke:
        report = run_smoke_test(workspace_dir, cfg=cfg)
        smoke_path = out_dir / f"{brain_id}_smoke_report.json"
        write_smoke_report(report, smoke_path, indent=indent)
        smoke_summary = {
            "overall_passed": report.passed,
            "passed_cases": report.cases_passed,
            "total_cases": report.cases_total,
            "report_path": str(smoke_path),
        }

    return {
        "canonical_org_id": canonical_org_id,
        "brain_id": brain_id,
        "preset_selected": normalized["preset_selected"],
        "regime": cfg.regime,
        "blueprint_path": str(blueprint_path),
        "tenant_context_envelope_path": str(envelope_path),
        "workspace_dir": str(workspace_dir),
        "generated_files_count": len(gen_summary.files),
        "normalized_role_ids": routing["active_role_ids"],
        "normalized_stack_ids": routing["active_stack_ids"],
        "interview_pack": interview_summary,
        "smoke_test": smoke_summary,
    }
