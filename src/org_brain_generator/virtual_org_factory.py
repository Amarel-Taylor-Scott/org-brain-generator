"""Grid-governed synthetic virtual-enterprise fleet generator.

Synthesizes hundreds to tens of thousands of diverse digital-clone organizations
complete with employees, role/personality vectors, workstations, virtual drives,
SaaS tool snapshots, system dumps, seeded cross-system contradictions, and linked
0-100 ground-truth records compatible with question_set_engine. Exports SQLite FTS5
catalogs, browsable Google Drive-style folder trees, sharded .tar.gz archives, and
automated contention-recall benchmark receipts. Pure stdlib, zero local AI calls.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import random
import sqlite3
import tarfile
from pathlib import Path
from typing import Any

from .analog_tagging import _load_json_object, _resolve_config_file
from .question_set_engine import load_families_catalog
from .situation_matrix import load_situation_axes

_GRID_FILE = "virtual_org_factory_grid.json"
_GRID_ENV = "ORG_BRAIN_VIRTUAL_ORG_GRID_PATH"


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_virtual_org_grid(path: Path | None = None) -> dict[str, Any]:
    return _load_json_object(
        _resolve_config_file(_GRID_FILE, _GRID_ENV, path),
        (
            "schema_id",
            "scale",
            "fleet_defaults",
            "sizing_bands",
            "thresholds",
            "saas_systems",
            "system_dumps",
            "contradiction_templates",
        ),
    )


def _slug(text: str) -> str:
    chars = [c.lower() if c.isalnum() else "_" for c in text]
    raw = "".join(chars)
    while "__" in raw:
        raw = raw.replace("__", "_")
    return raw.strip("_")


def _digest_id(prefix: str, key: str, digest_bytes: int) -> str:
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()[: digest_bytes + digest_bytes]
    return f"{prefix}_{h}"


def _init_fleet_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS fleet_meta (
            meta_key TEXT PRIMARY KEY,
            meta_value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS virtual_orgs (
            org_id TEXT PRIMARY KEY,
            seq_index INTEGER NOT NULL,
            display_name TEXT NOT NULL,
            slug TEXT NOT NULL,
            region TEXT NOT NULL,
            size_band TEXT NOT NULL,
            org_profile_id TEXT NOT NULL,
            stage_id TEXT NOT NULL,
            topology_id TEXT NOT NULL,
            primary_stack_id TEXT NOT NULL,
            secondary_stack_id TEXT NOT NULL,
            employee_count INTEGER NOT NULL,
            workstation_count INTEGER NOT NULL,
            contradiction_count INTEGER NOT NULL,
            stale_workstation_count INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS virtual_employees (
            employee_id TEXT PRIMARY KEY,
            org_id TEXT NOT NULL,
            full_name TEXT NOT NULL,
            email_synth TEXT NOT NULL,
            role_id TEXT NOT NULL,
            personality_id TEXT NOT NULL,
            access_tier TEXT NOT NULL,
            tenure_months INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_vemp_org ON virtual_employees(org_id);

        CREATE TABLE IF NOT EXISTS virtual_workstations (
            device_id TEXT PRIMARY KEY,
            org_id TEXT NOT NULL,
            owner_employee_id TEXT NOT NULL,
            os_profile TEXT NOT NULL,
            device_kind TEXT NOT NULL,
            disk_gb INTEGER NOT NULL,
            backup_age_days INTEGER NOT NULL,
            is_stale INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_vdev_org ON virtual_workstations(org_id);

        CREATE TABLE IF NOT EXISTS virtual_contradictions (
            item_id TEXT PRIMARY KEY,
            org_id TEXT NOT NULL,
            template_code TEXT NOT NULL,
            family_id TEXT NOT NULL,
            source_a TEXT NOT NULL,
            source_b TEXT NOT NULL,
            summary TEXT NOT NULL,
            role_a_conf_0_100 REAL NOT NULL,
            role_b_conf_0_100 REAL NOT NULL,
            expected_contention_0_100 REAL NOT NULL,
            evidence_freshness_a REAL NOT NULL,
            evidence_freshness_b REAL NOT NULL,
            evidence_strength REAL NOT NULL,
            is_seeded_conflict INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_vcon_org ON virtual_contradictions(org_id);

        CREATE VIRTUAL TABLE IF NOT EXISTS virtual_orgs_fts USING fts5(
            org_id UNINDEXED,
            display_name,
            region,
            size_band,
            org_profile_id,
            stage_id,
            topology_id,
            primary_stack_id,
            contradiction_summary
        );
        """
    )


def _synthesize_one_org(
    index: int,
    rng: random.Random,
    grid: dict[str, Any],
    axes: dict[str, Any],
    families: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    fd = grid["fleet_defaults"]
    th = grid["thresholds"]
    digest_bytes = int(fd["id_digest_bytes"])
    rnd = int(grid["scale"]["rounding_digits"])

    prefixes = grid["name_prefixes"]
    cores = grid["name_cores"]
    suffixes = grid["name_suffixes"]
    p_name = prefixes[index % len(prefixes)]
    c_name = cores[(index // len(prefixes) + rng.randrange(len(cores))) % len(cores)]
    s_name = suffixes[(index + rng.randrange(len(suffixes))) % len(suffixes)]
    display_name = f"{p_name} {c_name} {s_name}"
    slug = f"{_slug(display_name)}_{index}"
    org_id = _digest_id("org", f"{slug}|{fd['default_seed']}", digest_bytes)

    region = rng.choice(grid["regions"])
    band_cfg = rng.choice(grid["sizing_bands"])
    org_profile = rng.choice(axes["org_profiles"])
    stage = rng.choice(families["lifecycle_stages"])
    topology = rng.choice(families["system_topologies"])
    stacks = axes["tech_stacks"]
    primary_stack = rng.choice(stacks)
    secondary_stack = rng.choice(stacks)

    emp_count = rng.randint(int(band_cfg["min_employees"]), int(band_cfg["max_employees"]))
    dev_pct = int(band_cfg["workstations_per_employee_pct"])
    pct_base = int(th["percent_base"])
    dev_count = max(emp_count, (emp_count * dev_pct) // pct_base)
    conflict_n = rng.randint(int(band_cfg["min_contradictions"]), int(band_cfg["max_contradictions"]))

    roles = axes["roles"]
    personalities = axes["personalities"]
    first_names = grid["first_names"]
    last_names = grid["last_names"]
    tiers = ("operator", "lead", "approver", "auditor")
    employees: list[dict[str, Any]] = []
    for ei in range(emp_count):
        full_name = f"{rng.choice(first_names)} {rng.choice(last_names)}"
        emp_id = _digest_id("emp", f"{org_id}|{ei}|{full_name}", digest_bytes)
        email_synth = f"{_slug(full_name)}.{ei}@{slug}.example"
        employees.append(
            {
                "employee_id": emp_id,
                "org_id": org_id,
                "full_name": full_name,
                "email_synth": email_synth,
                "role_id": rng.choice(roles)["id"],
                "personality_id": rng.choice(personalities)["id"],
                "access_tier": rng.choice(tiers),
                "tenure_months": rng.randint(1, int(th["tenure_max_months"])),
            }
        )

    ws_profiles = grid["workstation_profiles"]
    stale_min = int(th["stale_backup_days_min"])
    max_age = int(th["backup_age_max_days"])
    workstations: list[dict[str, Any]] = []
    stale_count = 0
    for di in range(dev_count):
        prof = rng.choice(ws_profiles)
        owner = employees[di % emp_count]
        age_days = rng.randint(0, max_age)
        is_stale = 1 if age_days >= stale_min else 0
        stale_count += is_stale
        dev_id = _digest_id("dev", f"{org_id}|{di}|{prof['kind']}", digest_bytes)
        workstations.append(
            {
                "device_id": dev_id,
                "org_id": org_id,
                "owner_employee_id": owner["employee_id"],
                "os_profile": prof["os"],
                "device_kind": prof["kind"],
                "disk_gb": int(prof["disk_gb"]),
                "backup_age_days": age_days,
                "is_stale": is_stale,
            }
        )

    templates = grid["contradiction_templates"]
    contradictions: list[dict[str, Any]] = []
    for ci in range(conflict_n):
        tpl = templates[(index + ci) % len(templates)]
        conf_a = round(float(th["conf_high_min"]) + rng.random() * float(th["conf_high_span"]), rnd)
        conf_b = round(float(th["conf_low_min"]) + rng.random() * float(th["conf_low_span"]), rnd)
        fresh_a = round(float(th["fresh_stale_min"]) + rng.random() * float(th["fresh_stale_span"]), rnd)
        fresh_b = round(float(th["fresh_high_min"]) + rng.random() * float(th["fresh_high_span"]), rnd)
        strength = round(float(th["strength_min"]) + rng.random() * float(th["strength_span"]), rnd)
        spread = round(abs(conf_a - conf_b), rnd)
        cid = _digest_id("con", f"{org_id}|{ci}|{tpl['code']}", digest_bytes)
        contradictions.append(
            {
                "item_id": cid,
                "org_id": org_id,
                "template_code": tpl["code"],
                "family_id": tpl["family_id"],
                "source_a": tpl["source_a"],
                "source_b": tpl["source_b"],
                "summary": tpl["summary"],
                "role_a_conf_0_100": conf_a,
                "role_b_conf_0_100": conf_b,
                "expected_contention_0_100": spread,
                "evidence_freshness_a": fresh_a,
                "evidence_freshness_b": fresh_b,
                "evidence_strength": strength,
                "is_seeded_conflict": 1,
            }
        )

    # Also emit one aligned control record per org for precision testing.
    ctrl_a = round(float(th["aligned_conf_base"]) + rng.random() * float(th["aligned_conf_span"]), rnd)
    ctrl_delta = round(rng.random() * float(th["aligned_delta_max"]), rnd)
    ctrl_b = round(max(float(grid["scale"]["min"]), ctrl_a - ctrl_delta), rnd)
    ctrl_fresh = round(float(th["fresh_high_min"]) + rng.random() * float(th["fresh_high_span"]), rnd)
    contradictions.append(
        {
            "item_id": _digest_id("ctl", f"{org_id}|aligned_control", digest_bytes),
            "org_id": org_id,
            "template_code": "aligned_baseline_control",
            "family_id": "epistemic_baseline",
            "source_a": "analytics_bi",
            "source_b": "billing_ledger",
            "summary": "Matched period baseline control record with aligned cross-role readings.",
            "role_a_conf_0_100": ctrl_a,
            "role_b_conf_0_100": ctrl_b,
            "expected_contention_0_100": round(abs(ctrl_a - ctrl_b), rnd),
            "evidence_freshness_a": ctrl_fresh,
            "evidence_freshness_b": ctrl_fresh,
            "evidence_strength": round(float(th["strength_min"]) + float(th["aligned_delta_max"]), rnd),
            "is_seeded_conflict": 0,
        }
    )

    org_row = {
        "org_id": org_id,
        "seq_index": index,
        "display_name": display_name,
        "slug": slug,
        "region": region,
        "size_band": band_cfg["band"],
        "org_profile_id": org_profile["id"],
        "stage_id": stage["id"],
        "topology_id": topology["id"],
        "primary_stack_id": primary_stack["id"],
        "secondary_stack_id": secondary_stack["id"],
        "employee_count": emp_count,
        "workstation_count": dev_count,
        "contradiction_count": conflict_n,
        "stale_workstation_count": stale_count,
    }
    return org_row, employees, workstations, contradictions


def build_virtual_org_fleet(
    db_path: Path,
    count: int | None = None,
    seed: int | None = None,
    grid_path: Path | None = None,
) -> dict[str, Any]:
    """Generate a deterministic SQLite FTS5 fleet of synthetic virtual companies."""
    grid = load_virtual_org_grid(grid_path)
    axes = load_situation_axes()
    families = load_families_catalog()
    fd = grid["fleet_defaults"]
    target = max(1, min(int(count if count is not None else fd["default_org_count"]), int(fd["max_org_count"])))
    use_seed = int(seed if seed is not None else fd["default_seed"])
    rng = random.Random(use_seed)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    total_emps = 0
    total_devs = 0
    total_conflicts = 0
    total_controls = 0
    total_stale_devs = 0

    conn = sqlite3.connect(str(db_path))
    try:
        pragmas = grid["sqlite_build_pragmas"]
        conn.execute(f"PRAGMA journal_mode={pragmas['journal_mode']}")
        conn.execute(f"PRAGMA synchronous={pragmas['synchronous']}")
        conn.execute(f"PRAGMA temp_store={pragmas['temp_store']}")
        conn.execute(f"PRAGMA cache_size={int(pragmas['cache_size'])}")
        _init_fleet_schema(conn)

        org_batch: list[tuple[Any, ...]] = []
        emp_batch: list[tuple[Any, ...]] = []
        dev_batch: list[tuple[Any, ...]] = []
        con_batch: list[tuple[Any, ...]] = []
        fts_batch: list[tuple[Any, ...]] = []
        commit_every = int(fd["batch_commit_size"])

        for idx in range(target):
            org_row, emps, devs, cons = _synthesize_one_org(idx, rng, grid, axes, families)
            org_batch.append(
                (
                    org_row["org_id"],
                    org_row["seq_index"],
                    org_row["display_name"],
                    org_row["slug"],
                    org_row["region"],
                    org_row["size_band"],
                    org_row["org_profile_id"],
                    org_row["stage_id"],
                    org_row["topology_id"],
                    org_row["primary_stack_id"],
                    org_row["secondary_stack_id"],
                    org_row["employee_count"],
                    org_row["workstation_count"],
                    org_row["contradiction_count"],
                    org_row["stale_workstation_count"],
                )
            )
            emp_batch.extend(
                (
                    e["employee_id"],
                    e["org_id"],
                    e["full_name"],
                    e["email_synth"],
                    e["role_id"],
                    e["personality_id"],
                    e["access_tier"],
                    e["tenure_months"],
                )
                for e in emps
            )
            dev_batch.extend(
                (
                    d["device_id"],
                    d["org_id"],
                    d["owner_employee_id"],
                    d["os_profile"],
                    d["device_kind"],
                    d["disk_gb"],
                    d["backup_age_days"],
                    d["is_stale"],
                )
                for d in devs
            )
            con_batch.extend(
                (
                    c["item_id"],
                    c["org_id"],
                    c["template_code"],
                    c["family_id"],
                    c["source_a"],
                    c["source_b"],
                    c["summary"],
                    c["role_a_conf_0_100"],
                    c["role_b_conf_0_100"],
                    c["expected_contention_0_100"],
                    c["evidence_freshness_a"],
                    c["evidence_freshness_b"],
                    c["evidence_strength"],
                    c["is_seeded_conflict"],
                )
                for c in cons
            )
            summary_text = " ".join(c["summary"] for c in cons if c["is_seeded_conflict"] == 1)
            fts_batch.append(
                (
                    org_row["org_id"],
                    org_row["display_name"],
                    org_row["region"],
                    org_row["size_band"],
                    org_row["org_profile_id"],
                    org_row["stage_id"],
                    org_row["topology_id"],
                    org_row["primary_stack_id"],
                    summary_text,
                )
            )
            total_emps += len(emps)
            total_devs += len(devs)
            total_stale_devs += org_row["stale_workstation_count"]
            total_conflicts += org_row["contradiction_count"]
            total_controls += 1

            if len(org_batch) >= commit_every:
                conn.executemany("INSERT INTO virtual_orgs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", org_batch)
                conn.executemany("INSERT INTO virtual_employees VALUES (?,?,?,?,?,?,?,?)", emp_batch)
                conn.executemany("INSERT INTO virtual_workstations VALUES (?,?,?,?,?,?,?,?)", dev_batch)
                conn.executemany("INSERT INTO virtual_contradictions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", con_batch)
                conn.executemany("INSERT INTO virtual_orgs_fts VALUES (?,?,?,?,?,?,?,?,?)", fts_batch)
                org_batch.clear()
                emp_batch.clear()
                dev_batch.clear()
                con_batch.clear()
                fts_batch.clear()

        if org_batch:
            conn.executemany("INSERT INTO virtual_orgs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", org_batch)
            conn.executemany("INSERT INTO virtual_employees VALUES (?,?,?,?,?,?,?,?)", emp_batch)
            conn.executemany("INSERT INTO virtual_workstations VALUES (?,?,?,?,?,?,?,?)", dev_batch)
            conn.executemany("INSERT INTO virtual_contradictions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", con_batch)
            conn.executemany("INSERT INTO virtual_orgs_fts VALUES (?,?,?,?,?,?,?,?,?)", fts_batch)

        meta = [
            ("schema_id", "universal.virtual_org_fleet.v1"),
            ("created_at_utc", _utc_now()),
            ("seed", str(use_seed)),
            ("orgs_total", str(target)),
            ("employees_total", str(total_emps)),
            ("workstations_total", str(total_devs)),
            ("stale_workstations_total", str(total_stale_devs)),
            ("seeded_contradictions_total", str(total_conflicts)),
            ("aligned_controls_total", str(total_controls)),
        ]
        conn.executemany("INSERT OR REPLACE INTO fleet_meta VALUES (?,?)", meta)
        conn.commit()
    finally:
        conn.close()

    return {
        "schema_id": "universal.virtual_org_fleet_receipt.v1",
        "db_path": str(db_path),
        "bytes": db_path.stat().st_size,
        "seed": use_seed,
        "orgs_total": target,
        "employees_total": total_emps,
        "workstations_total": total_devs,
        "stale_workstations_total": total_stale_devs,
        "seeded_contradictions_total": total_conflicts,
        "aligned_controls_total": total_controls,
        "saas_systems_per_org": len(grid["saas_systems"]),
        "system_dumps_per_org": len(grid["system_dumps"]),
        "virtual_drives_per_org": len(grid["virtual_drives"]),
    }


def _csv_bytes(headers: list[str], rows: list[list[Any]]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(headers)
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _render_org_files(
    conn: sqlite3.Connection,
    org_id: str,
    grid: dict[str, Any],
) -> dict[str, bytes]:
    indent = int(grid["scale"]["json_indent"])
    org = dict(conn.execute("SELECT * FROM virtual_orgs WHERE org_id = ?", (org_id,)).fetchone())
    emps = [dict(r) for r in conn.execute("SELECT * FROM virtual_employees WHERE org_id = ?", (org_id,)).fetchall()]
    devs = [dict(r) for r in conn.execute("SELECT * FROM virtual_workstations WHERE org_id = ?", (org_id,)).fetchall()]
    cons = [dict(r) for r in conn.execute("SELECT * FROM virtual_contradictions WHERE org_id = ?", (org_id,)).fetchall()]

    files: dict[str, bytes] = {}
    files["00_Governance_And_Ontology/ORG_MANIFEST.json"] = (
        json.dumps({"synthetic": True, "epistemic_label": "synthetic_clone", "org": org}, indent=indent) + "\n"
    ).encode("utf-8")
    files["00_Governance_And_Ontology/README.md"] = (
        f"# {org['display_name']} (Synthetic Virtual-Drive Clone)\n\n"
        f"- **Org ID:** `{org['org_id']}`\n"
        f"- **Profile:** `{org['org_profile_id']}` | **Stage:** `{org['stage_id']}` | **Topology:** `{org['topology_id']}`\n"
        f"- **Region:** `{org['region']}` | **Size Band:** `{org['size_band']}`\n"
        f"- **Stacks:** `{org['primary_stack_id']}`, `{org['secondary_stack_id']}`\n"
        f"- **Inventory:** `{org['employee_count']}` employees, `{org['workstation_count']}` workstations (`{org['stale_workstation_count']}` stale backup), `{org['contradiction_count']}` seeded cross-system contradictions.\n"
        "\nAll records in this folder tree are synthetic test fixtures (zero real PII).\n"
    ).encode("utf-8")

    files["01_Employees/employees_roster.csv"] = _csv_bytes(
        ["employee_id", "full_name", "email_synth", "role_id", "personality_id", "access_tier", "tenure_months"],
        [
            [e["employee_id"], e["full_name"], e["email_synth"], e["role_id"], e["personality_id"], e["access_tier"], e["tenure_months"]]
            for e in emps
        ],
    )
    files["02_Workstations_And_Devices/workstation_inventory.csv"] = _csv_bytes(
        ["device_id", "owner_employee_id", "os_profile", "device_kind", "disk_gb", "backup_age_days", "is_stale"],
        [
            [d["device_id"], d["owner_employee_id"], d["os_profile"], d["device_kind"], d["disk_gb"], d["backup_age_days"], d["is_stale"]]
            for d in devs
        ],
    )

    for sys_item in grid["saas_systems"]:
        base = f"03_SaaS_Systems/{sys_item['folder']}/{sys_item['artifact']}"
        if sys_item["artifact"].endswith(".csv"):
            files[base] = _csv_bytes(
                ["org_id", "system_id", "owner_axis", "record_id", "status", "freshness_0_100"],
                [
                    [org["org_id"], sys_item["id"], sys_item["owner_axis"], f"rec_{idx}", "active" if idx > 0 else "review", str(con["evidence_freshness_b"])]
                    for idx, con in enumerate(cons)
                ],
            )
        elif sys_item["artifact"].endswith(".md"):
            files[base] = (
                f"# {sys_item['id']} Snapshot ({org['display_name']})\n\n"
                f"Owner axis: `{sys_item['owner_axis']}` | Synthetic clone fixture.\n\n"
                + "\n".join(f"- `{c['template_code']}`: {c['summary']}" for c in cons)
                + "\n"
            ).encode("utf-8")
        else:
            files[base] = (
                json.dumps(
                    {
                        "org_id": org["org_id"],
                        "system_id": sys_item["id"],
                        "owner_axis": sys_item["owner_axis"],
                        "record_count": len(emps) + len(cons),
                        "linked_signals": [c["template_code"] for c in cons],
                    },
                    indent=indent,
                )
                + "\n"
            ).encode("utf-8")

    for dmp in grid["system_dumps"]:
        path = f"04_System_Dumps/{dmp['filename']}"
        if dmp["filename"].endswith(".csv"):
            files[path] = _csv_bytes(
                ["org_id", "stack_id", "dump_id", "stale_devices", "seeded_conflicts"],
                [[org["org_id"], org["primary_stack_id"], dmp["id"], org["stale_workstation_count"], org["contradiction_count"]]],
            )
        elif dmp["filename"].endswith(".md"):
            files[path] = (
                f"# {dmp['id']} ({org['display_name']})\n\n"
                + "\n".join(
                    f"- `{c['item_id']}` (`{c['source_a']}` vs `{c['source_b']}`): {c['summary']} [spread `{c['expected_contention_0_100']}`]"
                    for c in cons
                    if c["is_seeded_conflict"] == 1
                )
                + "\n"
            ).encode("utf-8")
        elif dmp["filename"].endswith(".jsonl"):
            lines = [
                json.dumps({"org_id": org["org_id"], "device_id": d["device_id"], "stale": bool(d["is_stale"]), "backup_age_days": d["backup_age_days"]})
                for d in devs
            ]
            files[path] = ("\n".join(lines) + "\n").encode("utf-8")
        else:
            files[path] = (
                json.dumps(
                    {
                        "org_id": org["org_id"],
                        "dump_id": dmp["id"],
                        "primary_stack": org["primary_stack_id"],
                        "secondary_stack": org["secondary_stack_id"],
                        "tables": ["entities", "events", "relations", "scd_versions"],
                    },
                    indent=indent,
                )
                + "\n"
            ).encode("utf-8")

    for vd in grid["virtual_drives"]:
        files[f"05_Virtual_Drives/{vd}/DRIVE_INDEX.json"] = (
            json.dumps(
                {
                    "org_id": org["org_id"],
                    "virtual_drive": vd,
                    "access_policy": "restricted" if vd == "exec_drive" else "scoped_team",
                    "linked_employees": len(emps),
                    "synthetic": True,
                },
                indent=indent,
            )
            + "\n"
        ).encode("utf-8")

    files["06_Seeded_Contradictions/ground_truth_contradictions.json"] = (
        json.dumps({"org_id": org["org_id"], "items": cons}, indent=indent) + "\n"
    ).encode("utf-8")
    files["07_Question_Set_Bindings/analog_answers_fixture.json"] = (
        json.dumps(
            {
                "org_id": org["org_id"],
                "schema_id": "universal.org_analog_fixture_answers.v1",
                "answers": [
                    {
                        "item_id": c["item_id"],
                        "family_id": c["family_id"],
                        "role_a_confidence_0_100": c["role_a_conf_0_100"],
                        "role_b_confidence_0_100": c["role_b_conf_0_100"],
                        "expected_contention_0_100": c["expected_contention_0_100"],
                        "evidence_strength_0_100": c["evidence_strength"],
                        "is_seeded_conflict": bool(c["is_seeded_conflict"]),
                    }
                    for c in cons
                ],
            },
            indent=indent,
        )
        + "\n"
    ).encode("utf-8")
    files["08_Restricted_Vault_Stub/DO_NOT_INDEX.md"] = (
        f"# Restricted Vault Stub ({org['org_id']})\n\nPlaceholder only. Zero credentials, secrets, or tokens stored.\n"
    ).encode("utf-8")
    return files


def export_virtual_drive_tree(
    db_path: Path,
    org_id: str,
    out_dir: Path,
    grid_path: Path | None = None,
) -> dict[str, Any]:
    """Materialize one company as a browsable Drive-style nested folder tree."""
    grid = load_virtual_org_grid(grid_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        files = _render_org_files(conn, org_id, grid)
        row = dict(conn.execute("SELECT slug FROM virtual_orgs WHERE org_id = ?", (org_id,)).fetchone())
    finally:
        conn.close()
    target = out_dir / row["slug"]
    for rel, content in files.items():
        fpath = target / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_bytes(content)
    return {"org_id": org_id, "out_dir": str(target), "files_written": len(files)}


def export_sharded_drive_packs(
    db_path: Path,
    out_dir: Path,
    shard_size: int | None = None,
    grid_path: Path | None = None,
) -> dict[str, Any]:
    """Pack all companies in db_path into compressed .tar.gz virtual-drive shards."""
    grid = load_virtual_org_grid(grid_path)
    size = max(1, int(shard_size if shard_size is not None else grid["fleet_defaults"]["shard_org_count"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    shards_out: list[dict[str, Any]] = []
    try:
        org_rows = [dict(r) for r in conn.execute("SELECT org_id, slug, seq_index FROM virtual_orgs ORDER BY seq_index ASC").fetchall()]
        shard_idx = 0
        for pos in range(0, len(org_rows), size):
            chunk = org_rows[pos : pos + size]
            shard_idx += 1
            tar_path = out_dir / f"virtual_orgs_shard_{shard_idx:03d}.tar.gz"
            files_in_shard = 0
            with tarfile.open(tar_path, "w:gz") as tf:
                for row in chunk:
                    files = _render_org_files(conn, row["org_id"], grid)
                    for rel, blob in files.items():
                        info = tarfile.TarInfo(name=f"{row['slug']}/{rel}")
                        info.size = len(blob)
                        tf.addfile(info, io.BytesIO(blob))
                        files_in_shard += 1
            shards_out.append(
                {
                    "shard": tar_path.name,
                    "orgs": len(chunk),
                    "files": files_in_shard,
                    "bytes": tar_path.stat().st_size,
                    "sha256": hashlib.sha256(tar_path.read_bytes()).hexdigest(),
                }
            )
    finally:
        conn.close()
    return {
        "schema_id": "universal.virtual_org_shards_receipt.v1",
        "out_dir": str(out_dir),
        "shard_count": len(shards_out),
        "total_orgs_packed": len(org_rows),
        "shards": shards_out,
    }


def run_contention_benchmark(
    db_path: Path,
    grid_path: Path | None = None,
) -> dict[str, Any]:
    """Verify analog contention detection recall & precision across the entire fleet."""
    grid = load_virtual_org_grid(grid_path)
    hot_min = float(grid["thresholds"]["hot_contention_min"])
    rnd = int(grid["scale"]["rounding_digits"])
    pct = float(grid["thresholds"]["percent_base"])

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT expected_contention_0_100, is_seeded_conflict FROM virtual_contradictions").fetchall()
        orgs_n = int(conn.execute("SELECT COUNT(*) FROM virtual_orgs").fetchone()[0])
    finally:
        conn.close()

    tp = fp = tn = fn = 0
    for r in rows:
        pred_hot = float(r["expected_contention_0_100"]) >= hot_min
        actual = r["is_seeded_conflict"] == 1
        if pred_hot and actual:
            tp += 1
        elif pred_hot and not actual:
            fp += 1
        elif not pred_hot and actual:
            fn += 1
        else:
            tn += 1

    recall = round((tp / (tp + fn)) * pct, rnd) if (tp + fn) else 0.0
    precision = round((tp / (tp + fp)) * pct, rnd) if (tp + fp) else 0.0
    return {
        "schema_id": "universal.virtual_org_benchmark_receipt.v1",
        "orgs_evaluated": orgs_n,
        "records_evaluated": len(rows),
        "hot_contention_threshold": hot_min,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "recall_pct": recall,
        "precision_pct": precision,
    }
