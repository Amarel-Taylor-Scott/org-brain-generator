"""Cloud-upgrade exporter emitting bulk-upsert edge vault bundles from local Org Brains.

Bridges open-source local SQLite catalogs, canonical organization rows, or generated
Org Brain workspaces into a `POST /api/v1/scoped-records/bulk-upsert`-compatible JSON
bundle (`universal.edge_vault_upsert_bundle.v1`). Baseline facts and verified controls
export as `approved`, while seeded contradictions, bitemporal claim discrepancies, and
pending interrogatory probes export as `draft` so `HOLD_PENDING_DRAFT` activates
immediately upon ingestion into a `hosted_edge_vault`.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from .analog_tagging import _load_json_object, _resolve_config_file, load_question_sets
from .blueprint import validate_blueprint
from .canonical_bridge import load_canonical_bridge_grid, normalize_canonical_org_row
from .gates import SecretFirewallGate
from .grid_runtime import load_config
from .question_set_engine import select_adaptive_next_batch

_EXPORTER_GRID_FILE = "edge_exporter_grid.json"
_EXPORTER_GRID_ENV = "ORG_BRAIN_EDGE_EXPORTER_GRID_PATH"
_TOPIC_CLEAN_RE = re.compile(r"[^a-z0-9._-]+")


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_edge_exporter_grid(path: Path | None = None) -> dict[str, Any]:
    """Load declarative edge-bundle exporter thresholds, statuses, and upload contract."""
    return _load_json_object(
        _resolve_config_file(_EXPORTER_GRID_FILE, _EXPORTER_GRID_ENV, path),
        (
            "schema_id",
            "bundle_schema_id",
            "limits",
            "statuses",
            "tier_thresholds",
            "upload_contract",
            "default_tags",
        ),
    )


def _normalize_topic_key(raw_key: str, max_len: int) -> str:
    cleaned = _TOPIC_CLEAN_RE.sub("_", str(raw_key).strip().lower()).strip("._-")
    if not cleaned:
        cleaned = "record_entry"
    return cleaned[:max_len]


def _dedupe_tags(tags: list[str]) -> list[str]:
    seen: list[str] = []
    for item in tags:
        token = _TOPIC_CLEAN_RE.sub("_", str(item).strip().lower()).strip("._-")
        if token and token not in seen:
            seen.append(token)
    return seen


def _make_record(
    topic_key: str,
    title: str,
    body_text: str,
    status: str,
    source_ref: str,
    tags: list[str],
    max_topic_len: int,
) -> dict[str, Any]:
    return {
        "topic_key": _normalize_topic_key(topic_key, max_topic_len),
        "title": str(title).strip(),
        "body_text": str(body_text).strip(),
        "status": str(status).strip(),
        "source_ref": str(source_ref).strip(),
        "tags": _dedupe_tags(tags),
    }


def recommend_tier_fit(
    rule_count: int,
    approved_count: int = 0,
    draft_count: int = 0,
    vault_count: int | None = None,
    exporter_grid: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically recommend a hosted_edge_vault plan tier from grid thresholds."""
    grid = exporter_grid or load_edge_exporter_grid()
    limits = grid["limits"]
    statuses = grid["statuses"]
    tiers: list[dict[str, Any]] = list(grid["tier_thresholds"])
    active_vaults = max(1, int(vault_count if vault_count is not None else limits["default_vault_count"]))
    total_rules = max(0, int(rule_count))

    chosen: dict[str, Any] = tiers[-1]
    for tier in tiers:
        max_rules = tier.get("max_rules")
        max_vaults = tier.get("max_vaults")
        rules_ok = max_rules is None or total_rules <= int(max_rules)
        vaults_ok = max_vaults is None or active_vaults <= int(max_vaults)
        if rules_ok and vaults_ok:
            chosen = tier
            break

    tier_id = str(chosen["tier_id"])
    chosen_max_rules = chosen.get("max_rules")
    chosen_max_vaults = chosen.get("max_vaults")
    evaluated = [
        {
            "tier_id": str(item["tier_id"]),
            "max_rules": int(item["max_rules"]) if item.get("max_rules") is not None else None,
            "max_vaults": int(item["max_vaults"]) if item.get("max_vaults") is not None else None,
        }
        for item in tiers
    ]

    if chosen_max_rules is not None and chosen_max_vaults is not None:
        rationale = (
            f"Exported bundle has {total_rules} rules across {active_vaults} vault(s), "
            f"fitting {tier_id} (<= {int(chosen_max_rules)} rules, <= {int(chosen_max_vaults)} vault)."
        )
    else:
        rationale = (
            f"Exported bundle requires {tier_id} capacity ({total_rules} rules across "
            f"{active_vaults} vault(s) exceeds single-vault tier ceilings)."
        )

    return {
        "recommended_tier": tier_id,
        "recommended_label": str(chosen["label"]),
        "rule_count": total_rules,
        "approved_rule_count": max(0, int(approved_count)),
        "draft_hold_count": max(0, int(draft_count)),
        "vault_count": active_vaults,
        "tier_max_rules": int(chosen_max_rules) if chosen_max_rules is not None else None,
        "tier_max_vaults": int(chosen_max_vaults) if chosen_max_vaults is not None else None,
        "hold_pending_draft_activates": int(draft_count) > 0,
        "hold_signal_code": str(statuses["hold_signal_code"]),
        "evaluated_thresholds": evaluated,
        "rationale": rationale,
    }


def _build_upload_instructions(
    brain_id: str,
    primary_namespace: str,
    bundle_filename: str,
    exporter_grid: dict[str, Any],
) -> dict[str, Any]:
    contract = exporter_grid["upload_contract"]
    endpoint_env = str(contract["endpoint_env_var"])
    api_key_env = str(contract["api_key_env_var"])
    endpoint_path = str(contract["endpoint_path"])
    ns_header = str(contract["namespace_header"])
    method = str(contract["http_method"])
    curl_cmd = (
        f"curl -fsSL -X {method} \"${{{endpoint_env}}}{endpoint_path}\" "
        f"-H \"Authorization: Bearer ${{{api_key_env}}}\" "
        f"-H \"Content-Type: application/json\" "
        f"-H \"{ns_header}: {primary_namespace}\" "
        f"--data-binary @{bundle_filename}"
    )
    return {
        "target_surface": str(contract["target_surface"]),
        "endpoint_slot_kind": str(contract["endpoint_slot_kind"]),
        "brain_id": brain_id,
        "target_namespace": primary_namespace,
        "http_method": method,
        "endpoint_path": endpoint_path,
        "required_env_vars": [endpoint_env, api_key_env],
        "headers_env_template": {
            "Authorization": f"Bearer ${{{api_key_env}}}",
            "Content-Type": "application/json",
            ns_header: primary_namespace,
        },
        "curl_env_only_command": curl_cmd,
        "draft_gate_behavior": str(contract["draft_gate_note"]),
    }


def _records_from_blueprint_controls(
    bp_dict: dict[str, Any],
    regime_name: str,
    source_prefix: str,
    exporter_grid: dict[str, Any],
) -> list[dict[str, Any]]:
    statuses = exporter_grid["statuses"]
    approved = str(statuses["baseline_fact_or_control"])
    base_tags = list(exporter_grid["default_tags"]["baseline"])
    max_topic = int(exporter_grid["limits"]["max_topic_key_length"])
    brain_id = str(bp_dict["brain_id"])
    storage = dict(bp_dict["storage"])
    graph = dict(bp_dict["graph"])
    security = dict(bp_dict["security"])
    emb = dict(bp_dict["embedding_slot"])
    inf = dict(bp_dict["inference"])
    sync = dict(bp_dict["sync"])
    temporal = dict(bp_dict["temporal"])
    namespaces = list(bp_dict.get("namespaces", []))

    ns_summary = ", ".join(
        f"{item['name']}({item['role']},ro={bool(item.get('read_only', False))})"
        for item in namespaces
    )

    records = [
        _make_record(
            topic_key="control.architecture_axes",
            title=f"Architecture and Composable Stack ({brain_id})",
            body_text=(
                f"Workspace {brain_id} runs under regime={regime_name} with preset_kind={bp_dict.get('preset_kind')}, "
                f"storage_backend={storage.get('backend')}, graph_backend={graph.get('backend')}, "
                f"embedding_backend={emb.get('backend')}, inference_provider={inf.get('provider')}, "
                f"queue_backend={sync.get('queue_backend')}, handshake_and_auth={security.get('handshake_and_auth')}."
            ),
            status=approved,
            source_ref=f"{source_prefix}:blueprint.composable_axes",
            tags=[*base_tags, "architecture", str(storage.get("backend", "storage"))],
            max_topic_len=max_topic,
        ),
        _make_record(
            topic_key="control.tenant_isolation_and_security",
            title=f"Tenant Partition Isolation and Secret Firewall ({brain_id})",
            body_text=(
                f"Isolation mode={security.get('tenant_isolation_mode')}, "
                f"secret_firewall={bool(security.get('secret_firewall', True))}, "
                f"local_inference_fallback=False, missing_token_fallback={inf.get('fallback_on_missing_token')}. "
                f"Declared namespaces: {ns_summary}."
            ),
            status=approved,
            source_ref=f"{source_prefix}:blueprint.security",
            tags=[*base_tags, "security", "tenant_isolation"],
            max_topic_len=max_topic,
        ),
        _make_record(
            topic_key="control.temporal_graph_and_sync",
            title=f"Temporal SCD2, Graph Hop Bound, and Lamport Sync ({brain_id})",
            body_text=(
                f"scd2_enabled={bool(temporal.get('scd2_enabled', True))}, "
                f"bitemporal_enabled={bool(temporal.get('bitemporal_enabled', False))}, "
                f"default_hops={graph.get('default_hops')}, max_hops={graph.get('max_hops')}, "
                f"crdt_enabled={bool(sync.get('crdt_enabled', True))} ({sync.get('strategy', 'lamport_append_only')})."
            ),
            status=approved,
            source_ref=f"{source_prefix}:blueprint.temporal_graph_sync",
            tags=[*base_tags, "temporal", "graph", "crdt"],
            max_topic_len=max_topic,
        ),
    ]
    return records


def _records_from_overlay_contradictions(
    overlay: dict[str, Any],
    source_prefix: str,
    exporter_grid: dict[str, Any],
) -> list[dict[str, Any]]:
    statuses = exporter_grid["statuses"]
    draft = str(statuses["contradiction_or_pending_probe"])
    hold_code = str(statuses["hold_signal_code"])
    c_tags = list(exporter_grid["default_tags"]["contradiction"])
    limits = exporter_grid["limits"]
    max_topic = int(limits["max_topic_key_length"])
    round_digits = int(limits["score_round_digits"])

    raw_items: list[dict[str, Any]] = []
    for key in ("seeded_smb_contradictions", "seeded_contradictions"):
        entries = overlay.get(key)
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict):
                    raw_items.append(entry)

    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        code = str(item.get("code") or item.get("template_code") or f"conflict_{idx}")
        family_id = str(item.get("family_id") or "epistemic_baseline")
        src_a = str(item.get("source_a") or "primary_source")
        src_b = str(item.get("source_b") or "secondary_source")
        summary = str(item.get("summary") or f"Unreconciled state divergence detected for {code}.")
        contention_val = item.get("contention_0_100")
        contention_str = (
            f" contention_0_100={round(float(contention_val), round_digits)}"
            if isinstance(contention_val, (int, float))
            else ""
        )
        item_ref = str(item.get("item_id") or f"{code}_{idx}")
        out.append(
            _make_record(
                topic_key=f"contradiction.{code}.{idx}",
                title=f"Contradiction Hold ({code}): {src_a} vs {src_b}",
                body_text=(
                    f"[{hold_code}] {summary} "
                    f"Conflicting sources: {src_a} vs {src_b} (family={family_id}{contention_str})."
                ),
                status=draft,
                source_ref=f"{source_prefix}:contradiction:{item_ref}",
                tags=[*c_tags, family_id, code],
                max_topic_len=max_topic,
            )
        )

    if not out and isinstance(overlay.get("contradiction_count"), int):
        placeholder_cap = min(
            max(0, int(overlay["contradiction_count"])),
            int(limits["max_synthetic_contradiction_placeholders"]),
        )
        idx = 0
        while idx < placeholder_cap:
            out.append(
                _make_record(
                    topic_key=f"contradiction.seeded_divergence.{idx}",
                    title=f"Contradiction Hold (seeded_divergence_{idx})",
                    body_text=(
                        f"[{hold_code}] Unreconciled multi-role policy divergence slot {idx} "
                        "flagged in canonical organization overlay; requires verification before promotion."
                    ),
                    status=draft,
                    source_ref=f"{source_prefix}:contradiction_count:{idx}",
                    tags=[*c_tags, "epistemic_baseline"],
                    max_topic_len=max_topic,
                )
            )
            idx += 1

    return out


def _records_from_qset_batch(
    qset_items: list[dict[str, Any]],
    exporter_grid: dict[str, Any],
) -> list[dict[str, Any]]:
    statuses = exporter_grid["statuses"]
    draft = str(statuses["contradiction_or_pending_probe"])
    hold_code = str(statuses["hold_signal_code"])
    i_tags = list(exporter_grid["default_tags"]["interrogatory"])
    max_topic = int(exporter_grid["limits"]["max_topic_key_length"])

    out: list[dict[str, Any]] = []
    for item in qset_items:
        set_id = str(item["set_id"])
        family_id = str(item.get("family_id", "epistemic_baseline"))
        role_id = str(item.get("role_id", "operations_lead"))
        situation_id = str(item.get("situation_id", "baseline_review"))
        explicit_p = str(item.get("explicit_probe", "")).strip()
        implicit_p = str(item.get("implicit_probe", "")).strip()
        falsifier_p = str(item.get("falsifier_probe", "")).strip()
        artifacts = item.get("evidence_artifacts") or []
        art_str = ", ".join(str(a) for a in artifacts) if isinstance(artifacts, list) and artifacts else "primary_records"
        routing_tags = item.get("routing_tags") if isinstance(item.get("routing_tags"), list) else []
        out.append(
            _make_record(
                topic_key=f"interrogatory.{family_id}.{set_id}",
                title=f"Pending Interrogatory ({family_id}): {role_id} on {situation_id}",
                body_text=(
                    f"[{hold_code}] Explicit probe: {explicit_p} "
                    f"Implicit probe: {implicit_p} "
                    f"Falsifier check: {falsifier_p} "
                    f"Required evidence artifacts: {art_str}."
                ),
                status=draft,
                source_ref=f"question_set_catalog:{set_id}",
                tags=[*i_tags, family_id, role_id, *(str(t) for t in routing_tags)],
                max_topic_len=max_topic,
            )
        )
    return out


def _records_from_default_analog_probes(
    brain_id: str,
    exporter_grid: dict[str, Any],
) -> list[dict[str, Any]]:
    statuses = exporter_grid["statuses"]
    draft = str(statuses["contradiction_or_pending_probe"])
    hold_code = str(statuses["hold_signal_code"])
    i_tags = list(exporter_grid["default_tags"]["interrogatory"])
    limits = exporter_grid["limits"]
    max_topic = int(limits["max_topic_key_length"])
    take = max(1, int(limits["default_workspace_probe_count"]))

    qsets_doc = load_question_sets()
    sets_list = list(qsets_doc.get("question_sets", []))
    out: list[dict[str, Any]] = []
    for qset in sets_list:
        if len(out) >= take:
            break
        set_id = str(qset.get("set_id", "baseline_set"))
        questions = list(qset.get("questions", []))
        if not questions:
            continue
        first_q = dict(questions[0])
        q_id = str(first_q.get("question_id", f"{set_id}_q0"))
        prompt = str(first_q.get("prompt", "")).strip()
        falsifier = str(first_q.get("falsification_check", "")).strip()
        probe = str(first_q.get("contention_probe", "")).strip()
        out.append(
            _make_record(
                topic_key=f"interrogatory.{set_id}.{q_id}",
                title=f"Pending Verification Probe ({set_id}): {q_id}",
                body_text=(
                    f"[{hold_code}] Workspace {brain_id} onboarding question: {prompt} "
                    f"Contention probe: {probe} Falsification check: {falsifier}"
                ),
                status=draft,
                source_ref=f"analog_question_sets:{set_id}:{q_id}",
                tags=[*i_tags, set_id],
                max_topic_len=max_topic,
            )
        )
    return out


def _extract_sqlite_workspace_records(
    sqlite_files: list[Path],
    exporter_grid: dict[str, Any],
) -> list[dict[str, Any]]:
    statuses = exporter_grid["statuses"]
    approved = str(statuses["baseline_fact_or_control"])
    draft = str(statuses["contradiction_or_pending_probe"])
    hold_code = str(statuses["hold_signal_code"])
    ws_tags = list(exporter_grid["default_tags"]["workspace_record"])
    c_tags = list(exporter_grid["default_tags"]["contradiction"])
    max_topic = int(exporter_grid["limits"]["max_topic_key_length"])

    extracted: list[dict[str, Any]] = []
    for db_file in sqlite_files:
        conn = sqlite3.connect(str(db_file))
        conn.row_factory = sqlite3.Row
        try:
            tables = {
                str(r["name"])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if "records" in tables:
                rows = conn.execute(
                    "SELECT record_id, namespace, entity_key, title, body, metadata_json "
                    "FROM records WHERE is_current = 1 ORDER BY namespace, entity_key, record_id"
                ).fetchall()
                for row in rows:
                    raw_meta = row["metadata_json"]
                    meta = (
                        json.loads(raw_meta)
                        if isinstance(raw_meta, str) and raw_meta.strip()
                        else {}
                    )
                    if not isinstance(meta, dict):
                        meta = {}
                    is_draft = (
                        str(meta.get("status", "")).lower() == draft
                        or bool(meta.get("contradiction"))
                        or bool(meta.get("pending_interrogatory"))
                        or bool(meta.get("hold_pending_draft"))
                    )
                    rec_status = draft if is_draft else approved
                    extra_tags = meta.get("tags") if isinstance(meta.get("tags"), list) else []
                    tag_list = [*ws_tags, str(row["namespace"]), *(str(t) for t in extra_tags)]
                    if is_draft:
                        tag_list.extend(c_tags)
                    extracted.append(
                        _make_record(
                            topic_key=f"record.{row['namespace']}.{row['entity_key']}",
                            title=str(row["title"]),
                            body_text=str(row["body"]),
                            status=rec_status,
                            source_ref=f"sqlite:{db_file.name}:records:{row['record_id']}",
                            tags=tag_list,
                            max_topic_len=max_topic,
                        )
                    )

            if "claims" in tables:
                discrepancies = conn.execute(
                    "SELECT a.namespace, a.entity_key, a.predicate, "
                    "a.claim_id AS claim_a, a.value_text AS value_a, "
                    "b.claim_id AS claim_b, b.value_text AS value_b "
                    "FROM claims AS a "
                    "JOIN claims AS b "
                    "  ON a.entity_key = b.entity_key "
                    " AND a.predicate = b.predicate "
                    " AND a.claim_id < b.claim_id "
                    " AND a.value_text <> b.value_text "
                    "WHERE a.is_current = 1 AND b.is_current = 1 "
                    "ORDER BY a.entity_key, a.predicate, a.claim_id, b.claim_id"
                ).fetchall()
                for idx, d_row in enumerate(discrepancies):
                    extracted.append(
                        _make_record(
                            topic_key=f"contradiction.claim_mismatch.{d_row['entity_key']}.{d_row['predicate']}.{idx}",
                            title=(
                                f"Bitemporal Claim Discrepancy: {d_row['entity_key']}.{d_row['predicate']}"
                            ),
                            body_text=(
                                f"[{hold_code}] Active claim {d_row['claim_a']} asserts "
                                f"'{d_row['value_a']}' while active claim {d_row['claim_b']} asserts "
                                f"'{d_row['value_b']}' in namespace {d_row['namespace']}."
                            ),
                            status=draft,
                            source_ref=(
                                f"sqlite:{db_file.name}:claims:{d_row['claim_a']}_vs_{d_row['claim_b']}"
                            ),
                            tags=[*c_tags, "bitemporal_discrepancy", str(d_row["namespace"])],
                            max_topic_len=max_topic,
                        )
                    )
        finally:
            conn.close()
    return extracted


def _export_from_canonical_org(
    org_db_path: Path,
    canonical_org_id: str,
    qset_db_path: Path | None,
    regime: str | None,
    qset_budget: int | None,
    exporter_grid: dict[str, Any],
) -> tuple[str, str, str, list[dict[str, Any]], dict[str, Any]]:
    if not org_db_path.is_file():
        raise FileNotFoundError(f"Canonical org database not found: {org_db_path}")

    bridge_grid = load_canonical_bridge_grid()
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

    row_dict = dict(row_obj)
    raw_overlay = row_dict.get("synthetic_overlay_json")
    overlay = (
        json.loads(raw_overlay)
        if isinstance(raw_overlay, str) and raw_overlay.strip()
        else (raw_overlay if isinstance(raw_overlay, dict) else {})
    )

    normalized = normalize_canonical_org_row(row_dict, bridge_grid=bridge_grid)
    cfg = load_config(regime=regime)
    bp = validate_blueprint(normalized["blueprint_raw"], cfg=cfg)
    bp_dict = bp.to_dict()
    brain_id = bp.brain_id
    tenant_ns = bp.tenant_namespaces()
    primary_ns = tenant_ns[0] if tenant_ns else bp.namespaces[0].name

    envelope = normalized["tenant_context_envelope"]
    ext = envelope["external_entity_summary"]
    routing = envelope["org_brain_routing"]
    statuses = exporter_grid["statuses"]
    approved = str(statuses["baseline_fact_or_control"])
    base_tags = list(exporter_grid["default_tags"]["baseline"])
    limits = exporter_grid["limits"]
    max_topic = int(limits["max_topic_key_length"])

    records = _records_from_blueprint_controls(
        bp_dict=bp_dict,
        regime_name=cfg.regime,
        source_prefix=f"canonical_org:{canonical_org_id}",
        exporter_grid=exporter_grid,
    )

    records.append(
        _make_record(
            topic_key="baseline.entity_profile",
            title=f"Canonical Organization Baseline ({ext['display_name'] or brain_id})",
            body_text=(
                f"canonical_org_id={canonical_org_id}, brain_id={brain_id}, "
                f"source_tier={ext['source_tier']}, region={ext['state_or_region']}, "
                f"city={ext['city']}, staff_count={ext['staff_count']}, "
                f"org_profile_id={routing['org_profile_id']}, stage_id={routing['stage_id']}, "
                f"topology_id={routing['topology_id']}."
            ),
            status=approved,
            source_ref=f"canonical_org:{canonical_org_id}:entity_summary",
            tags=[*base_tags, "entity_profile", str(ext["source_tier"])],
            max_topic_len=max_topic,
        )
    )

    records.append(
        _make_record(
            topic_key="baseline.systems_and_roles",
            title=f"Active Stack, Source Systems, and Role Topology ({brain_id})",
            body_text=(
                f"active_stack_ids={routing['active_stack_ids']}, "
                f"active_role_ids={routing['active_role_ids']}, "
                f"source_systems={routing['source_systems']}, "
                f"virtual_drives={routing['virtual_drives']}."
            ),
            status=approved,
            source_ref=f"canonical_org:{canonical_org_id}:routing",
            tags=[*base_tags, "systems_inventory", str(routing["org_profile_id"])],
            max_topic_len=max_topic,
        )
    )

    records.extend(
        _records_from_overlay_contradictions(
            overlay=overlay,
            source_prefix=f"canonical_org:{canonical_org_id}",
            exporter_grid=exporter_grid,
        )
    )

    if qset_db_path is not None:
        if not qset_db_path.is_file():
            raise FileNotFoundError(f"Question-set database not found: {qset_db_path}")
        budget_val = min(
            max(
                int(limits["min_qset_budget"]),
                int(qset_budget if qset_budget is not None else limits["default_qset_budget"]),
            ),
            int(limits["max_qset_budget"]),
        )
        batch = select_adaptive_next_batch(
            db_path=qset_db_path,
            org_id=brain_id,
            org_profile_id=str(routing["org_profile_id"]),
            active_stacks=list(routing["active_stack_ids"]),
            active_roles=list(routing["active_role_ids"]),
            stage_id=str(routing["stage_id"]),
            topology_id=str(routing["topology_id"]),
            budget=budget_val,
        )
        records.extend(_records_from_qset_batch(batch, exporter_grid=exporter_grid))
    elif not any(r["status"] == str(statuses["contradiction_or_pending_probe"]) for r in records):
        records.extend(_records_from_default_analog_probes(brain_id, exporter_grid=exporter_grid))

    provenance = {
        "source_mode": "canonical_org",
        "canonical_org_id": canonical_org_id,
        "org_profile_id": str(routing["org_profile_id"]),
        "topology_id": str(routing["topology_id"]),
        "preset_selected": str(normalized["preset_selected"]),
        "question_set_catalog_attached": qset_db_path is not None,
    }
    return brain_id, primary_ns, cfg.regime, records, provenance


def _export_from_workspace_dir(
    workspace_dir: Path,
    regime: str | None,
    exporter_grid: dict[str, Any],
) -> tuple[str, str, str, list[dict[str, Any]], dict[str, Any]]:
    if not workspace_dir.is_dir():
        raise FileNotFoundError(f"Workspace directory not found: {workspace_dir}")

    ws_root = workspace_dir
    container_root = workspace_dir
    if not (ws_root / "blueprint.json").is_file() and (workspace_dir / "workspace" / "blueprint.json").is_file():
        ws_root = workspace_dir / "workspace"

    bp_path = ws_root / "blueprint.json"
    if not bp_path.is_file():
        raise FileNotFoundError(f"blueprint.json not found in workspace directory: {workspace_dir}")

    bp_raw = json.loads(bp_path.read_text(encoding="utf-8"))
    cfg = load_config(regime=regime)
    bp = validate_blueprint(bp_raw, cfg=cfg)
    bp_dict = bp.to_dict()
    brain_id = bp.brain_id
    tenant_ns = bp.tenant_namespaces()
    primary_ns = tenant_ns[0] if tenant_ns else bp.namespaces[0].name

    records = _records_from_blueprint_controls(
        bp_dict=bp_dict,
        regime_name=cfg.regime,
        source_prefix=f"workspace:{brain_id}",
        exporter_grid=exporter_grid,
    )

    sqlite_candidates = sorted(
        {
            *ws_root.glob("*.sqlite"),
            *ws_root.glob("*.db"),
        }
    )
    records.extend(_extract_sqlite_workspace_records(sqlite_candidates, exporter_grid=exporter_grid))

    pack_files = sorted(
        {
            *container_root.glob("interview_pack/*_interview_pack.json"),
            *ws_root.glob("interview_pack/*_interview_pack.json"),
        }
    )
    for pack_file in pack_files:
        pack_doc = json.loads(pack_file.read_text(encoding="utf-8"))
        qsets = pack_doc.get("question_sets")
        if isinstance(qsets, list):
            records.extend(_records_from_qset_batch(qsets, exporter_grid=exporter_grid))

    draft_status = str(exporter_grid["statuses"]["contradiction_or_pending_probe"])
    if not any(r["status"] == draft_status for r in records):
        records.extend(_records_from_default_analog_probes(brain_id, exporter_grid=exporter_grid))

    provenance = {
        "source_mode": "generated_workspace",
        "workspace_name": ws_root.name,
        "preset_kind": bp.preset_kind,
        "storage_backend": bp.storage.backend,
        "sqlite_databases_scanned": [p.name for p in sqlite_candidates],
        "interview_packs_scanned": [p.name for p in pack_files],
    }
    return brain_id, primary_ns, cfg.regime, records, provenance


def export_edge_bundle(
    out_path: Path | None = None,
    *,
    org_db_path: Path | None = None,
    canonical_org_id: str | None = None,
    qset_db_path: Path | None = None,
    workspace_dir: Path | None = None,
    regime: str | None = None,
    qset_budget: int | None = None,
    vault_count: int | None = None,
    exporter_grid_path: Path | None = None,
) -> dict[str, Any]:
    """Build and optionally write a bulk-upsert edge vault JSON bundle."""
    has_org_source = org_db_path is not None or canonical_org_id is not None
    has_ws_source = workspace_dir is not None
    if has_org_source and has_ws_source:
        raise ValueError("Specify either (--org-db and --org-id) or --workspace-dir, not both.")
    if not has_org_source and not has_ws_source:
        raise ValueError("Either (--org-db and --org-id) or --workspace-dir is required.")
    if has_org_source and (org_db_path is None or not canonical_org_id):
        raise ValueError("Both --org-db and --org-id are required when exporting a canonical organization.")

    exporter_grid = load_edge_exporter_grid(exporter_grid_path)
    limits = exporter_grid["limits"]
    statuses = exporter_grid["statuses"]
    max_records = int(limits["max_records_per_bundle"])
    indent = int(limits["json_indent"])

    if has_org_source and org_db_path is not None and canonical_org_id is not None:
        brain_id, primary_ns, resolved_regime, raw_records, provenance = _export_from_canonical_org(
            org_db_path=org_db_path,
            canonical_org_id=canonical_org_id,
            qset_db_path=qset_db_path,
            regime=regime,
            qset_budget=qset_budget,
            exporter_grid=exporter_grid,
        )
    else:
        assert workspace_dir is not None
        brain_id, primary_ns, resolved_regime, raw_records, provenance = _export_from_workspace_dir(
            workspace_dir=workspace_dir,
            regime=regime,
            exporter_grid=exporter_grid,
        )

    deduped_records: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for rec in raw_records:
        key = str(rec["topic_key"])
        if key in seen_keys:
            suffix_idx = 1
            candidate = f"{key}_{suffix_idx}"
            while candidate in seen_keys:
                suffix_idx += 1
                candidate = f"{key}_{suffix_idx}"
            rec = dict(rec)
            rec["topic_key"] = _normalize_topic_key(candidate, int(limits["max_topic_key_length"]))
            key = str(rec["topic_key"])
        seen_keys.add(key)
        deduped_records.append(rec)
        if len(deduped_records) >= max_records:
            break

    approved_token = str(statuses["baseline_fact_or_control"])
    draft_token = str(statuses["contradiction_or_pending_probe"])
    approved_n = sum(1 for r in deduped_records if r["status"] == approved_token)
    draft_n = sum(1 for r in deduped_records if r["status"] == draft_token)

    tier_fit = recommend_tier_fit(
        rule_count=len(deduped_records),
        approved_count=approved_n,
        draft_count=draft_n,
        vault_count=vault_count,
        exporter_grid=exporter_grid,
    )
    bundle_filename = out_path.name if out_path is not None else f"{brain_id}_edge_bundle.json"
    upload_info = _build_upload_instructions(
        brain_id=brain_id,
        primary_namespace=primary_ns,
        bundle_filename=bundle_filename,
        exporter_grid=exporter_grid,
    )

    bundle: dict[str, Any] = {
        "schema_id": str(exporter_grid["bundle_schema_id"]),
        "generated_at_utc": _utc_now(),
        "brain_id": brain_id,
        "target_namespace": primary_ns,
        "regime": resolved_regime,
        "provenance": provenance,
        "record_counts": {
            "total_records": len(deduped_records),
            "approved_count": approved_n,
            "draft_count": draft_n,
            "hold_pending_draft_ready": draft_n > 0,
        },
        "tier_fit_recommendation": tier_fit,
        "upload_instructions": upload_info,
        "records": deduped_records,
    }

    firewall = SecretFirewallGate().scan_payload(bundle, location="edge_vault_upsert_bundle")
    if not firewall.passed:
        reasons = "; ".join(f"{f.location}: {f.message}" for f in firewall.findings)
        raise ValueError(f"SecretFirewallGate blocked edge bundle export: {reasons}")

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(bundle, indent=indent) + "\n", encoding="utf-8")

    return bundle
