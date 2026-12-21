"""Multi-workspace incremental delta-pack exporter and RFC 8785 JCS SHA-256 chain verifier."""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

from .analog_tagging import _load_json_object, _resolve_config_file
from .entity_extractor import _canonical_jcs_serialize
from .gates import SecretFirewallGate

_DELTA_GRID_FILE = "delta_sync_grid.json"
_DELTA_GRID_ENV = "ORG_BRAIN_DELTA_SYNC_GRID_PATH"


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_delta_sync_grid(path: str | Path | None = None) -> dict[str, Any]:
    """Load declarative multi-workspace delta-pack limits, analog axes, and chain defaults."""
    resolved = _resolve_config_file(
        _DELTA_GRID_FILE,
        _DELTA_GRID_ENV,
        Path(path) if path is not None else None,
    )
    return _load_json_object(
        resolved,
        (
            "schema_id",
            "delta_pack_schema_id",
            "chain_receipt_schema_id",
            "limits",
            "chain_genesis_hash",
            "default_workspace_id",
            "record_id_keys",
            "workspace_id_keys",
            "analog_axes",
        ),
    )


def canonical_jcs_json(value: Any) -> str:
    """Serialize any JSON-compatible value into deterministic RFC 8785 canonical JSON."""
    return _canonical_jcs_serialize(value)


def compute_jcs_sha256(value: Any) -> str:
    """Return lowercase SHA-256 hex digest of RFC 8785 canonical JSON serialization."""
    return hashlib.sha256(canonical_jcs_json(value).encode("utf-8")).hexdigest()


def _extract_first_str(mapping: Mapping[str, Any], keys: Sequence[str], fallback: str = "") -> str:
    for key in keys:
        raw = mapping.get(key)
        if raw is not None:
            text = str(raw).strip()
            if text:
                return text
    return fallback


def _normalize_workspace_records(
    raw_records: Any,
    workspace_id: str,
    record_id_keys: Sequence[str],
) -> dict[str, dict[str, Any]]:
    normalized: dict[str, dict[str, Any]] = {}
    if isinstance(raw_records, Mapping):
        for raw_key, raw_rec in raw_records.items():
            if not isinstance(raw_rec, Mapping):
                raise ValueError(
                    f"Workspace '{workspace_id}' record '{raw_key}' must be a JSON object"
                )
            rec = copy.deepcopy(dict(raw_rec))
            rec_id = _extract_first_str(rec, record_id_keys, str(raw_key).strip())
            if not rec_id:
                raise ValueError(f"Workspace '{workspace_id}' contains a record with empty record_id")
            if rec_id in normalized:
                raise ValueError(f"Duplicate record_id '{rec_id}' in workspace '{workspace_id}'")
            normalized[rec_id] = rec
    elif isinstance(raw_records, Sequence) and not isinstance(raw_records, (str, bytes)):
        for idx, raw_rec in enumerate(raw_records):
            if not isinstance(raw_rec, Mapping):
                raise ValueError(
                    f"Workspace '{workspace_id}' record at index {idx} must be a JSON object"
                )
            rec = copy.deepcopy(dict(raw_rec))
            rec_id = _extract_first_str(rec, record_id_keys, "")
            if not rec_id:
                raise ValueError(
                    f"Workspace '{workspace_id}' record at index {idx} is missing a record_id"
                )
            if rec_id in normalized:
                raise ValueError(f"Duplicate record_id '{rec_id}' in workspace '{workspace_id}'")
            normalized[rec_id] = rec
    else:
        raise ValueError(f"Workspace '{workspace_id}' records must be a mapping or list")

    return {k: normalized[k] for k in sorted(normalized.keys())}


def _normalize_snapshot(snapshot: Any, grid: Mapping[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    """Normalize supported multi-workspace snapshot payloads into sorted {workspace_id: {record_id: dict}}."""
    limits = grid["limits"]
    max_workspaces = int(limits["max_workspaces_per_snapshot"])
    default_ws = str(grid["default_workspace_id"])
    rec_keys = [str(k) for k in grid["record_id_keys"]]
    ws_keys = [str(k) for k in grid["workspace_id_keys"]]

    workspaces: dict[str, dict[str, dict[str, Any]]] = {}

    if isinstance(snapshot, Mapping) and "workspaces" in snapshot:
        raw_ws = snapshot["workspaces"]
        if isinstance(raw_ws, Mapping):
            for raw_ws_id, raw_content in raw_ws.items():
                ws_id = str(raw_ws_id).strip()
                if not ws_id:
                    raise ValueError("workspace_id must be a non-empty string")
                if isinstance(raw_content, Mapping) and "records" in raw_content and isinstance(
                    raw_content["records"], (Mapping, list, tuple)
                ):
                    workspaces[ws_id] = _normalize_workspace_records(
                        raw_content["records"], ws_id, rec_keys
                    )
                else:
                    workspaces[ws_id] = _normalize_workspace_records(raw_content, ws_id, rec_keys)
        elif isinstance(raw_ws, Sequence) and not isinstance(raw_ws, (str, bytes)):
            for idx, ws_item in enumerate(raw_ws):
                if not isinstance(ws_item, Mapping):
                    raise ValueError(f"workspaces[{idx}] must be a JSON object")
                ws_id = _extract_first_str(ws_item, ws_keys, "")
                if not ws_id:
                    raise ValueError(f"workspaces[{idx}] is missing workspace_id")
                if ws_id in workspaces:
                    raise ValueError(f"Duplicate workspace_id '{ws_id}' in snapshot")
                workspaces[ws_id] = _normalize_workspace_records(
                    ws_item.get("records", []), ws_id, rec_keys
                )
        else:
            raise ValueError("'workspaces' field must be an object or list")
    elif isinstance(snapshot, Mapping) and "records" in snapshot:
        raw_records = snapshot["records"]
        if not isinstance(raw_records, Sequence) or isinstance(raw_records, (str, bytes)):
            raise ValueError("'records' field must be a list of record objects")
        grouped: dict[str, list[Mapping[str, Any]]] = {}
        for idx, item in enumerate(raw_records):
            if not isinstance(item, Mapping):
                raise ValueError(f"records[{idx}] must be a JSON object")
            ws_id = _extract_first_str(item, ws_keys, default_ws)
            grouped.setdefault(ws_id, []).append(item)
        for ws_id, items in grouped.items():
            workspaces[ws_id] = _normalize_workspace_records(items, ws_id, rec_keys)
    elif isinstance(snapshot, Sequence) and not isinstance(snapshot, (str, bytes)):
        grouped_list: dict[str, list[Mapping[str, Any]]] = {}
        for idx, item in enumerate(snapshot):
            if not isinstance(item, Mapping):
                raise ValueError(f"Snapshot record at index {idx} must be a JSON object")
            ws_id = _extract_first_str(item, ws_keys, default_ws)
            grouped_list.setdefault(ws_id, []).append(item)
        for ws_id, items in grouped_list.items():
            workspaces[ws_id] = _normalize_workspace_records(items, ws_id, rec_keys)
    elif isinstance(snapshot, Mapping) and len(snapshot) == 0:
        workspaces = {}
    else:
        raise ValueError(
            "Snapshot must be a mapping with 'workspaces' or 'records', an empty object, or a list of records"
        )

    cleaned = {ws_id: recs for ws_id, recs in sorted(workspaces.items()) if recs}
    if len(cleaned) > max_workspaces:
        raise ValueError(
            f"Snapshot workspace count ({len(cleaned)}) exceeds max_workspaces_per_snapshot ({max_workspaces})"
        )
    return cleaned


def _coerce_analog_number(value: Any, analog_min: float, analog_max: float) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if not isinstance(value, (int, float)):
        return None
    num = float(value)
    if num < analog_min:
        return analog_min
    if num > analog_max:
        return analog_max
    return num


def _compute_analog_drift(
    before_rec: Mapping[str, Any],
    after_rec: Mapping[str, Any],
    grid: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], float, bool]:
    limits = grid["limits"]
    analog_min = float(limits["analog_min"])
    analog_max = float(limits["analog_max"])
    threshold = float(limits["analog_drift_alert_threshold_0_100"])
    digits = int(limits["round_digits"])

    drifts: dict[str, dict[str, Any]] = {}
    max_abs = 0.0
    any_alert = False

    for axis in grid["analog_axes"]:
        axis_name = str(axis)
        b_val = _coerce_analog_number(before_rec.get(axis_name), analog_min, analog_max)
        a_val = _coerce_analog_number(after_rec.get(axis_name), analog_min, analog_max)
        if b_val is None or a_val is None:
            continue
        delta = round(a_val - b_val, digits)
        abs_delta = round(abs(delta), digits)
        if abs_delta == 0.0:
            continue
        alert = abs_delta >= threshold
        if abs_delta > max_abs:
            max_abs = abs_delta
        if alert:
            any_alert = True
        drifts[axis_name] = {
            "before": round(b_val, digits),
            "after": round(a_val, digits),
            "delta": delta,
            "abs_delta": abs_delta,
            "drift_alert": alert,
        }

    return drifts, round(max_abs, digits), any_alert


def _compute_chain_link_hash(
    *,
    prev_chain_hash: str,
    base_jcs_sha256: str,
    target_jcs_sha256: str,
    delta_jcs_sha256: str,
) -> str:
    return compute_jcs_sha256(
        {
            "prev_chain_hash": str(prev_chain_hash),
            "base_jcs_sha256": str(base_jcs_sha256),
            "target_jcs_sha256": str(target_jcs_sha256),
            "delta_jcs_sha256": str(delta_jcs_sha256),
        }
    )


def _extract_core_pack_payload(delta_pack: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_id": delta_pack["schema_id"],
        "base_jcs_sha256": delta_pack["base_jcs_sha256"],
        "target_jcs_sha256": delta_pack["target_jcs_sha256"],
        "prev_chain_hash": delta_pack["prev_chain_hash"],
        "summary": delta_pack["summary"],
        "workspace_digests": delta_pack["workspace_digests"],
        "operations": delta_pack["operations"],
    }


def diff_workspace_snapshots(
    base_snapshot: Any,
    target_snapshot: Any,
    *,
    prev_chain_hash: str | None = None,
    pack_id: str | None = None,
    created_at_utc: str | None = None,
    grid_path: str | Path | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute a deterministic multi-workspace delta pack sealed with RFC 8785 JCS SHA-256 chain hashes."""
    active_grid = dict(grid) if grid is not None else load_delta_sync_grid(grid_path)
    limits = active_grid["limits"]
    max_ops = int(limits["max_delta_ops"])
    prefix_len = int(limits["hash_prefix_chars"])
    drift_threshold = float(limits["analog_drift_alert_threshold_0_100"])

    base_norm = _normalize_snapshot(base_snapshot, active_grid)
    target_norm = _normalize_snapshot(target_snapshot, active_grid)

    base_hash = compute_jcs_sha256({"workspaces": base_norm})
    target_hash = compute_jcs_sha256({"workspaces": target_norm})
    eff_prev_hash = str(prev_chain_hash or active_grid["chain_genesis_hash"]).strip()
    if not eff_prev_hash:
        raise ValueError("prev_chain_hash must be a non-empty hex digest")

    added: list[dict[str, Any]] = []
    updated: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    unchanged_count = 0
    drift_alert_count = 0
    workspace_digests: dict[str, dict[str, Any]] = {}

    all_workspaces = sorted(set(base_norm.keys()) | set(target_norm.keys()))
    for ws_id in all_workspaces:
        b_recs = base_norm.get(ws_id, {})
        t_recs = target_norm.get(ws_id, {})
        ws_added = 0
        ws_updated = 0
        ws_removed = 0
        ws_unchanged = 0

        all_rec_ids = sorted(set(b_recs.keys()) | set(t_recs.keys()))
        for rec_id in all_rec_ids:
            in_base = rec_id in b_recs
            in_target = rec_id in t_recs
            if not in_base and in_target:
                rec = t_recs[rec_id]
                added.append(
                    {
                        "workspace_id": ws_id,
                        "record_id": rec_id,
                        "record_jcs_sha256": compute_jcs_sha256(rec),
                        "record": rec,
                    }
                )
                ws_added += 1
            elif in_base and not in_target:
                b_rec = b_recs[rec_id]
                removed.append(
                    {
                        "workspace_id": ws_id,
                        "record_id": rec_id,
                        "before_jcs_sha256": compute_jcs_sha256(b_rec),
                    }
                )
                ws_removed += 1
            else:
                b_rec = b_recs[rec_id]
                t_rec = t_recs[rec_id]
                b_hash = compute_jcs_sha256(b_rec)
                t_hash = compute_jcs_sha256(t_rec)
                if b_hash == t_hash:
                    unchanged_count += 1
                    ws_unchanged += 1
                else:
                    changed_fields = sorted(
                        key
                        for key in (set(b_rec.keys()) | set(t_rec.keys()))
                        if b_rec.get(key) != t_rec.get(key)
                    )
                    analog_drift, max_drift, is_alert = _compute_analog_drift(
                        b_rec, t_rec, active_grid
                    )
                    if is_alert:
                        drift_alert_count += 1
                    updated.append(
                        {
                            "workspace_id": ws_id,
                            "record_id": rec_id,
                            "before_jcs_sha256": b_hash,
                            "after_jcs_sha256": t_hash,
                            "changed_fields": changed_fields,
                            "analog_drift_0_100": analog_drift,
                            "max_analog_drift_0_100": max_drift,
                            "drift_alert": is_alert,
                            "record": t_rec,
                        }
                    )
                    ws_updated += 1

        workspace_digests[ws_id] = {
            "base_jcs_sha256": compute_jcs_sha256(b_recs),
            "target_jcs_sha256": compute_jcs_sha256(t_recs),
            "added": ws_added,
            "updated": ws_updated,
            "removed": ws_removed,
            "unchanged": ws_unchanged,
        }

    total_ops = len(added) + len(updated) + len(removed)
    if total_ops > max_ops:
        raise ValueError(f"Delta operation count ({total_ops}) exceeds max_delta_ops ({max_ops})")

    operations = {
        "added": added,
        "updated": updated,
        "removed": removed,
    }
    fw_result = SecretFirewallGate().scan_text(canonical_jcs_json(operations))
    if not fw_result.passed:
        reasons = "; ".join(f.message for f in fw_result.findings)
        raise ValueError(f"Secret firewall blocked delta pack export: {reasons}")

    summary = {
        "workspace_count": len(all_workspaces),
        "added_count": len(added),
        "updated_count": len(updated),
        "removed_count": len(removed),
        "unchanged_count": unchanged_count,
        "total_ops": total_ops,
        "drift_alert_count": drift_alert_count,
        "analog_drift_alert_threshold_0_100": drift_threshold,
        "is_noop": total_ops == 0,
    }

    core_payload = {
        "schema_id": str(active_grid["delta_pack_schema_id"]),
        "base_jcs_sha256": base_hash,
        "target_jcs_sha256": target_hash,
        "prev_chain_hash": eff_prev_hash,
        "summary": summary,
        "workspace_digests": workspace_digests,
        "operations": operations,
    }
    delta_hash = compute_jcs_sha256(core_payload)
    chain_hash = _compute_chain_link_hash(
        prev_chain_hash=eff_prev_hash,
        base_jcs_sha256=base_hash,
        target_jcs_sha256=target_hash,
        delta_jcs_sha256=delta_hash,
    )
    eff_pack_id = str(pack_id).strip() if pack_id else f"delta_{delta_hash[:prefix_len]}"

    return {
        "ok": True,
        "schema_id": core_payload["schema_id"],
        "pack_id": eff_pack_id,
        "created_at_utc": str(created_at_utc or _utc_now()),
        "canonicalization": "RFC-8785-JCS",
        "digest_algorithm": "sha256",
        "base_jcs_sha256": base_hash,
        "target_jcs_sha256": target_hash,
        "prev_chain_hash": eff_prev_hash,
        "delta_jcs_sha256": delta_hash,
        "chain_sha256": chain_hash,
        "summary": summary,
        "workspace_digests": workspace_digests,
        "operations": operations,
    }


def apply_delta_pack(
    base_snapshot: Any,
    delta_pack: Mapping[str, Any],
    *,
    verify_hashes: bool = True,
    grid_path: str | Path | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify and apply an incremental delta pack to a base multi-workspace snapshot."""
    active_grid = dict(grid) if grid is not None else load_delta_sync_grid(grid_path)
    expected_schema = str(active_grid["delta_pack_schema_id"])

    if not isinstance(delta_pack, Mapping):
        raise ValueError("delta_pack must be a JSON object")
    if str(delta_pack.get("schema_id") or "") != expected_schema:
        raise ValueError(
            f"Unsupported delta_pack schema_id: expected '{expected_schema}', got '{delta_pack.get('schema_id')}'"
        )

    if verify_hashes:
        recomputed_delta = compute_jcs_sha256(_extract_core_pack_payload(delta_pack))
        if recomputed_delta != str(delta_pack.get("delta_jcs_sha256") or ""):
            raise ValueError("Delta pack RFC 8785 JCS SHA-256 verification failed")
        recomputed_chain = _compute_chain_link_hash(
            prev_chain_hash=str(delta_pack.get("prev_chain_hash") or ""),
            base_jcs_sha256=str(delta_pack.get("base_jcs_sha256") or ""),
            target_jcs_sha256=str(delta_pack.get("target_jcs_sha256") or ""),
            delta_jcs_sha256=recomputed_delta,
        )
        if recomputed_chain != str(delta_pack.get("chain_sha256") or ""):
            raise ValueError("Delta pack chain_sha256 verification failed")

    state = _normalize_snapshot(base_snapshot, active_grid)
    actual_base_hash = compute_jcs_sha256({"workspaces": state})
    if verify_hashes and actual_base_hash != str(delta_pack.get("base_jcs_sha256") or ""):
        raise ValueError("Base snapshot RFC 8785 JCS SHA-256 does not match delta_pack.base_jcs_sha256")

    ops = delta_pack.get("operations")
    if not isinstance(ops, Mapping):
        raise ValueError("delta_pack.operations must be a JSON object")

    fw_result = SecretFirewallGate().scan_text(canonical_jcs_json(ops))
    if not fw_result.passed:
        reasons = "; ".join(f.message for f in fw_result.findings)
        raise ValueError(f"Secret firewall blocked delta pack apply: {reasons}")

    applied_added = 0
    applied_updated = 0
    applied_removed = 0

    for item in ops.get("removed", []):
        ws_id = str(item["workspace_id"])
        rec_id = str(item["record_id"])
        ws_map = state.get(ws_id)
        if ws_map is None or rec_id not in ws_map:
            raise ValueError(f"Cannot remove missing record '{ws_id}/{rec_id}'")
        if verify_hashes:
            before_hash = compute_jcs_sha256(ws_map[rec_id])
            if before_hash != str(item.get("before_jcs_sha256") or ""):
                raise ValueError(f"Pre-image hash mismatch on remove '{ws_id}/{rec_id}'")
        del ws_map[rec_id]
        if not ws_map:
            del state[ws_id]
        applied_removed += 1

    for item in ops.get("updated", []):
        ws_id = str(item["workspace_id"])
        rec_id = str(item["record_id"])
        ws_map = state.get(ws_id)
        if ws_map is None or rec_id not in ws_map:
            raise ValueError(f"Cannot update missing record '{ws_id}/{rec_id}'")
        if verify_hashes:
            before_hash = compute_jcs_sha256(ws_map[rec_id])
            if before_hash != str(item.get("before_jcs_sha256") or ""):
                raise ValueError(f"Pre-image hash mismatch on update '{ws_id}/{rec_id}'")
        new_rec = copy.deepcopy(dict(item["record"]))
        if verify_hashes and compute_jcs_sha256(new_rec) != str(item.get("after_jcs_sha256") or ""):
            raise ValueError(f"Post-image hash mismatch on update '{ws_id}/{rec_id}'")
        ws_map[rec_id] = new_rec
        applied_updated += 1

    for item in ops.get("added", []):
        ws_id = str(item["workspace_id"])
        rec_id = str(item["record_id"])
        ws_map = state.setdefault(ws_id, {})
        if rec_id in ws_map:
            raise ValueError(f"Cannot add duplicate record '{ws_id}/{rec_id}'")
        new_rec = copy.deepcopy(dict(item["record"]))
        if verify_hashes and compute_jcs_sha256(new_rec) != str(item.get("record_jcs_sha256") or ""):
            raise ValueError(f"Record hash mismatch on add '{ws_id}/{rec_id}'")
        ws_map[rec_id] = new_rec
        applied_added += 1

    cleaned_state = {
        ws_id: {rid: recs[rid] for rid in sorted(recs.keys())}
        for ws_id, recs in sorted(state.items())
        if recs
    }
    resulting_hash = compute_jcs_sha256({"workspaces": cleaned_state})
    if verify_hashes and resulting_hash != str(delta_pack.get("target_jcs_sha256") or ""):
        raise ValueError(
            "Resulting snapshot RFC 8785 JCS SHA-256 does not match delta_pack.target_jcs_sha256"
        )

    return {
        "ok": True,
        "pack_id": str(delta_pack.get("pack_id") or ""),
        "base_jcs_sha256": actual_base_hash,
        "target_jcs_sha256": resulting_hash,
        "chain_sha256": str(delta_pack.get("chain_sha256") or ""),
        "applied_ops": {
            "added": applied_added,
            "updated": applied_updated,
            "removed": applied_removed,
            "total": applied_added + applied_updated + applied_removed,
        },
        "snapshot": {"workspaces": cleaned_state},
    }


def verify_delta_chain(
    delta_packs: Sequence[Mapping[str, Any]],
    *,
    genesis_hash: str | None = None,
    grid_path: str | Path | None = None,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify RFC 8785 JCS self-digests, hash-chain links, and snapshot continuity across delta packs."""
    active_grid = dict(grid) if grid is not None else load_delta_sync_grid(grid_path)
    limits = active_grid["limits"]
    max_chain = int(limits["max_chain_length"])
    expected_schema = str(active_grid["delta_pack_schema_id"])
    eff_genesis = str(genesis_hash or active_grid["chain_genesis_hash"]).strip()

    if len(delta_packs) > max_chain:
        raise ValueError(f"Delta chain length ({len(delta_packs)}) exceeds max_chain_length ({max_chain})")

    errors: list[dict[str, Any]] = []
    verified_links = 0
    expected_prev_chain = eff_genesis
    expected_base_snapshot: str | None = None
    initial_base: str | None = None
    final_target: str | None = None
    head_chain = eff_genesis

    for idx, pack in enumerate(delta_packs):
        pack_errors: list[str] = []
        if not isinstance(pack, Mapping):
            errors.append({"index": idx, "pack_id": "", "errors": ["Pack entry is not a JSON object"]})
            continue

        pack_id = str(pack.get("pack_id") or f"pack_{idx}")
        if str(pack.get("schema_id") or "") != expected_schema:
            pack_errors.append(
                f"schema_id mismatch: expected '{expected_schema}', got '{pack.get('schema_id')}'"
            )

        try:
            recomputed_delta = compute_jcs_sha256(_extract_core_pack_payload(pack))
        except (KeyError, TypeError, ValueError) as exc:
            pack_errors.append(f"Malformed delta pack core fields: {exc}")
            errors.append({"index": idx, "pack_id": pack_id, "errors": pack_errors})
            continue

        declared_delta = str(pack.get("delta_jcs_sha256") or "")
        if recomputed_delta != declared_delta:
            pack_errors.append("delta_jcs_sha256 mismatch (payload modified)")

        declared_prev = str(pack.get("prev_chain_hash") or "")
        if declared_prev != expected_prev_chain:
            pack_errors.append(
                f"prev_chain_hash mismatch: expected '{expected_prev_chain}', got '{declared_prev}'"
            )

        base_hash = str(pack.get("base_jcs_sha256") or "")
        target_hash = str(pack.get("target_jcs_sha256") or "")
        if expected_base_snapshot is not None and base_hash != expected_base_snapshot:
            pack_errors.append(
                f"Snapshot discontinuity: base_jcs_sha256 '{base_hash}' != prior target_jcs_sha256 '{expected_base_snapshot}'"
            )

        recomputed_chain = _compute_chain_link_hash(
            prev_chain_hash=declared_prev,
            base_jcs_sha256=base_hash,
            target_jcs_sha256=target_hash,
            delta_jcs_sha256=recomputed_delta,
        )
        declared_chain = str(pack.get("chain_sha256") or "")
        if recomputed_chain != declared_chain:
            pack_errors.append("chain_sha256 mismatch (chain link tampered)")

        if idx == 0:
            initial_base = base_hash
        final_target = target_hash

        if pack_errors:
            errors.append({"index": idx, "pack_id": pack_id, "errors": pack_errors})
        else:
            verified_links += 1

        expected_prev_chain = declared_chain if declared_chain else recomputed_chain
        expected_base_snapshot = target_hash
        head_chain = expected_prev_chain

    return {
        "ok": len(errors) == 0,
        "schema_id": str(active_grid["chain_receipt_schema_id"]),
        "canonicalization": "RFC-8785-JCS",
        "digest_algorithm": "sha256",
        "pack_count": len(delta_packs),
        "verified_links": verified_links,
        "genesis_hash": eff_genesis,
        "head_chain_sha256": head_chain,
        "initial_base_jcs_sha256": initial_base,
        "final_target_jcs_sha256": final_target,
        "errors": errors,
    }
