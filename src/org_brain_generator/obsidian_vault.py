"""Bidirectional Markdown/Obsidian vault exporter and importer preserving 0-100 analog frontmatter."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from .analog_tagging import _load_json_object, _resolve_config_file
from .gates import SecretFirewallGate

_VAULT_GRID_FILE = "obsidian_vault_grid.json"
_VAULT_GRID_ENV = "ORG_BRAIN_OBSIDIAN_GRID_PATH"
_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9._-]+")
_WIKILINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]")


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_obsidian_vault_grid(path: Path | None = None) -> dict[str, Any]:
    """Load declarative Markdown/Obsidian vault layout and 0-100 analog bounds."""
    return _load_json_object(
        _resolve_config_file(_VAULT_GRID_FILE, _VAULT_GRID_ENV, path),
        ("schema_id", "receipt_schema_id", "limits", "frontmatter_fields", "analog_axes", "vault_layout"),
    )


def _safe_slug(raw: str, max_len: int) -> str:
    cleaned = _SLUG_CLEAN_RE.sub("_", str(raw).strip().lower()).strip("._-")
    if not cleaned:
        cleaned = "vault_note"
    return cleaned[:max_len]


def clamp_analog_axis(value: Any, grid: Mapping[str, Any]) -> float:
    """Clamp an analog reading strictly into configured [analog_min, analog_max] bounds."""
    limits = grid["limits"]
    low = float(limits["analog_min"])
    high = float(limits["analog_max"])
    default_val = float(limits["default_analog_score"])
    digits = int(limits["round_digits"])
    if value is None or isinstance(value, bool):
        num = default_val
    else:
        try:
            num = float(value)
        except (TypeError, ValueError):
            num = default_val
    if num < low:
        num = low
    if num > high:
        num = high
    return round(num, digits)


def _format_yaml_value(value: Any) -> str:
    if isinstance(value, list):
        return json.dumps([str(item) for item in value], ensure_ascii=True)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return json.dumps(str(value), ensure_ascii=True)


def _parse_yaml_value(raw: str) -> Any:
    text = raw.strip()
    if not text:
        return ""
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        except json.JSONDecodeError:
            inner = text[1:-1].strip()
            if not inner:
                return []
            return [part.strip().strip('"').strip("'") for part in inner.split(",") if part.strip()]
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        try:
            return str(json.loads(text))
        except json.JSONDecodeError:
            return text[1:-1]
    try:
        return float(text)
    except ValueError:
        return text


def render_vault_note_markdown(
    record: Mapping[str, Any],
    grid: Mapping[str, Any],
) -> str:
    """Render a single analog context record into deterministic Obsidian Markdown with YAML frontmatter."""
    layout = grid["vault_layout"]
    analog_axes = list(grid["analog_axes"])
    rec_id = str(record.get("record_id", "")).strip()
    if not rec_id:
        raise ValueError("record_id must be a non-empty string")
    title = str(record.get("title") or rec_id).strip()
    namespace = str(record.get("namespace") or layout["default_namespace"]).strip()
    body = str(record.get("body") or record.get("summary") or "").strip()
    source_refs = [str(item) for item in (record.get("source_refs") or [])]
    tags = [str(item) for item in (record.get("tags") or [])]
    links = [str(item) for item in (record.get("links") or [])]
    updated_at = str(record.get("updated_at_utc") or _utc_now())

    fm_map: dict[str, Any] = {
        "record_id": rec_id,
        "title": title,
        "namespace": namespace,
        "source_refs": source_refs,
        "tags": tags,
        "links": links,
        "updated_at_utc": updated_at,
    }
    for axis in analog_axes:
        fm_map[axis] = clamp_analog_axis(record.get(axis), grid)

    lines: list[str] = ["---"]
    for field in grid["frontmatter_fields"]:
        if field in fm_map:
            lines.append(f"{field}: {_format_yaml_value(fm_map[field])}")
    lines.append("---")
    lines.append("")
    lines.append(f"# {title}")
    lines.append("")
    if body:
        lines.append(body)
        lines.append("")

    if links:
        wl_pre = str(layout["wikilink_prefix"])
        wl_suf = str(layout["wikilink_suffix"])
        lines.append("## Related Signals")
        lines.append("")
        for target in links:
            lines.append(f"- {wl_pre}{target}{wl_suf}")
        lines.append("")

    return "\n".join(lines)


def parse_vault_note_markdown(
    text: str,
    grid: Mapping[str, Any],
) -> dict[str, Any]:
    """Parse an Obsidian Markdown note with YAML frontmatter back into a normalized analog record."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("Vault note is missing opening YAML frontmatter delimiter '---'")
    end_idx = -1
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx < 0:
        raise ValueError("Vault note is missing closing YAML frontmatter delimiter '---'")

    fm_raw: dict[str, Any] = {}
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            continue
        key, val = stripped.split(":", 1)
        fm_raw[key.strip()] = _parse_yaml_value(val)

    rec_id = str(fm_raw.get("record_id", "")).strip()
    if not rec_id:
        raise ValueError("Vault note frontmatter is missing required 'record_id'")

    body_lines = lines[end_idx + 1 :]
    content_lines: list[str] = []
    in_related = False
    for bline in body_lines:
        sline = bline.strip()
        if sline == "## Related Signals":
            in_related = True
            continue
        if in_related:
            continue
        if not content_lines and not sline:
            continue
        if not content_lines and sline.startswith("# "):
            continue
        content_lines.append(bline)

    body_text = "\n".join(content_lines).strip()
    body_wikilinks = [m.strip() for m in _WIKILINK_RE.findall("\n".join(body_lines)) if m.strip()]
    fm_links = fm_raw.get("links") if isinstance(fm_raw.get("links"), list) else []
    merged_links: list[str] = []
    for target in list(fm_links) + body_wikilinks:
        token = str(target).strip()
        if token and token not in merged_links:
            merged_links.append(token)

    layout = grid["vault_layout"]
    record: dict[str, Any] = {
        "record_id": rec_id,
        "title": str(fm_raw.get("title") or rec_id),
        "namespace": str(fm_raw.get("namespace") or layout["default_namespace"]),
        "source_refs": list(fm_raw.get("source_refs")) if isinstance(fm_raw.get("source_refs"), list) else [],
        "tags": list(fm_raw.get("tags")) if isinstance(fm_raw.get("tags"), list) else [],
        "links": merged_links,
        "updated_at_utc": str(fm_raw.get("updated_at_utc") or ""),
        "body": body_text,
    }
    for axis in grid["analog_axes"]:
        record[axis] = clamp_analog_axis(fm_raw.get(axis), grid)
    return record


def export_obsidian_vault(
    records: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    vault_title: str = "Org Brain Vault",
    grid_path: Path | None = None,
) -> dict[str, Any]:
    """Export analog context records into a deterministic Obsidian vault with SHA-256 receipt."""
    grid = load_obsidian_vault_grid(grid_path)
    limits = grid["limits"]
    layout = grid["vault_layout"]
    indent = int(limits["json_indent"])
    max_slug = int(limits["max_slug_chars"])
    hash_chars = int(limits["hash_prefix_chars"])
    wl_pre = str(layout["wikilink_prefix"])
    wl_suf = str(layout["wikilink_suffix"])

    target_root = Path(out_dir).resolve()
    notes_dir = target_root / str(layout["notes_subdir"])
    notes_dir.mkdir(parents=True, exist_ok=True)

    firewall = SecretFirewallGate()
    file_hashes: dict[str, str] = {}
    index_rows: list[str] = [
        f"# {vault_title}",
        "",
        "| Note | Namespace | Confidence | Strength | Freshness | Authority | Contention |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    used_slugs: set[str] = set()

    for record in records:
        note_md = render_vault_note_markdown(record, grid)
        scan = firewall.scan_text(note_md)
        if not scan.passed:
            raise ValueError(f"SecretFirewallGate blocked vault export for record '{record.get('record_id')}'")

        rec_id = str(record["record_id"]).strip()
        slug = _safe_slug(rec_id, max_slug)
        if slug in used_slugs:
            raise ValueError(f"Duplicate normalized vault note slug '{slug}' for record '{rec_id}'")
        used_slugs.add(slug)

        rel_path = f"{layout['notes_subdir']}/{slug}.md"
        note_path = notes_dir / f"{slug}.md"
        note_path.write_text(note_md, encoding="utf-8")
        digest = hashlib.sha256(note_md.encode("utf-8")).hexdigest()
        file_hashes[rel_path] = digest

        parsed_norm = parse_vault_note_markdown(note_md, grid)
        index_rows.append(
            f"| {wl_pre}{slug}{wl_suf} | {parsed_norm['namespace']} | "
            f"{parsed_norm['confidence_0_100']} | {parsed_norm['strength_0_100']} | "
            f"{parsed_norm['freshness_0_100']} | {parsed_norm['authority_0_100']} | "
            f"{parsed_norm['contention_0_100']} |"
        )

    index_md = "\n".join(index_rows) + "\n"
    index_name = str(layout["index_filename"])
    (target_root / index_name).write_text(index_md, encoding="utf-8")
    file_hashes[index_name] = hashlib.sha256(index_md.encode("utf-8")).hexdigest()

    canonical_manifest = json.dumps(file_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    vault_sha256 = hashlib.sha256(canonical_manifest).hexdigest()

    receipt: dict[str, Any] = {
        "schema_id": str(grid["receipt_schema_id"]),
        "vault_title": vault_title,
        "generated_at_utc": _utc_now(),
        "note_count": len(records),
        "vault_sha256": vault_sha256,
        "vault_hash_prefix": vault_sha256[:hash_chars],
        "files": dict(sorted(file_hashes.items())),
    }
    receipt_path = target_root / str(layout["receipt_filename"])
    receipt_path.write_text(json.dumps(receipt, indent=indent, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "ok": True,
        "vault_dir": str(target_root),
        "receipt_path": str(receipt_path),
        "note_count": len(records),
        "vault_sha256": vault_sha256,
        "vault_hash_prefix": vault_sha256[:hash_chars],
    }


def import_obsidian_vault(
    vault_dir: Path,
    *,
    verify_receipt: bool = True,
    grid_path: Path | None = None,
) -> dict[str, Any]:
    """Import an Obsidian vault directory back into analog records and wikilink edges with SHA-256 verification."""
    grid = load_obsidian_vault_grid(grid_path)
    layout = grid["vault_layout"]
    root = Path(vault_dir).resolve()
    notes_dir = root / str(layout["notes_subdir"])
    receipt_path = root / str(layout["receipt_filename"])

    tamper_errors: list[str] = []
    verified_receipt = False
    if verify_receipt:
        if not receipt_path.is_file():
            tamper_errors.append("missing_vault_receipt")
        else:
            receipt_doc = json.loads(receipt_path.read_text(encoding="utf-8"))
            expected_files = dict(receipt_doc.get("files") or {})
            for rel_path, expected_sha in sorted(expected_files.items()):
                fpath = root / rel_path
                if not fpath.is_file():
                    tamper_errors.append(f"missing_file:{rel_path}")
                    continue
                actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
                if actual_sha != str(expected_sha):
                    tamper_errors.append(f"sha256_mismatch:{rel_path}")
            recomputed = hashlib.sha256(
                json.dumps(expected_files, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            if recomputed != str(receipt_doc.get("vault_sha256", "")):
                tamper_errors.append("vault_root_sha256_mismatch")
            verified_receipt = len(tamper_errors) == 0

    records: list[dict[str, Any]] = []
    edges: list[dict[str, str]] = []
    if notes_dir.is_dir():
        for note_path in sorted(notes_dir.glob("*.md")):
            rec = parse_vault_note_markdown(note_path.read_text(encoding="utf-8"), grid)
            records.append(rec)
            for target in rec["links"]:
                edges.append(
                    {
                        "source_id": rec["record_id"],
                        "target": target,
                        "relation": "wikilink",
                    }
                )

    return {
        "ok": (not tamper_errors) if verify_receipt else True,
        "verified_receipt": verified_receipt,
        "tamper_errors": tamper_errors,
        "record_count": len(records),
        "edge_count": len(edges),
        "records": records,
        "edges": edges,
    }
