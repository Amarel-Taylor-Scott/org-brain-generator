"""Bi-temporal episode provenance and deterministic structured table ingestion."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
from typing import Any, Mapping

from .analog_tagging import _load_json_object, _resolve_config_file
from .gates import SecretFirewallGate

_EPISODE_GRID_FILE = "episode_ingest_grid.json"
_EPISODE_GRID_ENV = "ORG_BRAIN_EPISODE_INGEST_GRID_PATH"

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")
_ESCAPED_PIPE_SENTINEL = "\x00"
_LIST_BULLET_RE = re.compile(r"^(?:[-*+]|\d+[.)])\s+")
_HEADING_PREFIX_RE = re.compile(r"^#+\s*")
_FENCE_LINE_RE = re.compile(r"^```.*$")
_HR_LINE_RE = re.compile(r"^(?:---+|\*\*\*+|___+)$")


def load_episode_ingest_grid(path: str | Path | None = None) -> dict[str, Any]:
    """Load declarative bi-temporal episode ingestion and structured table extraction grid."""
    return _load_json_object(
        _resolve_config_file(_EPISODE_GRID_FILE, _EPISODE_GRID_ENV, path),
        (
            "schema_id",
            "receipt_schema_id",
            "supported_formats",
            "limits",
            "analog_weights",
            "temporal_defaults",
            "patterns",
            "column_aliases",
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


def _try_parse_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip().rstrip("%").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _normalize_iso_timestamp(
    raw: Any,
    *,
    allow_none: bool,
    temporal_defaults: Mapping[str, Any],
) -> str | None:
    if raw is None:
        if allow_none:
            return None
        raise ValueError("Timestamp must not be None")
    text = str(raw).strip()
    open_tokens = {str(tok).lower() for tok in temporal_defaults["open_ended_tokens"]}
    if not text or text.lower() in open_tokens:
        if allow_none:
            return None
        raise ValueError(f"Expected concrete ISO-8601 timestamp, got {raw!r}")

    date_len = int(temporal_defaults["date_only_length"])
    if len(text) == date_len and "T" not in text and " " not in text:
        dt.date.fromisoformat(text)
        return text + str(temporal_defaults["date_only_time_suffix"])

    iso_candidate = f"{text[:-1]}+00:00" if text.endswith(("Z", "z")) else text
    parsed = dt.datetime.fromisoformat(iso_candidate)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    else:
        parsed = parsed.astimezone(dt.timezone.utc)
    if parsed.microsecond == 0:
        return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")
    return parsed.isoformat().replace("+00:00", "Z")


def _build_alias_lookup(grid: Mapping[str, Any]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    raw_aliases = grid["column_aliases"]
    for canonical_role, aliases in raw_aliases.items():
        for alias in aliases:
            norm = _SLUG_CLEAN_RE.sub("_", str(alias).strip().lower()).strip("_")
            if norm:
                lookup[norm] = str(canonical_role)
    return lookup


def _normalize_headers(
    raw_headers: list[str],
    grid: Mapping[str, Any],
) -> tuple[list[str], list[str], dict[str, str]]:
    limits = grid["limits"]
    max_cols = int(limits["max_columns_per_table"])
    fallback_prefix = str(grid["patterns"]["column_fallback_prefix"])
    max_slug = int(limits["max_id_slug_chars"])
    alias_lookup = _build_alias_lookup(grid)

    capped_raw = [str(h).strip() for h in raw_headers[:max_cols]]
    seen_counts: dict[str, int] = {}
    norm_headers: list[str] = []
    role_map: dict[str, str] = {}

    for idx, header in enumerate(capped_raw):
        base = _SLUG_CLEAN_RE.sub("_", header.lower()).strip("_")
        if not base:
            base = f"{fallback_prefix}_{idx}"
        elif base[0].isdigit():
            base = f"{fallback_prefix}_{base}"
        base = base[:max_slug]

        if base in seen_counts:
            next_count = seen_counts[base] + 1
            seen_counts[base] = next_count
            unique = f"{base}_{next_count}"
        else:
            seen_counts[base] = 1
            unique = base

        norm_headers.append(unique)
        if base in alias_lookup and unique == base:
            role_map[unique] = alias_lookup[base]
    return norm_headers, capped_raw, role_map


def _rows_to_dicts(
    norm_headers: list[str],
    raw_rows: list[list[str]],
    grid: Mapping[str, Any],
) -> tuple[list[dict[str, str]], bool]:
    max_rows = int(grid["limits"]["max_rows_per_table"])
    col_count = len(norm_headers)
    normalized_rows: list[dict[str, str]] = []
    truncated = False

    for cells in raw_rows:
        cleaned_cells = [_WHITESPACE_RE.sub(" ", str(c)).strip() for c in cells]
        if not any(cleaned_cells):
            continue
        if len(normalized_rows) >= max_rows:
            truncated = True
            break
        row_dict: dict[str, str] = {}
        for col_idx, col_name in enumerate(norm_headers):
            val = cleaned_cells[col_idx] if col_idx < len(cleaned_cells) else ""
            if col_idx == col_count - 1 and len(cleaned_cells) > col_count:
                extra = [x for x in cleaned_cells[col_idx:] if x]
                val = " ".join(extra)
            row_dict[col_name] = val
        normalized_rows.append(row_dict)
    return normalized_rows, truncated


class _HtmlTableBlockParser(HTMLParser):
    """Pure-stdlib HTML table row/cell parser supporting <th> and <td> elements."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[tuple[str, str]]] = []
        self._in_tr = False
        self._current_row: list[tuple[str, str]] = []
        self._active_cell_tag: str | None = None
        self._cell_parts: list[str] = []

    def _flush_cell(self) -> None:
        if self._active_cell_tag is not None:
            raw_cell = "".join(self._cell_parts)
            text = _WHITESPACE_RE.sub(" ", raw_cell).strip()
            self._current_row.append((self._active_cell_tag, text))
            self._active_cell_tag = None
            self._cell_parts = []

    def _flush_row(self) -> None:
        self._flush_cell()
        if self._in_tr and self._current_row:
            if any(text for _, text in self._current_row):
                self.rows.append(self._current_row)
        self._current_row = []
        self._in_tr = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        low = tag.lower()
        if low == "tr":
            if self._in_tr:
                self._flush_row()
            self._in_tr = True
            self._current_row = []
        elif low in ("th", "td") and self._in_tr:
            if self._active_cell_tag is not None:
                self._flush_cell()
            self._active_cell_tag = low
            self._cell_parts = []
        elif low == "br" and self._active_cell_tag is not None:
            self._cell_parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in ("th", "td"):
            self._flush_cell()
        elif low == "tr":
            self._flush_row()

    def handle_data(self, data: str) -> None:
        if self._active_cell_tag is not None:
            self._cell_parts.append(data)

    def close(self) -> None:
        self._flush_row()
        super().close()


def _split_markdown_pipe_line(line: str) -> list[str] | None:
    stripped = line.strip()
    if not stripped:
        return None
    escaped_line = stripped.replace(r"\|", _ESCAPED_PIPE_SENTINEL)
    if "|" not in escaped_line:
        return None
    inner = escaped_line
    if inner.startswith("|"):
        inner = inner[1:]
    if inner.endswith("|"):
        inner = inner[:-1]
    parts = [part.replace(_ESCAPED_PIPE_SENTINEL, "|").strip() for part in inner.split("|")]
    return parts


def _is_markdown_separator(cells: list[str] | None, sep_re: re.Pattern[str], min_cols: int) -> bool:
    if not cells or len(cells) < min_cols:
        return False
    return all(bool(sep_re.match(cell)) for cell in cells)


def _compute_line_offsets(raw_text: str) -> list[tuple[int, int, int, str]]:
    """Return list of (1-based line_no, start_char, end_char_no_newline, line_text_no_newline)."""
    spans: list[tuple[int, int, int, str]] = []
    cursor = 0
    for idx, full_line in enumerate(raw_text.splitlines(keepends=True)):
        stripped_nl = full_line.rstrip("\r\n")
        start_c = cursor
        end_c = cursor + len(stripped_nl)
        spans.append((idx + 1, start_c, end_c, stripped_nl))
        cursor += len(full_line)
    return spans


def _range_overlaps(start_a: int, end_a: int, claimed_ranges: list[tuple[int, int]]) -> bool:
    return any(start_a < c_end and end_a > c_start for c_start, c_end in claimed_ranges)


def _looks_like_auto_csv_header(header_cells: list[str], grid: Mapping[str, Any]) -> bool:
    limits = grid["limits"]
    max_chars = int(limits["max_auto_csv_header_cell_chars"])
    max_words = int(limits["max_auto_csv_header_words"])
    terminal_punct = set(str(grid["patterns"]["prose_terminal_punctuation"]))

    if not header_cells:
        return False
    for cell in header_cells:
        clean = cell.strip()
        if not clean:
            return False
        if len(clean) > max_chars:
            return False
        if len(clean.split()) > max_words:
            return False
        if clean[-1] in terminal_punct:
            return False
    return True


def _parse_delimited_block(
    block_text: str,
    *,
    delimiter: str,
    fmt_label: str,
    require_header_heuristic: bool,
    start_char: int,
    end_char: int,
    start_line: int,
    end_line: int,
    grid: Mapping[str, Any],
) -> dict[str, Any] | None:
    limits = grid["limits"]
    min_cols = int(limits["min_columns_for_delimited_table"])
    min_rows = int(limits["min_rows_for_delimited_table"])

    try:
        parsed_rows = [
            row
            for row in csv.reader(io.StringIO(block_text), delimiter=delimiter)
            if any(cell.strip() for cell in row)
        ]
    except csv.Error:
        return None

    if len(parsed_rows) < min_rows:
        return None
    col_count = len(parsed_rows[0])
    if col_count < min_cols:
        return None
    if require_header_heuristic:
        if any(len(row) != col_count for row in parsed_rows):
            return None
        if fmt_label == "csv" and not _looks_like_auto_csv_header(parsed_rows[0], grid):
            return None

    norm_headers, raw_headers, role_map = _normalize_headers(parsed_rows[0], grid)
    row_dicts, truncated = _rows_to_dicts(norm_headers, parsed_rows[1:], grid)
    if not row_dicts:
        return None
    return {
        "format": fmt_label,
        "headers": norm_headers,
        "raw_headers": raw_headers,
        "column_role_map": role_map,
        "row_count": len(row_dicts),
        "truncated": truncated,
        "rows": row_dicts,
        "provenance_span": {
            "start_char": start_char,
            "end_char": end_char,
            "start_line": start_line,
            "end_line": end_line,
        },
    }


def extract_structured_tables(
    raw_text: str,
    *,
    fmt: str = "auto",
    grid: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically parse Markdown pipe tables, CSV/TSV blocks, and HTML tables with provenance spans."""
    if not isinstance(raw_text, str):
        raise TypeError("raw_text must be a string")
    active_grid = dict(grid) if grid is not None else load_episode_ingest_grid()
    supported = {str(item) for item in active_grid["supported_formats"]}
    clean_fmt = str(fmt).strip().lower()
    if clean_fmt not in supported:
        raise ValueError(f"Unsupported format '{fmt}'. Supported: {', '.join(sorted(supported))}")
    if clean_fmt == "prose" or not raw_text.strip():
        return []

    limits = active_grid["limits"]
    patterns = active_grid["patterns"]
    max_tables = int(limits["max_tables_per_episode"])
    min_md_cols = int(limits["min_columns_for_markdown_table"])
    md_data_offset = int(limits["markdown_data_row_offset"])

    extracted: list[dict[str, Any]] = []
    claimed_char_ranges: list[tuple[int, int]] = []

    # 1. HTML <table>...</table> blocks
    if clean_fmt in ("auto", "html"):
        html_re = re.compile(str(patterns["html_table_block_regex"]), re.IGNORECASE | re.DOTALL)
        for match in html_re.finditer(raw_text):
            start_c, end_c = match.start(), match.end()
            parser = _HtmlTableBlockParser()
            parser.feed(match.group(0))
            parser.close()
            if not parser.rows:
                continue
            first_row = parser.rows[0]
            raw_headers = [text for _, text in first_row]
            data_raw = [[text for _, text in r] for r in parser.rows[1:]]
            norm_headers, capped_raw, role_map = _normalize_headers(raw_headers, active_grid)
            row_dicts, truncated = _rows_to_dicts(norm_headers, data_raw, active_grid)
            if not norm_headers:
                continue
            start_line = raw_text.count("\n", 0, start_c) + 1
            end_line = raw_text.count("\n", 0, end_c) + 1
            extracted.append(
                {
                    "format": "html",
                    "headers": norm_headers,
                    "raw_headers": capped_raw,
                    "column_role_map": role_map,
                    "row_count": len(row_dicts),
                    "truncated": truncated,
                    "rows": row_dicts,
                    "provenance_span": {
                        "start_char": start_c,
                        "end_char": end_c,
                        "start_line": start_line,
                        "end_line": end_line,
                    },
                }
            )
            claimed_char_ranges.append((start_c, end_c))

    # 2. Fenced ```csv / ```tsv blocks
    if clean_fmt in ("auto", "csv", "tsv"):
        fence_re = re.compile(
            str(patterns["fenced_table_block_regex"]),
            re.IGNORECASE | re.MULTILINE | re.DOTALL,
        )
        for match in fence_re.finditer(raw_text):
            fence_lang = match.group(1).strip().lower()
            if clean_fmt != "auto" and fence_lang != clean_fmt:
                continue
            start_c, end_c = match.start(), match.end()
            if _range_overlaps(start_c, end_c, claimed_char_ranges):
                continue
            delim = "\t" if fence_lang == "tsv" else ","
            start_line = raw_text.count("\n", 0, start_c) + 1
            end_line = raw_text.count("\n", 0, end_c) + 1
            parsed_tbl = _parse_delimited_block(
                match.group(1 + 1),
                delimiter=delim,
                fmt_label=fence_lang,
                require_header_heuristic=False,
                start_char=start_c,
                end_char=end_c,
                start_line=start_line,
                end_line=end_line,
                grid=active_grid,
            )
            if parsed_tbl is not None:
                extracted.append(parsed_tbl)
                claimed_char_ranges.append((start_c, end_c))

    line_spans = _compute_line_offsets(raw_text)
    claimed_lines: set[int] = set()
    for idx, (_, l_start, l_end, _) in enumerate(line_spans):
        check_end = l_end if l_end > l_start else l_start + 1
        if _range_overlaps(l_start, check_end, claimed_char_ranges):
            claimed_lines.add(idx)

    # 3. Markdown pipe tables
    if clean_fmt in ("auto", "markdown"):
        sep_re = re.compile(str(patterns["markdown_separator_cell_regex"]))
        idx = 0
        total_lines = len(line_spans)
        while idx + 1 < total_lines:
            if idx in claimed_lines or (idx + 1) in claimed_lines:
                idx += 1
                continue
            header_cells = _split_markdown_pipe_line(line_spans[idx][-1])
            sep_cells = _split_markdown_pipe_line(line_spans[idx + 1][-1])
            if (
                header_cells is not None
                and len(header_cells) >= min_md_cols
                and sep_cells is not None
                and len(sep_cells) == len(header_cells)
                and _is_markdown_separator(sep_cells, sep_re, min_md_cols)
            ):
                data_rows_raw: list[list[str]] = []
                end_idx = idx + 1
                scan_idx = idx + md_data_offset
                while scan_idx < total_lines and scan_idx not in claimed_lines:
                    row_cells = _split_markdown_pipe_line(line_spans[scan_idx][-1])
                    if row_cells is None or _is_markdown_separator(row_cells, sep_re, min_md_cols):
                        break
                    data_rows_raw.append(row_cells)
                    end_idx = scan_idx
                    scan_idx += 1

                norm_headers, capped_raw, role_map = _normalize_headers(header_cells, active_grid)
                row_dicts, truncated = _rows_to_dicts(norm_headers, data_rows_raw, active_grid)
                start_line, start_c, _, _ = line_spans[idx]
                end_line, _, end_c, _ = line_spans[end_idx]
                extracted.append(
                    {
                        "format": "markdown",
                        "headers": norm_headers,
                        "raw_headers": capped_raw,
                        "column_role_map": role_map,
                        "row_count": len(row_dicts),
                        "truncated": truncated,
                        "rows": row_dicts,
                        "provenance_span": {
                            "start_char": start_c,
                            "end_char": end_c,
                            "start_line": start_line,
                            "end_line": end_line,
                        },
                    }
                )
                claimed_char_ranges.append((start_c, end_c))
                for mark_i in range(idx, end_idx + 1):
                    claimed_lines.add(mark_i)
                idx = end_idx + 1
                continue
            idx += 1

    # 4. Unfenced CSV / TSV blocks
    if clean_fmt in ("auto", "csv", "tsv"):
        if clean_fmt in ("csv", "tsv") and not claimed_char_ranges:
            delim = "\t" if clean_fmt == "tsv" else ","
            non_empty_indices = [i for i, item in enumerate(line_spans) if item[-1].strip()]
            if non_empty_indices:
                first_i = non_empty_indices[0]
                last_i = non_empty_indices[-1]
                start_line, start_c, _, _ = line_spans[first_i]
                end_line, _, end_c, _ = line_spans[last_i]
                parsed_tbl = _parse_delimited_block(
                    raw_text[start_c:end_c],
                    delimiter=delim,
                    fmt_label=clean_fmt,
                    require_header_heuristic=False,
                    start_char=start_c,
                    end_char=end_c,
                    start_line=start_line,
                    end_line=end_line,
                    grid=active_grid,
                )
                if parsed_tbl is not None:
                    extracted.append(parsed_tbl)
                    claimed_char_ranges.append((start_c, end_c))
                    for mark_i in range(first_i, last_i + 1):
                        claimed_lines.add(mark_i)
        else:
            block_start: int | None = None
            contiguous_blocks: list[tuple[int, int]] = []
            for i, (_, _, _, text_line) in enumerate(line_spans):
                if i not in claimed_lines and text_line.strip():
                    if block_start is None:
                        block_start = i
                else:
                    if block_start is not None:
                        contiguous_blocks.append((block_start, i - 1))
                        block_start = None
            if block_start is not None:
                contiguous_blocks.append((block_start, len(line_spans) - 1))

            candidate_modes = (
                [("tsv", "\t"), ("csv", ",")]
                if clean_fmt == "auto"
                else [(clean_fmt, "\t" if clean_fmt == "tsv" else ",")]
            )
            for b_start, b_end in contiguous_blocks:
                start_line, start_c, _, _ = line_spans[b_start]
                end_line, _, end_c, _ = line_spans[b_end]
                block_slice = raw_text[start_c:end_c]
                for mode_label, delim in candidate_modes:
                    if delim not in block_slice:
                        continue
                    parsed_tbl = _parse_delimited_block(
                        block_slice,
                        delimiter=delim,
                        fmt_label=mode_label,
                        require_header_heuristic=(clean_fmt == "auto"),
                        start_char=start_c,
                        end_char=end_c,
                        start_line=start_line,
                        end_line=end_line,
                        grid=active_grid,
                    )
                    if parsed_tbl is not None:
                        extracted.append(parsed_tbl)
                        claimed_char_ranges.append((start_c, end_c))
                        break

    extracted.sort(key=lambda tbl: int(tbl["provenance_span"]["start_char"]))
    limited = extracted[:max_tables]
    for tbl_idx, tbl in enumerate(limited):
        tbl["table_index"] = tbl_idx
    return limited


def _extract_prose_statements(segment_text: str, grid: Mapping[str, Any]) -> list[str]:
    limits = grid["limits"]
    min_chars = int(limits["min_prose_chars"])
    max_chars = int(limits["max_content_chars"])
    sent_re = re.compile(str(grid["patterns"]["prose_sentence_split_regex"]))

    paragraphs: list[str] = []
    para_buf: list[str] = []

    def _flush_para() -> None:
        if para_buf:
            joined = _WHITESPACE_RE.sub(" ", " ".join(para_buf)).strip()
            if joined:
                paragraphs.append(joined)
            para_buf.clear()

    for raw_line in segment_text.splitlines():
        sline = raw_line.strip()
        if not sline or _FENCE_LINE_RE.match(sline) or _HR_LINE_RE.match(sline):
            _flush_para()
            continue
        if _HEADING_PREFIX_RE.match(sline) and sline.startswith("#"):
            _flush_para()
            clean_heading = _HEADING_PREFIX_RE.sub("", sline).strip()
            if clean_heading:
                paragraphs.append(clean_heading)
            continue
        if _LIST_BULLET_RE.match(sline):
            _flush_para()
            clean_bullet = _LIST_BULLET_RE.sub("", sline).strip()
            if clean_bullet:
                paragraphs.append(clean_bullet)
            continue
        para_buf.append(sline)
    _flush_para()

    statements: list[str] = []
    for para in paragraphs:
        for piece in sent_re.split(para):
            cleaned = _WHITESPACE_RE.sub(" ", piece).strip()
            if len(cleaned) >= min_chars:
                statements.append(cleaned[:max_chars])
    return statements


def _resolve_row_role_value(
    row: Mapping[str, str],
    role_map: Mapping[str, str],
    target_role: str,
) -> str | None:
    for col_name, mapped_role in role_map.items():
        if mapped_role == target_role:
            val = str(row.get(col_name, "")).strip()
            if val:
                return val
    return None


def _hash_canonical(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def ingest_bitemporal_episode(
    raw_text: str,
    *,
    episode_id: str,
    source_ref: str,
    recorded_at: str | None = None,
    valid_from: str | None = None,
    valid_to: str | None = None,
    fmt: str = "auto",
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Ingest structured tables and prose statements into bi-temporal 0-100 episode atoms with immutable SHA-256 receipt."""
    if not isinstance(raw_text, str):
        raise TypeError("raw_text must be a string")
    clean_episode_id = str(episode_id).strip()
    if not clean_episode_id:
        raise ValueError("episode_id must be a non-empty string")
    clean_source_ref = str(source_ref).strip()
    if not clean_source_ref:
        raise ValueError("source_ref must be a non-empty string")

    firewall = SecretFirewallGate()
    for label, text_val in (
        ("raw_text", raw_text),
        ("episode_id", clean_episode_id),
        ("source_ref", clean_source_ref),
    ):
        scan = firewall.scan_text(text_val, location=label)
        if not scan.passed:
            detail = "; ".join(f.message for f in scan.findings)
            raise ValueError(f"SecretFirewallGate blocked episode ingestion ({label}): {detail}")

    active_grid = dict(grid) if grid is not None else load_episode_ingest_grid()
    limits = active_grid["limits"]
    weights = active_grid["analog_weights"]
    t_defs = active_grid["temporal_defaults"]
    patterns = active_grid["patterns"]

    max_atoms = int(limits["max_atoms_per_episode"])
    max_content = int(limits["max_content_chars"])
    hash_prefix_len = int(limits["atom_hash_prefix_chars"])
    max_slug_len = int(limits["max_id_slug_chars"])
    ep_slug = _safe_slug(clean_episode_id, max_slug_len, str(patterns["episode_fallback_slug"]))

    has_explicit_ep_ts = recorded_at is not None or valid_from is not None
    ep_recorded_at = _normalize_iso_timestamp(
        recorded_at if recorded_at is not None else t_defs["default_recorded_at"],
        allow_none=False,
        temporal_defaults=t_defs,
    )
    assert ep_recorded_at is not None

    ep_valid_from = _normalize_iso_timestamp(
        valid_from if valid_from is not None else t_defs["default_valid_from"],
        allow_none=False,
        temporal_defaults=t_defs,
    )
    assert ep_valid_from is not None

    ep_valid_to = _normalize_iso_timestamp(
        valid_to if valid_to is not None else t_defs["default_valid_to"],
        allow_none=True,
        temporal_defaults=t_defs,
    )
    if ep_valid_to is not None and ep_valid_to < ep_valid_from:
        raise ValueError(f"valid_to ({ep_valid_to}) must not precede valid_from ({ep_valid_from})")

    tables = extract_structured_tables(raw_text, fmt=fmt, grid=active_grid)

    table_w = weights["structured_table_row"]
    prose_w = weights["prose_statement"]
    ts_bonus = float(weights["explicit_timestamp_confidence_bonus"])
    closed_penalty = float(weights["bounded_validity_freshness_penalty"])
    col_bonus = float(weights["field_density_strength_bonus_per_col"])
    max_col_bonus = float(weights["max_field_density_strength_bonus"])

    atoms: list[dict[str, Any]] = []

    def _append_prose_segment(seg_text: str) -> None:
        if len(atoms) >= max_atoms:
            return
        for stmt in _extract_prose_statements(seg_text, active_grid):
            if len(atoms) >= max_atoms:
                break
            conf = float(prose_w["confidence_0_100"]) + (ts_bonus if has_explicit_ep_ts else 0.0)
            strength = float(prose_w["signal_strength_0_100"])
            fresh = float(prose_w["freshness_0_100"]) - (
                closed_penalty if ep_valid_to is not None else 0.0
            )
            c_val = _clamp_analog(conf, active_grid)
            s_val = _clamp_analog(strength, active_grid)
            f_val = _clamp_analog(fresh, active_grid)
            structured: dict[str, Any] = {}
            atom_idx = len(atoms)
            digest_payload = {
                "atom_index": atom_idx,
                "atom_kind": "prose_statement",
                "episode_id": clean_episode_id,
                "source_ref": clean_source_ref,
                "valid_from": ep_valid_from,
                "valid_to": ep_valid_to,
                "recorded_at": ep_recorded_at,
                "confidence_0_100": c_val,
                "signal_strength_0_100": s_val,
                "freshness_0_100": f_val,
                "content_text": stmt,
                "structured_fields": structured,
            }
            atom_sha = _hash_canonical(digest_payload)
            atom_id = f"{ep_slug}_atom_{atom_idx}_{atom_sha[:hash_prefix_len]}"
            atoms.append(
                {
                    "atom_id": atom_id,
                    "episode_id": clean_episode_id,
                    "source_ref": clean_source_ref,
                    "atom_kind": "prose_statement",
                    "valid_from": ep_valid_from,
                    "valid_to": ep_valid_to,
                    "recorded_at": ep_recorded_at,
                    "confidence_0_100": c_val,
                    "signal_strength_0_100": s_val,
                    "freshness_0_100": f_val,
                    "content_text": stmt,
                    "structured_fields": structured,
                    "atom_sha256": atom_sha,
                }
            )

    def _append_table_atoms(tbl: Mapping[str, Any]) -> None:
        role_map: Mapping[str, str] = tbl["column_role_map"]
        headers: list[str] = list(tbl["headers"])
        for row in tbl["rows"]:
            if len(atoms) >= max_atoms:
                break
            row_src = _resolve_row_role_value(row, role_map, "source_ref") or clean_source_ref

            raw_row_rec = _resolve_row_role_value(row, role_map, "recorded_at")
            row_recorded_at = ep_recorded_at
            has_row_ts = has_explicit_ep_ts
            if raw_row_rec is not None:
                try:
                    norm_rec = _normalize_iso_timestamp(
                        raw_row_rec, allow_none=False, temporal_defaults=t_defs
                    )
                    if norm_rec is not None:
                        row_recorded_at = norm_rec
                        has_row_ts = True
                except ValueError:
                    pass

            raw_row_vf = _resolve_row_role_value(row, role_map, "valid_from")
            row_valid_from = ep_valid_from
            if raw_row_vf is not None:
                try:
                    norm_vf = _normalize_iso_timestamp(
                        raw_row_vf, allow_none=False, temporal_defaults=t_defs
                    )
                    if norm_vf is not None:
                        row_valid_from = norm_vf
                        has_row_ts = True
                except ValueError:
                    pass

            raw_row_vt = _resolve_row_role_value(row, role_map, "valid_to")
            row_valid_to = ep_valid_to
            if raw_row_vt is not None:
                try:
                    row_valid_to = _normalize_iso_timestamp(
                        raw_row_vt, allow_none=True, temporal_defaults=t_defs
                    )
                except ValueError:
                    pass
            if row_valid_to is not None and row_valid_to < row_valid_from:
                raise ValueError(
                    f"Row valid_to ({row_valid_to}) must not precede valid_from ({row_valid_from})"
                )

            non_empty_cols = sum(1 for val in row.values() if str(val).strip())
            density_bonus = min(max_col_bonus, float(non_empty_cols) * col_bonus)

            override_conf = _try_parse_float(
                _resolve_row_role_value(row, role_map, "confidence_0_100")
            )
            conf = (
                override_conf
                if override_conf is not None
                else (float(table_w["confidence_0_100"]) + (ts_bonus if has_row_ts else 0.0))
            )

            override_str = _try_parse_float(
                _resolve_row_role_value(row, role_map, "signal_strength_0_100")
            )
            strength = (
                override_str
                if override_str is not None
                else (float(table_w["signal_strength_0_100"]) + density_bonus)
            )

            override_fresh = _try_parse_float(
                _resolve_row_role_value(row, role_map, "freshness_0_100")
            )
            fresh = (
                override_fresh
                if override_fresh is not None
                else (
                    float(table_w["freshness_0_100"])
                    - (closed_penalty if row_valid_to is not None else 0.0)
                )
            )

            c_val = _clamp_analog(conf, active_grid)
            s_val = _clamp_analog(strength, active_grid)
            f_val = _clamp_analog(fresh, active_grid)

            kv_parts = [f"{col}={row[col]}" for col in headers if str(row.get(col, "")).strip()]
            content_text = "; ".join(kv_parts)[:max_content]
            structured = dict(row)
            atom_idx = len(atoms)
            digest_payload = {
                "atom_index": atom_idx,
                "atom_kind": "table_row",
                "episode_id": clean_episode_id,
                "source_ref": row_src,
                "valid_from": row_valid_from,
                "valid_to": row_valid_to,
                "recorded_at": row_recorded_at,
                "confidence_0_100": c_val,
                "signal_strength_0_100": s_val,
                "freshness_0_100": f_val,
                "content_text": content_text,
                "structured_fields": structured,
            }
            atom_sha = _hash_canonical(digest_payload)
            atom_id = f"{ep_slug}_atom_{atom_idx}_{atom_sha[:hash_prefix_len]}"
            atoms.append(
                {
                    "atom_id": atom_id,
                    "episode_id": clean_episode_id,
                    "source_ref": row_src,
                    "atom_kind": "table_row",
                    "valid_from": row_valid_from,
                    "valid_to": row_valid_to,
                    "recorded_at": row_recorded_at,
                    "confidence_0_100": c_val,
                    "signal_strength_0_100": s_val,
                    "freshness_0_100": f_val,
                    "content_text": content_text,
                    "structured_fields": structured,
                    "atom_sha256": atom_sha,
                }
            )

    cursor = 0
    for tbl in tables:
        span = tbl["provenance_span"]
        t_start = int(span["start_char"])
        t_end = int(span["end_char"])
        if t_start > cursor:
            _append_prose_segment(raw_text[cursor:t_start])
        _append_table_atoms(tbl)
        cursor = max(cursor, t_end)
    if cursor < len(raw_text):
        _append_prose_segment(raw_text[cursor:])

    post_scan = firewall.scan_payload(atoms, location="atoms")
    if not post_scan.passed:
        detail = "; ".join(f.message for f in post_scan.findings)
        raise ValueError(f"SecretFirewallGate blocked extracted episode atoms: {detail}")

    episode_sha256 = _hash_canonical(
        {
            "schema_id": str(active_grid["receipt_schema_id"]),
            "episode_id": clean_episode_id,
            "source_ref": clean_source_ref,
            "recorded_at": ep_recorded_at,
            "valid_from": ep_valid_from,
            "valid_to": ep_valid_to,
            "table_count": len(tables),
            "atom_sha256_list": [atom["atom_sha256"] for atom in atoms],
        }
    )

    return {
        "ok": True,
        "schema_id": str(active_grid["receipt_schema_id"]),
        "episode_id": clean_episode_id,
        "source_ref": clean_source_ref,
        "recorded_at": ep_recorded_at,
        "valid_from": ep_valid_from,
        "valid_to": ep_valid_to,
        "format": str(fmt).strip().lower(),
        "episode_sha256": episode_sha256,
        "table_count": len(tables),
        "tables": tables,
        "atom_count": len(atoms),
        "atoms": atoms,
    }
