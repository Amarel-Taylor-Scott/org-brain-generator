"""Static conformance and runtime safety gates for org-brain-generator."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .grid_runtime import NodeGrid, load_grid

_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_SPLIT_TOKEN_RE = re.compile(r"[^a-zA-Z0-9]+")


@dataclass(frozen=True)
class GateFinding:
    """Single deterministic finding reported by a conformance gate."""

    gate: str
    location: str
    message: str


@dataclass
class GateResult:
    """Aggregated outcome for a single conformance gate."""

    gate: str
    findings: list[GateFinding] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.findings) == 0


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest()


def _resolve_grid(grid: NodeGrid | None) -> NodeGrid:
    return grid if grid is not None else load_grid()


def _should_skip_path(path: Path, skip_dirs: set[str]) -> bool:
    for part in path.parts:
        if part in skip_dirs or part.endswith(".egg-info"):
            return True
    return False


def _tokenize_identifier(text: str) -> list[str]:
    spaced = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", text)
    parts = [tok.lower() for tok in _SPLIT_TOKEN_RE.split(spaced) if tok]
    tokens = list(parts)
    if len(parts) > 1:
        idx = 0
        limit = len(parts) - 1
        while idx < limit:
            tokens.append(f"{parts[idx]}_{parts[idx + 1]}")
            tokens.append(f"{parts[idx]}{parts[idx + 1]}")
            idx += 1
    return tokens


def _iter_strings(payload: Any, prefix: str = "$") -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    if isinstance(payload, str):
        found.append((prefix, payload))
    elif isinstance(payload, dict):
        for key, value in payload.items():
            key_path = f"{prefix}.{key}"
            found.append((key_path, str(key)))
            found.extend(_iter_strings(value, prefix=key_path))
    elif isinstance(payload, list):
        for idx, item in enumerate(payload):
            found.extend(_iter_strings(item, prefix=f"{prefix}[{idx}]"))
    return found


class ZeroHardcodedValuesAstGate:
    """Rejects numeric literals outside allowed identities in Python AST."""

    gate_name = "ZeroHardcodedValuesAstGate"

    def __init__(self, grid: NodeGrid | None = None) -> None:
        active = _resolve_grid(grid)
        allowed = active.const("allowed_numeric_literals")
        self._allowed: set[int | float] = set(allowed)

    def scan_source(self, source: str, location: str = "<source>") -> GateResult:
        result = GateResult(gate=self.gate_name)
        tree = ast.parse(source, filename=location)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant):
                value = node.value
                if isinstance(value, bool):
                    continue
                if isinstance(value, (int, float, complex)):
                    if value not in self._allowed:
                        lineno = getattr(node, "lineno", 0)
                        result.findings.append(
                            GateFinding(
                                gate=self.gate_name,
                                location=f"{location}:{lineno}",
                                message=f"Disallowed numeric literal {value!r}",
                            )
                        )
        return result

    def scan_file(self, path: str | Path) -> GateResult:
        target = Path(path)
        return self.scan_source(target.read_text(encoding="utf-8"), location=str(target))

    def scan_paths(self, paths: list[Path]) -> GateResult:
        result = GateResult(gate=self.gate_name)
        for target in sorted(paths):
            if target.suffix == ".py" and target.is_file():
                sub = self.scan_file(target)
                result.findings.extend(sub.findings)
        return result


class DomainAgnosticNamingGate:
    """Rejects vertical-specific or brand-specific tokens via SHA-256 digests."""

    gate_name = "DomainAgnosticNamingGate"

    def __init__(self, grid: NodeGrid | None = None) -> None:
        active = _resolve_grid(grid)
        self._banned: set[str] = set(active.const("banned_token_sha256_digests"))
        self._skip_dirs: set[str] = set(active.const("skip_dir_names"))
        self._extensions: set[str] = set(active.const("text_scan_extensions"))
        self._digest_len: int = int(active.const("digest_hex_length"))

    def _check_tokens(self, text: str, location: str, result: GateResult) -> None:
        seen_digests: set[str] = set()
        for token in _tokenize_identifier(text):
            digest = _sha256_hex(token)
            if digest in self._banned and digest not in seen_digests:
                seen_digests.add(digest)
                result.findings.append(
                    GateFinding(
                        gate=self.gate_name,
                        location=location,
                        message=f"Matched banned token digest {digest[:self._digest_len]}",
                    )
                )

    def scan_text(self, text: str, location: str = "<text>") -> GateResult:
        result = GateResult(gate=self.gate_name)
        self._check_tokens(text, location, result)
        return result

    def scan_python_ast(self, source: str, location: str = "<source>") -> GateResult:
        result = GateResult(gate=self.gate_name)
        tree = ast.parse(source, filename=location)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self._check_tokens(node.name, f"{location}:{node.lineno}", result)
            elif isinstance(node, ast.arg):
                self._check_tokens(node.arg, f"{location}:{node.lineno}", result)
        return result

    def scan_json_file(self, path: Path) -> GateResult:
        result = GateResult(gate=self.gate_name)
        payload = json.loads(path.read_text(encoding="utf-8"))
        for key_path, value in _iter_strings(payload):
            self._check_tokens(value, f"{path}:{key_path}", result)
        return result

    def scan_tree(self, root: str | Path) -> GateResult:
        base = Path(root)
        result = GateResult(gate=self.gate_name)
        for path in sorted(base.rglob("*")):
            rel = path.relative_to(base)
            if _should_skip_path(rel, self._skip_dirs):
                continue
            self._check_tokens(path.name, str(rel), result)
            if not path.is_file() or path.suffix not in self._extensions:
                continue
            text = path.read_text(encoding="utf-8")
            if path.suffix == ".py":
                result.findings.extend(self.scan_python_ast(text, location=str(rel)).findings)
            if path.suffix == ".json":
                result.findings.extend(self.scan_json_file(path).findings)
            else:
                result.findings.extend(self.scan_text(text, location=str(rel)).findings)
        return result


class ZeroEmDashGate:
    """Rejects Unicode em dash characters anywhere in scanned text trees."""

    gate_name = "ZeroEmDashGate"

    def __init__(self, grid: NodeGrid | None = None) -> None:
        active = _resolve_grid(grid)
        self._em_dash = chr(int(active.const("em_dash_codepoint")))
        self._skip_dirs: set[str] = set(active.const("skip_dir_names"))
        self._extensions: set[str] = set(active.const("text_scan_extensions"))

    def scan_text(self, text: str, location: str = "<text>") -> GateResult:
        result = GateResult(gate=self.gate_name)
        for lineno, line in enumerate(text.splitlines(), start=1):
            if self._em_dash in line:
                result.findings.append(
                    GateFinding(
                        gate=self.gate_name,
                        location=f"{location}:{lineno}",
                        message="Em dash character is disallowed",
                    )
                )
        return result

    def scan_tree(self, root: str | Path) -> GateResult:
        base = Path(root)
        result = GateResult(gate=self.gate_name)
        for path in sorted(base.rglob("*")):
            rel = path.relative_to(base)
            if _should_skip_path(rel, self._skip_dirs) or not path.is_file():
                continue
            if path.suffix not in self._extensions:
                continue
            text = path.read_text(encoding="utf-8")
            result.findings.extend(self.scan_text(text, location=str(rel)).findings)
        return result


class AnalogEpistemicLanguageGate:
    """Rejects static rule-book and binary yes/no approval phrasing in Org Brain trees."""

    gate_name = "AnalogEpistemicLanguageGate"

    def __init__(self, grid: NodeGrid | None = None) -> None:
        active = _resolve_grid(grid)
        pattern_hex = str(active.const("banned_analog_copy_regex_hex"))
        pattern_str = bytes.fromhex(pattern_hex).decode("utf-8")
        self._pattern = re.compile(pattern_str, re.IGNORECASE)
        self._skip_dirs: set[str] = set(active.const("skip_dir_names"))
        self._extensions: set[str] = set(active.const("text_scan_extensions"))

    def scan_text(self, text: str, location: str = "<text>") -> GateResult:
        result = GateResult(gate=self.gate_name)
        for lineno, line in enumerate(text.splitlines(), start=1):
            match = self._pattern.search(line)
            if match:
                result.findings.append(
                    GateFinding(
                        gate=self.gate_name,
                        location=f"{location}:{lineno}",
                        message=f"Disallowed static/binary phrase '{match.group(0)}'",
                    )
                )
        return result

    def scan_tree(self, root: str | Path) -> GateResult:
        base = Path(root)
        result = GateResult(gate=self.gate_name)
        for path in sorted(base.rglob("*")):
            rel = path.relative_to(base)
            if _should_skip_path(rel, self._skip_dirs) or not path.is_file():
                continue
            if path.suffix not in self._extensions:
                continue
            text = path.read_text(encoding="utf-8")
            result.findings.extend(self.scan_text(text, location=str(rel)).findings)
        return result



class AbsoluteHomePathGate:
    """Rejects machine-local absolute home directory paths in repo files."""

    gate_name = "AbsoluteHomePathGate"

    def __init__(self, grid: NodeGrid | None = None) -> None:
        active = _resolve_grid(grid)
        self._pattern = re.compile(str(active.const("home_path_pattern")))
        self._skip_dirs: set[str] = set(active.const("skip_dir_names"))
        self._extensions: set[str] = set(active.const("text_scan_extensions"))
        self._runtime_home = str(Path.home())

    def scan_text(self, text: str, location: str = "<text>") -> GateResult:
        result = GateResult(gate=self.gate_name)
        for lineno, line in enumerate(text.splitlines(), start=1):
            if self._pattern.search(line) or (
                self._runtime_home and self._runtime_home in line
            ):
                result.findings.append(
                    GateFinding(
                        gate=self.gate_name,
                        location=f"{location}:{lineno}",
                        message="Absolute home directory path is disallowed",
                    )
                )
        return result

    def scan_tree(self, root: str | Path) -> GateResult:
        base = Path(root)
        result = GateResult(gate=self.gate_name)
        for path in sorted(base.rglob("*")):
            rel = path.relative_to(base)
            if _should_skip_path(rel, self._skip_dirs) or not path.is_file():
                continue
            if path.suffix not in self._extensions:
                continue
            text = path.read_text(encoding="utf-8")
            result.findings.extend(self.scan_text(text, location=str(rel)).findings)
        return result


class AnalogEpistemicLanguageGate:
    """Rejects static rule-book and binary yes/no approval phrasing in Org Brain trees."""

    gate_name = "AnalogEpistemicLanguageGate"

    def __init__(self, grid: NodeGrid | None = None) -> None:
        active = _resolve_grid(grid)
        pattern_hex = str(active.const("banned_analog_copy_regex_hex"))
        pattern_str = bytes.fromhex(pattern_hex).decode("utf-8")
        self._pattern = re.compile(pattern_str, re.IGNORECASE)
        self._skip_dirs: set[str] = set(active.const("skip_dir_names"))
        self._extensions: set[str] = set(active.const("text_scan_extensions"))

    def scan_text(self, text: str, location: str = "<text>") -> GateResult:
        result = GateResult(gate=self.gate_name)
        for lineno, line in enumerate(text.splitlines(), start=1):
            match = self._pattern.search(line)
            if match:
                result.findings.append(
                    GateFinding(
                        gate=self.gate_name,
                        location=f"{location}:{lineno}",
                        message=f"Disallowed static/binary phrase '{match.group(0)}'",
                    )
                )
        return result

    def scan_tree(self, root: str | Path) -> GateResult:
        base = Path(root)
        result = GateResult(gate=self.gate_name)
        for path in sorted(base.rglob("*")):
            rel = path.relative_to(base)
            if _should_skip_path(rel, self._skip_dirs) or not path.is_file():
                continue
            if path.suffix not in self._extensions:
                continue
            text = path.read_text(encoding="utf-8")
            result.findings.extend(self.scan_text(text, location=str(rel)).findings)
        return result



class StdlibOnlyImportGate:
    """Ensures Python source imports only Python stdlib or the package itself."""

    gate_name = "StdlibOnlyImportGate"

    def __init__(
        self,
        grid: NodeGrid | None = None,
        extra_allowed: set[str] | None = None,
    ) -> None:
        active = _resolve_grid(grid)
        self._allowed = set(sys.stdlib_module_names)
        self._allowed.add(str(active.const("allowed_module_name")))
        if extra_allowed:
            self._allowed.update(extra_allowed)

    def scan_source(self, source: str, location: str = "<source>") -> GateResult:
        result = GateResult(gate=self.gate_name)
        tree = ast.parse(source, filename=location)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in self._allowed:
                        result.findings.append(
                            GateFinding(
                                gate=self.gate_name,
                                location=f"{location}:{node.lineno}",
                                message=f"Non-stdlib import '{alias.name}'",
                            )
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.level and node.level > 0:
                    continue
                if node.module:
                    top = node.module.split(".")[0]
                    if top not in self._allowed:
                        result.findings.append(
                            GateFinding(
                                gate=self.gate_name,
                                location=f"{location}:{node.lineno}",
                                message=f"Non-stdlib import from '{node.module}'",
                            )
                        )
        return result

    def scan_paths(self, paths: list[Path]) -> GateResult:
        result = GateResult(gate=self.gate_name)
        for target in sorted(paths):
            if target.suffix == ".py" and target.is_file():
                sub = self.scan_source(target.read_text(encoding="utf-8"), location=str(target))
                result.findings.extend(sub.findings)
        return result


class SecretFirewallGate:
    """Scans strings, JSON payloads, and files for credential-shaped secrets."""

    gate_name = "SecretFirewallGate"

    def __init__(self, grid: NodeGrid | None = None) -> None:
        active = _resolve_grid(grid)
        raw_patterns = list(active.const("secret_patterns"))
        self._patterns: list[tuple[str, re.Pattern[str]]] = [
            (str(item["id"]), re.compile(str(item["regex"]))) for item in raw_patterns
        ]
        self._skip_dirs: set[str] = set(active.const("skip_dir_names"))
        self._extensions: set[str] = set(active.const("text_scan_extensions"))

    def scan_text(self, text: str, location: str = "<text>") -> GateResult:
        result = GateResult(gate=self.gate_name)
        for pattern_id, regex in self._patterns:
            if regex.search(text):
                result.findings.append(
                    GateFinding(
                        gate=self.gate_name,
                        location=location,
                        message=f"Matched secret pattern '{pattern_id}'",
                    )
                )
        return result

    def scan_payload(self, payload: Any, location: str = "<payload>") -> GateResult:
        result = GateResult(gate=self.gate_name)
        for key_path, value in _iter_strings(payload):
            sub = self.scan_text(value, location=f"{location}:{key_path}")
            result.findings.extend(sub.findings)
        return result

    def scan_tree(self, root: str | Path) -> GateResult:
        base = Path(root)
        result = GateResult(gate=self.gate_name)
        for path in sorted(base.rglob("*")):
            rel = path.relative_to(base)
            if _should_skip_path(rel, self._skip_dirs) or not path.is_file():
                continue
            if path.suffix not in self._extensions:
                continue
            text = path.read_text(encoding="utf-8")
            result.findings.extend(self.scan_text(text, location=str(rel)).findings)
        return result


class AnalogEpistemicLanguageGate:
    """Rejects static rule-book and binary yes/no approval phrasing in Org Brain trees."""

    gate_name = "AnalogEpistemicLanguageGate"

    def __init__(self, grid: NodeGrid | None = None) -> None:
        active = _resolve_grid(grid)
        pattern_hex = str(active.const("banned_analog_copy_regex_hex"))
        pattern_str = bytes.fromhex(pattern_hex).decode("utf-8")
        self._pattern = re.compile(pattern_str, re.IGNORECASE)
        self._skip_dirs: set[str] = set(active.const("skip_dir_names"))
        self._extensions: set[str] = set(active.const("text_scan_extensions"))

    def scan_text(self, text: str, location: str = "<text>") -> GateResult:
        result = GateResult(gate=self.gate_name)
        for lineno, line in enumerate(text.splitlines(), start=1):
            match = self._pattern.search(line)
            if match:
                result.findings.append(
                    GateFinding(
                        gate=self.gate_name,
                        location=f"{location}:{lineno}",
                        message=f"Disallowed static/binary phrase '{match.group(0)}'",
                    )
                )
        return result

    def scan_tree(self, root: str | Path) -> GateResult:
        base = Path(root)
        result = GateResult(gate=self.gate_name)
        for path in sorted(base.rglob("*")):
            rel = path.relative_to(base)
            if _should_skip_path(rel, self._skip_dirs) or not path.is_file():
                continue
            if path.suffix not in self._extensions:
                continue
            text = path.read_text(encoding="utf-8")
            result.findings.extend(self.scan_text(text, location=str(rel)).findings)
        return result

