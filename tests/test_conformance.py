"""Strict conformance gate tests covering repo, generated artifacts, and SKILL.md parity."""

from __future__ import annotations

import re
from pathlib import Path

from org_brain_generator.blueprint import list_presets, load_preset
from org_brain_generator.gates import (
    AbsoluteHomePathGate,
    AnalogEpistemicLanguageGate,
    DomainAgnosticNamingGate,
    SecretFirewallGate,
    StdlibOnlyImportGate,
    ZeroEmDashGate,
    ZeroHardcodedValuesAstGate,
)
from org_brain_generator.generator import generate_workspace

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src" / "org_brain_generator"
URL_RE = re.compile(r"https?://[^\s)\"'`>]+")
PINNED_USES_RE = re.compile(r"uses:\s+([A-Za-z0-9_.\-/]+)@([0-9a-f]{40})\b")
ANY_USES_RE = re.compile(r"uses:\s+([^\s#]+)")


def test_zero_hardcoded_values_in_package_source() -> None:
    gate = ZeroHardcodedValuesAstGate()
    py_files = sorted(SRC_DIR.glob("*.py"))
    assert py_files
    result = gate.scan_paths(py_files)
    assert result.passed, [f"{x.location}: {x.message}" for x in result.findings]


def test_stdlib_only_imports_in_source_and_generated_runtime(tmp_path: Path) -> None:
    gate = StdlibOnlyImportGate()
    src_result = gate.scan_paths(sorted(SRC_DIR.glob("*.py")))
    assert src_result.passed, [f"{x.location}: {x.message}" for x in src_result.findings]

    bp = load_preset("solo_local_sqlite")
    out_dir = tmp_path / "stdlib_check"
    generate_workspace(bp, out_dir)
    gen_result = gate.scan_paths([out_dir / "brain_runtime.py"])
    assert gen_result.passed, [f"{x.location}: {x.message}" for x in gen_result.findings]


def test_repo_passes_naming_em_dash_home_path_and_secret_gates() -> None:
    naming = DomainAgnosticNamingGate().scan_tree(REPO_ROOT)
    assert naming.passed, [f"{x.location}: {x.message}" for x in naming.findings]

    em_dash = ZeroEmDashGate().scan_tree(REPO_ROOT)
    assert em_dash.passed, [f"{x.location}: {x.message}" for x in em_dash.findings]

    home_path = AbsoluteHomePathGate().scan_tree(REPO_ROOT)
    assert home_path.passed, [f"{x.location}: {x.message}" for x in home_path.findings]

    secrets = SecretFirewallGate().scan_tree(REPO_ROOT)
    assert secrets.passed, [f"{x.location}: {x.message}" for x in secrets.findings]

    analog_copy = AnalogEpistemicLanguageGate().scan_tree(REPO_ROOT)
    assert analog_copy.passed, [f"{x.location}: {x.message}" for x in analog_copy.findings]


def test_generated_workspaces_pass_all_hygiene_gates(tmp_path: Path) -> None:
    for entry in list_presets():
        bp = load_preset(entry["preset"])
        out_dir = tmp_path / entry["preset"]
        generate_workspace(bp, out_dir)
        assert DomainAgnosticNamingGate().scan_tree(out_dir).passed
        assert ZeroEmDashGate().scan_tree(out_dir).passed
        assert AbsoluteHomePathGate().scan_tree(out_dir).passed
        assert SecretFirewallGate().scan_tree(out_dir).passed
        assert AnalogEpistemicLanguageGate().scan_tree(out_dir).passed


def test_gates_catch_synthetic_violations() -> None:
    assert not ZeroHardcodedValuesAstGate().scan_source("LIMIT = 42\n").passed
    assert not StdlibOnlyImportGate().scan_source("import requests\n").passed
    assert not ZeroEmDashGate().scan_text("bad " + chr(8212) + " text").passed
    fake_home = "/" + "home" + "/" + "someone" + "/project"
    assert not AbsoluteHomePathGate().scan_text(fake_home).passed
    banned_word = bytes.fromhex("7265616c5f657374617465").decode("ascii")
    assert not DomainAgnosticNamingGate().scan_text(f"class {banned_word}_store: pass").passed
    fake_secret = "gh" + "p_" + ("Zz99Yy88" * 4)
    assert not SecretFirewallGate().scan_text(f"token={fake_secret}").passed
    banned_rb = "rule" + "book"
    banned_rb_typo = "rule" + "boot"
    banned_ai = "approved" + " " + "items"
    shield_word = "sh" + "ield"
    assert not AnalogEpistemicLanguageGate().scan_text(f"open {banned_rb}").passed
    assert not AnalogEpistemicLanguageGate().scan_text(f"open {banned_rb_typo}").passed
    assert not AnalogEpistemicLanguageGate().scan_text(f"only {banned_ai}").passed
    for prefix in ("policy contradiction", "contradiction", "policy", "hygiene", "binary"):
        assert not AnalogEpistemicLanguageGate().scan_text(f"enable {prefix} {shield_word}").passed


def test_skill_md_parity_with_installed_skill() -> None:
    repo_skill = REPO_ROOT / "SKILL.md"
    installed_skill = Path.home() / ".agents" / "skills" / "org-brain-generator" / "SKILL.md"
    assert repo_skill.is_file()
    if installed_skill.is_file():
        assert repo_skill.read_text(encoding="utf-8") == installed_skill.read_text(encoding="utf-8")


def test_github_actions_are_sha_pinned_and_urls_are_unique() -> None:
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    all_uses = ANY_USES_RE.findall(ci_text)
    pinned = PINNED_USES_RE.findall(ci_text)
    assert len(all_uses) >= 2
    assert len(pinned) == len(all_uses)

    seen_urls: dict[str, list[str]] = {}
    for path in sorted(REPO_ROOT.rglob("*")):
        rel = path.relative_to(REPO_ROOT)
        if any(part in {".git", "__pycache__", ".pytest_cache", "build", "dist"} for part in rel.parts):
            continue
        if not path.is_file():
            continue
        if path.suffix not in {".py", ".md", ".json", ".yml", ".yaml", ".toml", ".tmpl", ".sql", ".ts", ".sh"}:
            continue
        text = path.read_text(encoding="utf-8")
        for url in URL_RE.findall(text):
            seen_urls.setdefault(url, []).append(str(rel))
    dups = {u: locs for u, locs in seen_urls.items() if len(locs) > 1}
    assert not dups, f"Duplicate URLs found: {dups}"
