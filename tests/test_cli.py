"""CLI integration tests for org-brain-generator."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from org_brain_generator.cli import main


def test_cli_end_to_end_subcommands(tmp_path: Path, capsys) -> None:
    assert main(["list-presets"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed["presets"]) == 7

    assert main(["matrix-combos", "--limit", "5"]) == 0
    matrix = json.loads(capsys.readouterr().out)
    assert len(matrix["axes"]) == 6
    assert matrix["valid_samples"]
    assert matrix["rejected_samples"]

    repo_root = Path(__file__).resolve().parent.parent
    bp_path = repo_root / "examples" / "blueprints" / "solo_local_sqlite.json"
    assert main(["validate-blueprint", str(bp_path)]) == 0
    validated = json.loads(capsys.readouterr().out)
    assert validated["valid"] is True

    out_dir = tmp_path / "cli_solo"
    assert main(["generate", "--preset", "solo_local_sqlite", "--out-dir", str(out_dir)]) == 0
    gen_payload = json.loads(capsys.readouterr().out)
    assert gen_payload["ok"] is True

    # Valid override mix-and-match via CLI flags.
    mix_dir = tmp_path / "cli_mix"
    assert (
        main(
            [
                "generate",
                "--preset",
                "solo_local_sqlite",
                "--out-dir",
                str(mix_dir),
                "--storage",
                "postgres_pgvector",
                "--graph",
                "postgres_recursive_cte",
                "--embedding",
                "cloud_api_embed",
                "--inference",
                "openai_compat_https_slot",
                "--queue",
                "external_broker_slot",
                "--auth",
                "scoped_api_key_slots",
            ]
        )
        == 0
    )
    mix_payload = json.loads(capsys.readouterr().out)
    assert mix_payload["workspace"]["composable_axes"]["inference_provider"] == "openai_compat_https_slot"

    # Invalid combo via CLI flags must fail closed.
    bad_dir = tmp_path / "cli_bad"
    assert (
        main(
            [
                "generate",
                "--preset",
                "edge_serverless_stack",
                "--out-dir",
                str(bad_dir),
                "--auth",
                "none_loopback",
            ]
        )
        == 1
    )
    err_payload = json.loads(capsys.readouterr().err)
    assert err_payload["ok"] is False

    report_path = tmp_path / "smoke_report.json"
    assert main(["smoke-test", str(out_dir), "--out", str(report_path)]) == 0
    smoke_payload = json.loads(capsys.readouterr().out)
    assert smoke_payload["passed"] is True
    assert smoke_payload["cases_passed"] == 6
    assert report_path.is_file()

    assert main(["grid-status", "--regime", "strict_enterprise"]) == 0
    grid_payload = json.loads(capsys.readouterr().out)
    assert grid_payload["regime"] == "strict_enterprise"


def test_cli_module_invocation_from_tmp(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, "-m", "org_brain_generator", "grid-status", "--regime", "minimal_local"],
        cwd=tmp_path,
        env={"PYTHONPATH": str(repo_root / "src")},
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["regime"] == "minimal_local"
