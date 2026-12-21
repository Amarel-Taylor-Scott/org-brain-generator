"""Tests for bidirectional Markdown/Obsidian vault exporter and importer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from org_brain_generator.cli import main as cli_main
from org_brain_generator.obsidian_vault import (
    clamp_analog_axis,
    export_obsidian_vault,
    import_obsidian_vault,
    load_obsidian_vault_grid,
    parse_vault_note_markdown,
    render_vault_note_markdown,
)


def _sample_records() -> list[dict[str, object]]:
    return [
        {
            "record_id": "sig_pricing_floor",
            "title": "Service Floor Margin Signal",
            "namespace": "ops_finance",
            "confidence_0_100": 88.5,
            "strength_0_100": 92.0,
            "freshness_0_100": 95.0,
            "authority_0_100": 84.0,
            "contention_0_100": 18.0,
            "source_refs": ["doc_q4_sop", "memo_cfo_2026"],
            "tags": ["finance", "pricing"],
            "links": ["sig_dispatch_sla"],
            "updated_at_utc": "2026-12-21T03:00:00Z",
            "body": "Maintain minimum margin floor across seasonal quotes.",
        },
        {
            "record_id": "sig_dispatch_sla",
            "title": "Emergency Dispatch SLA Window",
            "namespace": "ops_field",
            "confidence_0_100": 140.0,
            "strength_0_100": -12.0,
            "freshness_0_100": 76.25,
            "authority_0_100": 91.0,
            "contention_0_100": 42.5,
            "source_refs": ["ops_log_11"],
            "tags": ["dispatch", "sla"],
            "links": ["sig_pricing_floor"],
            "updated_at_utc": "2026-12-21T03:05:00Z",
            "body": "Dispatch response window tracked continuously with escalation notes.",
        },
    ]


def test_markdown_frontmatter_roundtrip_and_analog_clamping() -> None:
    grid = load_obsidian_vault_grid()
    assert grid["schema_id"] == "universal.obsidian_vault_grid.v1"
    assert clamp_analog_axis(150.0, grid) == 100.0
    assert clamp_analog_axis(-5.0, grid) == 0.0
    assert clamp_analog_axis(None, grid) == 50.0

    rec = _sample_records()[1]
    md = render_vault_note_markdown(rec, grid)
    assert "confidence_0_100: 100.0" in md
    assert "strength_0_100: 0.0" in md
    assert "[[sig_pricing_floor]]" in md

    parsed = parse_vault_note_markdown(md, grid)
    assert parsed["record_id"] == "sig_dispatch_sla"
    assert parsed["confidence_0_100"] == 100.0
    assert parsed["strength_0_100"] == 0.0
    assert parsed["freshness_0_100"] == 76.25
    assert parsed["authority_0_100"] == 91.0
    assert parsed["contention_0_100"] == 42.5
    assert parsed["links"] == ["sig_pricing_floor"]
    assert parsed["tags"] == ["dispatch", "sla"]


def test_vault_export_import_tamper_detection_and_secret_block(tmp_path: Path) -> None:
    vault_dir = tmp_path / "obsidian_vault"
    export_rec = export_obsidian_vault(_sample_records(), vault_dir, vault_title="Ops Analog Vault")
    assert export_rec["ok"] is True
    assert export_rec["note_count"] == 2
    assert (vault_dir / "INDEX.md").is_file()
    assert (vault_dir / "VAULT_RECEIPT.json").is_file()

    imported = import_obsidian_vault(vault_dir, verify_receipt=True)
    assert imported["ok"] is True
    assert imported["verified_receipt"] is True
    assert imported["record_count"] == 2
    assert imported["edge_count"] == 2
    assert imported["tamper_errors"] == []

    # Mutate a note after export -> receipt verifier fails closed
    note_path = vault_dir / "notes" / "sig_pricing_floor.md"
    note_path.write_text(note_path.read_text(encoding="utf-8") + "\nTampered line\n", encoding="utf-8")
    tampered = import_obsidian_vault(vault_dir, verify_receipt=True)
    assert tampered["ok"] is False
    assert tampered["verified_receipt"] is False
    assert "sha256_mismatch:notes/sig_pricing_floor.md" in tampered["tamper_errors"]

    # Secret firewall rejects tokens on export
    secret_tok = "gh" + "p_" + ("Ab12Cd34" * 4)
    with pytest.raises(ValueError, match="SecretFirewallGate"):
        export_obsidian_vault(
            [{"record_id": "bad_rec", "title": "Leak", "body": f"token={secret_tok}"}],
            tmp_path / "blocked_vault",
        )


def test_cli_export_and_import_vault(tmp_path: Path, capsys) -> None:
    records_file = tmp_path / "records.json"
    records_file.write_text(json.dumps(_sample_records()), encoding="utf-8")
    vault_dir = tmp_path / "cli_vault"

    rc_exp = cli_main(
        [
            "export-vault",
            "--records-json",
            str(records_file),
            "--out-dir",
            str(vault_dir),
            "--title",
            "CLI Test Vault",
        ]
    )
    assert rc_exp == 0
    exp_out = json.loads(capsys.readouterr().out)
    assert exp_out["ok"] is True
    assert exp_out["note_count"] == 2

    rc_imp = cli_main(["import-vault", str(vault_dir)])
    assert rc_imp == 0
    imp_out = json.loads(capsys.readouterr().out)
    assert imp_out["ok"] is True
    assert imp_out["verified_receipt"] is True
    assert imp_out["record_count"] == 2
    assert imp_out["edge_count"] == 2
