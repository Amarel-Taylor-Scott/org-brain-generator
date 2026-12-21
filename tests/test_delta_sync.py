"""Tests for multi-workspace incremental delta-pack export, apply, and RFC 8785 JCS chain verification."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from org_brain_generator.cli import main as cli_main
from org_brain_generator.delta_sync import (
    apply_delta_pack,
    canonical_jcs_json,
    compute_jcs_sha256,
    diff_workspace_snapshots,
    load_delta_sync_grid,
    verify_delta_chain,
)


def _sample_snapshots() -> tuple[dict, dict, dict]:
    snap_v1 = {
        "workspaces": {
            "ws_alpha": [
                {
                    "record_id": "rec_01",
                    "title": "Latency SLO",
                    "confidence_0_100": 85.0,
                    "contention_0_100": 10.0,
                },
                {
                    "record_id": "rec_02",
                    "title": "Deprecated Handshake Note",
                    "confidence_0_100": 60.0,
                },
            ],
            "ws_beta": {
                "rec_b1": {
                    "record_id": "rec_b1",
                    "title": "Incident Escalation Contact",
                    "confidence_0_100": 92.0,
                }
            },
        }
    }
    snap_v2 = {
        "workspaces": {
            "ws_alpha": [
                {
                    "record_id": "rec_01",
                    "title": "Latency SLO",
                    "confidence_0_100": 55.0,
                    "contention_0_100": 42.0,
                },
                {
                    "record_id": "rec_03",
                    "title": "Canary Rollback Gate",
                    "confidence_0_100": 88.0,
                },
            ],
            "ws_beta": {
                "rec_b1": {
                    "record_id": "rec_b1",
                    "title": "Incident Escalation Contact",
                    "confidence_0_100": 92.0,
                }
            },
            "ws_gamma": [
                {
                    "record_id": "rec_g1",
                    "title": "Edge Cache Warmup",
                    "confidence_0_100": 77.0,
                }
            ],
        }
    }
    snap_v3 = copy.deepcopy(snap_v2)
    snap_v3["workspaces"]["ws_gamma"].append(
        {
            "record_id": "rec_g2",
            "title": "Multi-Region Failover Check",
            "confidence_0_100": 91.0,
        }
    )
    return snap_v1, snap_v2, snap_v3


def test_jcs_canonicalization_is_key_order_independent() -> None:
    obj_a = {"z": 1, "a": {"y": 2.0, "x": "hello"}}
    obj_b = {"a": {"x": "hello", "y": 2}, "z": 1.0}
    assert canonical_jcs_json(obj_a) == canonical_jcs_json(obj_b)
    assert compute_jcs_sha256(obj_a) == compute_jcs_sha256(obj_b)
    with pytest.raises(ValueError, match="Non-finite float"):
        canonical_jcs_json({"bad": float("nan")})


def test_diff_apply_and_chain_verification_roundtrip() -> None:
    grid = load_delta_sync_grid()
    assert grid["schema_id"] == "universal.delta_sync_grid.v1"

    snap_v1, snap_v2, snap_v3 = _sample_snapshots()
    pack_1 = diff_workspace_snapshots(snap_v1, snap_v2, pack_id="pack_001")
    assert pack_1["ok"] is True
    assert pack_1["canonicalization"] == "RFC-8785-JCS"
    assert pack_1["summary"]["added_count"] == 2
    assert pack_1["summary"]["updated_count"] == 1
    assert pack_1["summary"]["removed_count"] == 1
    assert pack_1["summary"]["unchanged_count"] == 1
    assert pack_1["summary"]["drift_alert_count"] == 1
    upd = pack_1["operations"]["updated"][0]
    assert upd["record_id"] == "rec_01"
    assert upd["drift_alert"] is True
    assert upd["analog_drift_0_100"]["confidence_0_100"]["delta"] == -30.0
    assert upd["analog_drift_0_100"]["contention_0_100"]["delta"] == 32.0

    applied_1 = apply_delta_pack(snap_v1, pack_1)
    assert applied_1["ok"] is True
    assert applied_1["target_jcs_sha256"] == pack_1["target_jcs_sha256"]

    pack_2 = diff_workspace_snapshots(
        applied_1["snapshot"],
        snap_v3,
        prev_chain_hash=pack_1["chain_sha256"],
        pack_id="pack_002",
    )
    assert pack_2["summary"]["added_count"] == 1
    assert pack_2["summary"]["updated_count"] == 0
    assert pack_2["summary"]["removed_count"] == 0

    applied_2 = apply_delta_pack(applied_1["snapshot"], pack_2)
    assert applied_2["ok"] is True
    assert applied_2["target_jcs_sha256"] == pack_2["target_jcs_sha256"]

    chain = verify_delta_chain([pack_1, pack_2])
    assert chain["ok"] is True
    assert chain["pack_count"] == 2
    assert chain["verified_links"] == 2
    assert chain["head_chain_sha256"] == pack_2["chain_sha256"]
    assert chain["initial_base_jcs_sha256"] == pack_1["base_jcs_sha256"]
    assert chain["final_target_jcs_sha256"] == pack_2["target_jcs_sha256"]


def test_tamper_detection_and_broken_chain_fail_closed() -> None:
    snap_v1, snap_v2, snap_v3 = _sample_snapshots()
    pack_1 = diff_workspace_snapshots(snap_v1, snap_v2)
    pack_2 = diff_workspace_snapshots(snap_v2, snap_v3, prev_chain_hash=pack_1["chain_sha256"])

    tampered = copy.deepcopy(pack_1)
    tampered["operations"]["added"][0]["record"]["title"] = "Tampered Title"
    with pytest.raises(ValueError, match="JCS SHA-256 verification failed"):
        apply_delta_pack(snap_v1, tampered)

    broken_chain = verify_delta_chain([tampered, pack_2])
    assert broken_chain["ok"] is False
    assert broken_chain["errors"]

    disjoint_pack = diff_workspace_snapshots(snap_v1, snap_v3, prev_chain_hash=pack_1["chain_sha256"])
    disjoint_check = verify_delta_chain([pack_1, disjoint_pack])
    assert disjoint_check["ok"] is False
    assert any("Snapshot discontinuity" in err for item in disjoint_check["errors"] for err in item["errors"])


def test_secret_firewall_blocks_delta_export() -> None:
    fake_secret = "gh" + "p_" + ("Ab12Cd34" * 4)
    base = {"records": [{"record_id": "r1", "workspace_id": "ws_sec", "body": "clean"}]}
    target = {"records": [{"record_id": "r1", "workspace_id": "ws_sec", "body": f"leak {fake_secret}"}]}
    with pytest.raises(ValueError, match="Secret firewall blocked delta pack export"):
        diff_workspace_snapshots(base, target)


def test_cli_diff_snapshots_export_apply_and_verify_chain(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    snap_v1, snap_v2, snap_v3 = _sample_snapshots()
    f_v1 = tmp_path / "v1.json"
    f_v2 = tmp_path / "v2.json"
    f_v3 = tmp_path / "v3.json"
    f_p1 = tmp_path / "pack1.json"
    f_p2 = tmp_path / "pack2.json"
    f_applied = tmp_path / "applied_v2.json"

    f_v1.write_text(json.dumps(snap_v1), encoding="utf-8")
    f_v2.write_text(json.dumps(snap_v2), encoding="utf-8")
    f_v3.write_text(json.dumps(snap_v3), encoding="utf-8")

    rc1 = cli_main(["diff-snapshots", "--base", str(f_v1), "--target", str(f_v2), "--out", str(f_p1)])
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["ok"] is True

    rc_apply = cli_main(
        ["diff-snapshots", "--base", str(f_v1), "--apply-delta", str(f_p1), "--out", str(f_applied)]
    )
    assert rc_apply == 0
    applied_payload = json.loads(capsys.readouterr().out)
    assert applied_payload["target_jcs_sha256"] == out1["target_jcs_sha256"]

    rc2 = cli_main(
        [
            "diff-snapshots",
            "--base",
            str(f_v2),
            "--target",
            str(f_v3),
            "--prev-chain-hash",
            out1["chain_sha256"],
            "--out",
            str(f_p2),
        ]
    )
    assert rc2 == 0
    _ = json.loads(capsys.readouterr().out)

    rc_chain = cli_main(["diff-snapshots", "--verify-chain", str(f_p1), str(f_p2)])
    assert rc_chain == 0
    chain_out = json.loads(capsys.readouterr().out)
    assert chain_out["ok"] is True
    assert chain_out["verified_links"] == 2
