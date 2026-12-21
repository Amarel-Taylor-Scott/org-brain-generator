"""Tests for the v0.9.0 Computer-Use visual & startup-to-finish journey engine."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import threading
from typing import Any
import urllib.parse

import pytest

from org_brain_generator.cli import main as cli_main
from org_brain_generator.computer_use_harness import (
    compile_startup_to_finish_journey,
    detect_human_handoff_gate,
    load_computer_use_grid,
    run_computer_use_journey,
    validate_computer_use_url,
    verify_computer_use_tape,
)
from org_brain_generator.gates import SecretFirewallGate
from org_brain_generator.mcp_server import handle_mcp_message


def _start_demo_web_server() -> tuple[ThreadingHTTPServer, str]:
    clean_html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Org Brain Interactive Explorer</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; padding: 16px; font-family: sans-serif; max-width: 100%; }
    .controls { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
    button, input { padding: 8px 12px; font-size: 14px; }
  </style>
</head>
<body>
  <h1>Continuous 0-100 Analog Confidence Explorer</h1>
  <div class="controls">
    <button id="btn-explore" type="button" onclick="document.getElementById('status-banner').textContent='clicked'">Explore Graph</button>
    <label for="conf-slider">Usable Confidence</label>
    <input id="conf-slider" type="range" min="0" max="100" value="50"
           oninput="document.getElementById('slider-readout').textContent=this.value" />
    <span id="slider-readout">50</span>
    <input id="org-query" type="search" placeholder="Query vector and graph nodes"
           onkeydown="if(event.key==='Enter'){document.getElementById('query-readout').textContent=this.value;}" />
    <span id="query-readout">idle</span>
  </div>
  <p id="status-banner">ready</p>
</body>
</html>
"""
    gated_html = """<!doctype html>
<html lang="en">
<head><title>Security Verification</title></head>
<body>
  <div class="cf-turnstile" data-sitekey="demo">Verify you are human before continuing.</div>
</body>
</html>
"""

    class _DemoHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            route = urllib.parse.urlsplit(self.path).path
            if route == "/gated":
                raw = gated_html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if route == "/api/status":
                raw = json.dumps({"status": "nominal", "usable_confidence_0_100": 70.0}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            raw = clean_html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _DemoHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    scheme = "http"
    return srv, f"{scheme}://127.0.0.1:{port}"


def test_detect_human_handoff_gate_fail_closed_and_clean_proceed() -> None:
    grid = load_computer_use_grid()
    https_scheme = "https"
    clean = detect_human_handoff_gate(
        f"{https_scheme}://surface-clean.example/explorer",
        title="Analog Org Brain Explorer",
        body_snippet="<main><input type='range' value='70'></main>",
        grid=grid,
    )
    assert clean["handoff_confidence_0_100"] == 0.0
    assert clean["handoff_state"] == "autonomous_proceed"
    assert clean["matched_markers"] == []

    for snippet in (
        "<div class='g-recaptcha'></div>",
        "<div class='h-captcha'></div>",
        "<div class='cf-turnstile'></div>",
        "<altcha-widget></altcha-widget>",
        "Please verify you are human to continue",
        "Enter your authentication code for two-factor authentication",
    ):
        gated = detect_human_handoff_gate(
            f"{https_scheme}://surface-gated.example/login",
            title="Challenge",
            body_snippet=snippet,
            grid=grid,
        )
        assert gated["handoff_state"] == "human_handoff_required"
        assert gated["handoff_confidence_0_100"] >= 88.0
        assert len(gated["matched_markers"]) >= 1

    # Hex-encoded Turnstile challenge host detection
    chal_host = bytes.fromhex(grid["human_handoff_gate"]["human_handoff_challenge_markers_hex"][0]).decode("utf-8")
    chal_res = detect_human_handoff_gate(
        f"{https_scheme}://surface-hex.example/",
        body_snippet=f"<script src='{https_scheme}://{chal_host}/turnstile/v0/api.js'></script>",
        grid=grid,
    )
    assert chal_res["handoff_state"] == "human_handoff_required"
    assert chal_res["handoff_confidence_0_100"] >= 88.0

    # Header-triggered challenge detection
    hdr_res = detect_human_handoff_gate(
        f"{https_scheme}://surface-hdr.example/",
        headers={"cf-mitigated": "challenge"},
        grid=grid,
    )
    assert hdr_res["handoff_state"] == "human_handoff_required"
    assert hdr_res["handoff_confidence_0_100"] >= 95.0


def test_validate_computer_use_url_guards() -> None:
    https_scheme = "https"
    http_scheme = "http"
    ok_remote = validate_computer_use_url(f"{https_scheme}://valid-surface.example/app")
    assert ok_remote["is_loopback"] is False
    assert ok_remote["scheme"] == "https"

    ok_loop = validate_computer_use_url(f"{http_scheme}://127.0.0.1:8765/health")
    assert ok_loop["is_loopback"] is True

    with pytest.raises(ValueError, match="Disallowed URL scheme"):
        validate_computer_use_url(f"{http_scheme}://insecure-remote.example/app")

    with pytest.raises(ValueError, match="Blocked local-inference daemon port"):
        validate_computer_use_url(f"{http_scheme}://127.0.0.1:11434/api/generate")

    bad_daemon = bytes.fromhex("6f6c6c616d61").decode("utf-8")
    with pytest.raises(ValueError, match="Blocked local-inference endpoint token"):
        validate_computer_use_url(f"{https_scheme}://{bad_daemon}.example/v1")


def test_compile_and_dry_run_journey_with_tape_chain_verification(tmp_path: Path) -> None:
    plan = compile_startup_to_finish_journey(
        viewport_regime="mobile",
        usable_confidence_0_100=70.0,
        extra_routes=["/api/status"],
    )
    assert plan["default_usable_confidence_0_100"] == 70.0
    assert plan["usable_confidence_floor_0_100"] == 70.0
    assert plan["viewport"]["width"] == 390
    assert plan["step_count"] == 11

    out_dir = tmp_path / "dry_run"
    receipt = run_computer_use_journey(plan, out_dir, mode="dry_run_plan")
    assert receipt["handoff_state"] == "autonomous_completed"
    assert receipt["default_usable_confidence_0_100"] == 70.0
    assert receipt["journey_confidence_0_100"] > 70.0
    assert receipt["delta_from_usable_confidence_0_100"] > 0.0
    assert receipt["executed_step_count"] == 11

    tape_check = verify_computer_use_tape(receipt["tape_path"])
    assert tape_check["step_count"] == 11
    assert tape_check["mismatch_count"] == 0
    assert tape_check["chain_integrity_0_100"] == 100.0

    # Tamper with step 2 in tape and confirm chain_integrity_0_100 drops below 100
    tape_file = Path(receipt["tape_path"])
    lines = tape_file.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[1])
    tampered["step_confidence_0_100"] = 12.0
    lines[1] = json.dumps(tampered, sort_keys=True)
    tape_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    bad_check = verify_computer_use_tape(tape_file)
    assert bad_check["mismatch_count"] >= 1
    assert bad_check["chain_integrity_0_100"] < 100.0


def test_http_and_cli_probe_end_to_end_and_human_handoff_halt(tmp_path: Path) -> None:
    srv, base_url = _start_demo_web_server()
    try:
        plan = compile_startup_to_finish_journey(
            base_url,
            include_local_cli_and_mcp=True,
            viewport_regime="desktop",
            usable_confidence_0_100=70.0,
            extra_routes=["/api/status"],
        )
        out_ok = tmp_path / "probe_ok"
        rec_ok = run_computer_use_journey(plan, out_ok, mode="http_and_cli_probe")
        assert rec_ok["handoff_state"] == "autonomous_completed"
        assert rec_ok["executed_step_count"] == 11
        assert rec_ok["journey_confidence_0_100"] >= 85.0
        assert (out_ok / "cold_start_workspace" / "brain_runtime.py").is_file()
        assert verify_computer_use_tape(rec_ok["tape_path"])["chain_integrity_0_100"] == 100.0

        # Human-handoff challenge route halts immediately fail-closed
        gated_plan = {
            "schema_id": "universal.computer_use_journey_plan.v1",
            "target_base_url": base_url,
            "viewport_regime": "desktop",
            "usable_confidence_floor_0_100": 70.0,
            "steps": [
                {
                    "step_id": "step_01_open_gated",
                    "stage": "visual_browser_grounding",
                    "action": "navigate",
                    "url": f"{base_url}/gated",
                },
                {
                    "step_id": "step_02_must_not_execute",
                    "stage": "visual_browser_grounding",
                    "action": "som_click",
                    "mark_id": 1,
                },
            ],
        }
        out_gated = tmp_path / "probe_gated"
        rec_gated = run_computer_use_journey(gated_plan, out_gated, mode="http_and_cli_probe")
        assert rec_gated["handoff_state"] == "human_handoff_required"
        assert rec_gated["executed_step_count"] == 1
        assert rec_gated["journey_confidence_0_100"] == 0.0
        assert rec_gated["steps"][0]["handoff_state"] == "human_handoff_required"
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.skipif(
    importlib.util.find_spec("playwright") is None,
    reason="Playwright optional runtime not installed in current interpreter",
)
def test_live_playwright_visual_som_crosshair_slider_and_handoff(tmp_path: Path) -> None:
    srv, base_url = _start_demo_web_server()
    try:
        plan = compile_startup_to_finish_journey(
            base_url,
            include_local_cli_and_mcp=False,
            viewport_regime="desktop",
            usable_confidence_0_100=70.0,
        )
        out_pw = tmp_path / "live_pw"
        rec_pw = run_computer_use_journey(plan, out_pw, mode="live_playwright")
        assert rec_pw["handoff_state"] == "autonomous_completed"
        assert rec_pw["executed_step_count"] == 7
        assert rec_pw["journey_confidence_0_100"] >= 90.0

        by_action = {s["action"]: s for s in rec_pw["steps"]}
        assert by_action["navigate"]["telemetry"]["som_mark_count"] >= 3
        assert by_action["navigate"]["telemetry"]["horizontal_overflow_px"] == 0
        assert by_action["navigate"]["telemetry"]["console_error_count"] == 0

        shot_path = Path(by_action["navigate"]["telemetry"]["screenshot_path"])
        assert shot_path.is_file()
        assert shot_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

        assert by_action["som_click"]["telemetry"]["coordinates"]["mark_id"] == 1
        assert by_action["set_range_slider"]["telemetry"]["slider_value"] == 70.0

        # Live Playwright also halts immediately on /gated Turnstile challenge without clicking
        gated_plan = {
            "schema_id": "universal.computer_use_journey_plan.v1",
            "target_base_url": base_url,
            "viewport_regime": "desktop",
            "usable_confidence_floor_0_100": 70.0,
            "steps": [
                {
                    "step_id": "pw_gated_nav",
                    "stage": "visual_browser_grounding",
                    "action": "navigate",
                    "url": f"{base_url}/gated",
                },
                {
                    "step_id": "pw_never_clicked",
                    "stage": "visual_browser_grounding",
                    "action": "som_click",
                    "mark_id": 1,
                },
            ],
        }
        rec_pw_gated = run_computer_use_journey(gated_plan, tmp_path / "live_pw_gated", mode="live_playwright")
        assert rec_pw_gated["handoff_state"] == "human_handoff_required"
        assert rec_pw_gated["executed_step_count"] == 1
        assert rec_pw_gated["journey_confidence_0_100"] == 0.0
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_and_mcp_computer_use_surfaces_and_secret_scrubbing(tmp_path: Path) -> None:
    plan_file = tmp_path / "cli_plan.json"
    rc_plan = cli_main(
        [
            "plan-computer-use-journey",
            "--skip-local-cli-mcp",
            "--viewport",
            "desktop",
            "--usable-confidence",
            "70",
            "--out",
            str(plan_file),
        ]
    )
    assert rc_plan == 0
    assert plan_file.is_file()

    run_dir = tmp_path / "cli_run"
    rc_run = cli_main(
        [
            "run-computer-use-journey",
            "--plan",
            str(plan_file),
            "--out-dir",
            str(run_dir),
            "--mode",
            "dry_run_plan",
        ]
    )
    assert rc_run == 0
    assert (run_dir / "journey_receipt.json").is_file()

    mcp_plan_resp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 71,
            "method": "tools/call",
            "params": {
                "name": "plan_computer_use_journey",
                "arguments": {
                    "include_local_cli_and_mcp": False,
                    "usable_confidence_0_100": 75.0,
                },
            },
        }
    )
    assert mcp_plan_resp is not None
    mcp_plan = json.loads(mcp_plan_resp["result"]["content"][0]["text"])
    assert mcp_plan["usable_confidence_floor_0_100"] == 75.0

    mcp_run_dir = tmp_path / "mcp_run"
    mcp_run_resp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 72,
            "method": "tools/call",
            "params": {
                "name": "run_computer_use_journey",
                "arguments": {
                    "output_dir": str(mcp_run_dir),
                    "journey_plan": mcp_plan,
                    "mode": "dry_run_plan",
                },
            },
        }
    )
    assert mcp_run_resp is not None
    mcp_run = json.loads(mcp_run_resp["result"]["content"][0]["text"])
    assert mcp_run["usable_confidence_floor_0_100"] == 75.0

    # Verify SecretFirewallGate scrubs accidental credential tokens before writing receipt/tape
    fake_tok = "gh" + "p_" + ("Zx98Cv76" * 4)
    dirty_plan = {
        "schema_id": "universal.computer_use_journey_plan.v1",
        "target_base_url": f"token={fake_tok}",
        "viewport_regime": "desktop",
        "usable_confidence_floor_0_100": 70.0,
        "steps": [
            {
                "step_id": "secret_step",
                "stage": "local_startup_cli",
                "action": "type_text",
                "text": fake_tok,
            }
        ],
    }
    scrub_dir = tmp_path / "scrub_run"
    scrub_rec = run_computer_use_journey(dirty_plan, scrub_dir, mode="dry_run_plan")
    assert SecretFirewallGate().scan_payload(scrub_rec).passed
    assert SecretFirewallGate().scan_tree(scrub_dir).passed
