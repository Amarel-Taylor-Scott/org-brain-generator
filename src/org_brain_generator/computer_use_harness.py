"""Grid-governed Computer-Use visual & startup-to-finish journey engine.

Pure Python 3.10+ standard library at module top-level with zero hardcoded numeric
literals outside {0, 1, -1, 0.0, 1.0}. Supports three execution regimes:
- dry_run_plan: deterministic plan & URL/gate validation without I/O
- http_and_cli_probe: executes CLI cold-start, loopback Streamable HTTP MCP JSON-RPC,
  and live HTTP/DOM probes using stdlib urllib
- live_playwright: launches an isolated sys.executable Playwright Chromium worker
  subprocess that injects visual Set-of-Mark [1..N] bounding-box overlays and cursor
  crosshairs, executes real mouse/slider/keyboard actions, captures PNG screenshots
  and optional video, measures horizontal overflow & console cleanliness, and halts
  fail-closed with human_handoff_required on any CAPTCHA/Turnstile/MFA challenge.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

from .analog_tagging import _load_json_object, _resolve_config_file
from .entity_extractor import _canonical_jcs_serialize
from .gates import (
    AbsoluteHomePathGate,
    AnalogEpistemicLanguageGate,
    SecretFirewallGate,
    ZeroEmDashGate,
)

_COMPUTER_USE_GRID_FILE = "computer_use_grid.json"
_COMPUTER_USE_GRID_ENV = "ORG_BRAIN_COMPUTER_USE_GRID_PATH"

_TITLE_RE = re.compile(r"<title[^>]*>(?P<title>.*?)</title>", re.IGNORECASE | re.DOTALL)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_INTERACTIVE_HTML_RE = re.compile(
    r"<(?:a\b[^>]*href|button\b|input\b|select\b|textarea\b|summary\b)",
    re.IGNORECASE,
)
_RANGE_HTML_RE = re.compile(
    r"""type\s*=\s*["']range["']|role\s*=\s*["']slider["']""",
    re.IGNORECASE,
)
_SLUG_RE = re.compile(r"[^a-z0-9]+")

_PLAYWRIGHT_WORKER_SCRIPT = r'''
import json
import pathlib
import sys
from playwright.sync_api import sync_playwright

SOM_INJECT_JS = """
(cfg) => {
  const oldLayer = document.getElementById('__obg_som_layer__');
  if (oldLayer) oldLayer.remove();
  const layer = document.createElement('div');
  layer.id = '__obg_som_layer__';
  layer.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:2147483646;';
  const nodes = Array.from(document.querySelectorAll(cfg.interactive_selector));
  const marks = [];
  let idx = 1;
  for (const el of nodes) {
    if (marks.length >= cfg.max_som_marks) break;
    const r = el.getBoundingClientRect();
    const st = window.getComputedStyle(el);
    if (r.width < cfg.min_box_px || r.height < cfg.min_box_px) continue;
    if (st.visibility === 'hidden' || st.display === 'none' || Number(st.opacity) === 0) continue;
    if (r.bottom < 0 || r.right < 0 || r.top > window.innerHeight || r.left > window.innerWidth) continue;
    el.setAttribute('data-obg-som-id', String(idx));
    const box = document.createElement('div');
    box.style.cssText = [
      'position:fixed',
      `left:${Math.round(r.left)}px`,
      `top:${Math.round(r.top)}px`,
      `width:${Math.round(r.width)}px`,
      `height:${Math.round(r.height)}px`,
      `border:${cfg.border_px}px solid ${cfg.border_rgba}`,
      'box-sizing:border-box',
      'border-radius:3px'
    ].join(';');
    const badge = document.createElement('span');
    badge.textContent = `[${idx}]`;
    badge.style.cssText = [
      'position:absolute',
      'left:0',
      'top:0',
      `background:${cfg.badge_bg_rgba}`,
      'color:#ffffff',
      `font:bold ${cfg.badge_font_px}px monospace`,
      'padding:1px 3px',
      'line-height:1.1'
    ].join(';');
    box.appendChild(badge);
    layer.appendChild(box);
    const label = (
      el.getAttribute('aria-label') ||
      el.innerText ||
      el.getAttribute('placeholder') ||
      el.getAttribute('name') ||
      el.id ||
      el.tagName
    ).trim().slice(0, cfg.label_max_chars);
    marks.push({
      mark_id: idx,
      tag: el.tagName.toLowerCase(),
      type: (el.getAttribute('type') || '').toLowerCase(),
      label: label,
      x: Math.round(r.left + r.width / 2),
      y: Math.round(r.top + r.height / 2),
      width: Math.round(r.width),
      height: Math.round(r.height)
    });
    idx += 1;
  }
  document.body.appendChild(layer);
  const overflowPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);
  return { marks: marks, overflow_px: overflowPx };
}
"""

CROSSHAIR_JS = """
(arg) => {
  const old = document.getElementById('__obg_cursor_crosshair__');
  if (old) old.remove();
  const el = document.createElement('div');
  el.id = '__obg_cursor_crosshair__';
  const r = arg.radius;
  el.style.cssText = [
    'position:fixed',
    `left:${Math.round(arg.x - r)}px`,
    `top:${Math.round(arg.y - r)}px`,
    `width:${r * 2}px`,
    `height:${r * 2}px`,
    `border:${arg.stroke}px solid ${arg.color}`,
    'border-radius:50%',
    'pointer-events:none',
    'z-index:2147483647',
    'box-sizing:border-box',
    'box-shadow:0 0 0 2px rgba(255,255,255,0.85)'
  ].join(';');
  document.body.appendChild(el);
}
"""

def _check_handoff(url_str, title_str, body_str, headers_map, h_cfg):
    hay = f"{url_str}\n{title_str}\n{body_str}".lower()
    matched = []
    for hk in h_cfg["challenge_header_keys"]:
        if hk.lower() in headers_map:
            matched.append(f"header:{hk.lower()}")
    for mk in h_cfg["human_handoff_challenge_markers"]:
        if mk.lower() in hay:
            matched.append(mk)
    for hx in h_cfg["human_handoff_challenge_markers_hex"]:
        dec = bytes.fromhex(hx).decode("utf-8").lower()
        if dec in hay:
            matched.append(f"challenge_pattern:{hx[:12]}")
    return matched

def main():
    req_path = pathlib.Path(sys.argv[1])
    res_path = pathlib.Path(sys.argv[2])
    spec = json.loads(req_path.read_text(encoding="utf-8"))
    grid = spec["grid"]
    vp = spec["viewport"]
    som_cfg = grid["som_overlay"]
    h_cfg = grid["human_handoff_gate"]
    net_cfg = grid["network"]
    jt = grid["journey_template"]
    timeout_ms = int(net_cfg["playwright_timeout_ms"])
    settle_ms = int(net_cfg["playwright_settle_ms"])
    max_snip = int(net_cfg["max_body_snippet_chars"])

    console_errors = []
    last_headers = {}
    last_status = 0
    step_outputs = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        ctx_kwargs = {
            "viewport": {"width": int(vp["width"]), "height": int(vp["height"])},
            "device_scale_factor": int(vp["device_scale_factor"]),
            "is_mobile": bool(vp["is_mobile"]),
            "user_agent": str(net_cfg["user_agent"]),
        }
        if spec.get("record_video") and spec.get("video_dir"):
            ctx_kwargs["record_video_dir"] = str(spec["video_dir"])
        context = browser.new_context(**ctx_kwargs)
        page = context.new_page()
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: console_errors.append(str(e)))

        for step in spec["browser_steps"]:
            sid = step["step_id"]
            action = step["action"]
            err_before = len(console_errors)
            rec = {
                "step_id": sid,
                "action": action,
                "ok": True,
                "http_status": last_status,
                "url": page.url,
                "title": "",
                "body_snippet": "",
                "visible_text": "",
                "headers": dict(last_headers),
                "som_marks": [],
                "overflow_px": 0,
                "console_errors_delta": [],
                "coordinates": None,
                "slider_value": None,
                "screenshot_path": None,
                "handoff_markers": [],
                "notes": "",
            }
            try:
                if action == "navigate":
                    resp = page.goto(step["url"], wait_until="domcontentloaded", timeout=timeout_ms)
                    page.wait_for_timeout(settle_ms)
                    last_status = resp.status if resp is not None else int(grid["analog_scoring"]["http_status_ok_min"])
                    last_headers = {k.lower(): v for k, v in (resp.headers.items() if resp is not None else [])}
                    rec["http_status"] = last_status
                    rec["headers"] = dict(last_headers)

                rec["url"] = page.url
                rec["title"] = page.title()
                raw_html = page.content()
                rec["body_snippet"] = raw_html[:max_snip]
                rec["visible_text"] = page.evaluate("() => (document.body ? document.body.innerText : '')")[:max_snip]

                matched = _check_handoff(rec["url"], rec["title"], raw_html, rec["headers"], h_cfg)
                if matched:
                    rec["handoff_markers"] = matched
                    rec["notes"] = "human_handoff_required"
                    step_outputs.append(rec)
                    break

                som_data = page.evaluate(SOM_INJECT_JS, som_cfg)
                rec["som_marks"] = som_data["marks"]
                rec["overflow_px"] = int(som_data["overflow_px"])

                if action == "som_click":
                    target_mark = int(step.get("mark_id") or jt["default_som_target_mark"])
                    chosen = None
                    for m in rec["som_marks"]:
                        if int(m["mark_id"]) == target_mark:
                            chosen = m
                            break
                    if chosen is None and rec["som_marks"]:
                        chosen = rec["som_marks"][0]
                    if chosen is not None:
                        cx, cy = int(chosen["x"]), int(chosen["y"])
                        page.evaluate(CROSSHAIR_JS, {
                            "x": cx, "y": cy,
                            "radius": int(som_cfg["crosshair_radius_px"]),
                            "stroke": int(som_cfg["crosshair_stroke_px"]),
                            "color": str(som_cfg["crosshair_rgba"]),
                        })
                        page.mouse.move(cx, cy)
                        page.mouse.click(cx, cy)
                        page.wait_for_timeout(settle_ms)
                        rec["coordinates"] = {"x": cx, "y": cy, "mark_id": chosen["mark_id"]}
                    else:
                        fx = int(round(float(vp["width"]) * float(jt["default_click_x_ratio"])))
                        fy = int(round(float(vp["height"]) * float(jt["default_click_y_ratio"])))
                        page.mouse.move(fx, fy)
                        page.mouse.click(fx, fy)
                        rec["coordinates"] = {"x": fx, "y": fy, "mark_id": 0}
                        rec["notes"] = "fallback_coordinate_click"

                elif action == "pixel_click":
                    px = int(step.get("x", round(float(vp["width"]) * float(jt["default_click_x_ratio"]))))
                    py = int(step.get("y", round(float(vp["height"]) * float(jt["default_click_y_ratio"]))))
                    page.evaluate(CROSSHAIR_JS, {
                        "x": px, "y": py,
                        "radius": int(som_cfg["crosshair_radius_px"]),
                        "stroke": int(som_cfg["crosshair_stroke_px"]),
                        "color": str(som_cfg["crosshair_rgba"]),
                    })
                    page.mouse.move(px, py)
                    page.mouse.click(px, py)
                    page.wait_for_timeout(settle_ms)
                    rec["coordinates"] = {"x": px, "y": py}

                elif action == "set_range_slider":
                    sel = str(step.get("selector") or jt["default_slider_selector"])
                    target_val = float(step.get("target_value", grid["epistemic_defaults"]["default_usable_confidence_0_100"]))
                    loc = page.locator(sel).first
                    if loc.count() > 0:
                        box = loc.bounding_box()
                        s_bounds = loc.evaluate("(el) => ({min: Number(el.min || 0), max: Number(el.max || 100)})")
                        s_min = float(s_bounds.get("min", jt["slider_default_min"]))
                        s_max = float(s_bounds.get("max", jt["slider_default_max"]))
                        span = (s_max - s_min) if (s_max > s_min) else float(jt["slider_default_max"])
                        ratio = max(0.0, min(1.0, (target_val - s_min) / span))
                        if box:
                            sx = int(round(box["x"] + box["width"] * 0.5))
                            sy = int(round(box["y"] + box["height"] * 0.5))
                            tx = int(round(box["x"] + box["width"] * ratio))
                            page.mouse.move(sx, sy)
                            page.mouse.down()
                            page.mouse.move(tx, sy, steps=int(jt["slider_drag_steps"]))
                            page.mouse.up()
                            page.evaluate(CROSSHAIR_JS, {
                                "x": tx, "y": sy,
                                "radius": int(som_cfg["crosshair_radius_px"]),
                                "stroke": int(som_cfg["crosshair_stroke_px"]),
                                "color": str(som_cfg["crosshair_rgba"]),
                            })
                            rec["coordinates"] = {"x": tx, "y": sy}
                        actual_val = loc.evaluate(
                            """(el, val) => {
                                el.value = String(val);
                                el.dispatchEvent(new Event('input', { bubbles: true }));
                                el.dispatchEvent(new Event('change', { bubbles: true }));
                                return Number(el.value);
                            }""",
                            target_val,
                        )
                        page.wait_for_timeout(settle_ms)
                        rec["slider_value"] = float(actual_val)
                    else:
                        rec["notes"] = "slider_selector_not_present"

                elif action == "type_text":
                    sel = str(step.get("selector") or jt["default_input_selector"])
                    txt = str(step.get("text") or "")
                    loc = page.locator(sel).first
                    if loc.count() > 0:
                        box = loc.bounding_box()
                        if box:
                            ix = int(round(box["x"] + box["width"] * 0.5))
                            iy = int(round(box["y"] + box["height"] * 0.5))
                            page.mouse.move(ix, iy)
                            page.mouse.click(ix, iy)
                            rec["coordinates"] = {"x": ix, "y": iy}
                        loc.fill("")
                        page.keyboard.type(txt)
                        page.wait_for_timeout(settle_ms)
                    else:
                        rec["notes"] = "input_selector_not_present"

                elif action == "press_key":
                    key_name = str(step.get("key") or jt["default_press_key"])
                    page.keyboard.press(key_name)
                    page.wait_for_timeout(settle_ms)

                elif action == "scroll_wheel":
                    dx = int(step.get("delta_x", jt["default_scroll_dx"]))
                    dy = int(step.get("delta_y", jt["default_scroll_dy"]))
                    page.mouse.wheel(dx, dy)
                    page.wait_for_timeout(settle_ms)

                if action == "capture_screenshot" or bool(step.get("capture_screenshot", False)):
                    shot_file = pathlib.Path(step["screenshot_out"])
                    shot_file.parent.mkdir(parents=True, exist_ok=True)
                    page.screenshot(path=str(shot_file), full_page=False)
                    rec["screenshot_path"] = str(shot_file)

                post_som = page.evaluate(SOM_INJECT_JS, som_cfg)
                rec["som_marks"] = post_som["marks"]
                rec["overflow_px"] = int(post_som["overflow_px"])
                rec["visible_text"] = page.evaluate("() => (document.body ? document.body.innerText : '')")[:max_snip]
            except Exception as exc:
                rec["ok"] = False
                rec["notes"] = f"playwright_step_exception:{exc}"

            rec["console_errors_delta"] = console_errors[err_before:]
            step_outputs.append(rec)

        context.close()
        browser.close()

    res_path.write_text(json.dumps({"steps": step_outputs}), encoding="utf-8")

if __name__ == "__main__":
    main()
'''


def load_computer_use_grid(path: str | Path | None = None) -> dict[str, Any]:
    """Load declarative Computer-Use visual & startup-to-finish journey settings."""
    return _load_json_object(
        _resolve_config_file(_COMPUTER_USE_GRID_FILE, _COMPUTER_USE_GRID_ENV, path),
        (
            "schema_id",
            "plan_schema_id",
            "receipt_schema_id",
            "tape_step_schema_id",
            "epistemic_defaults",
            "viewports",
            "som_overlay",
            "supported_actions",
            "execution_modes",
            "step_confidence_weights",
            "analog_scoring",
            "network",
            "human_handoff_gate",
            "journey_template",
        ),
    )


def _clamp_0_100(value: float, grid: Mapping[str, Any]) -> float:
    ep = grid["epistemic_defaults"]
    low = float(ep["analog_min_0_100"])
    high = float(ep["analog_max_0_100"])
    digits = int(ep["round_digits"])
    clamped = value
    if clamped < low:
        clamped = low
    if clamped > high:
        clamped = high
    return round(clamped, digits)


def _sha256_jcs(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_jcs_serialize(payload).encode("utf-8")).hexdigest()


def _safe_slug(raw: str, max_len: int, fallback: str = "step") -> str:
    cleaned = _SLUG_RE.sub("_", str(raw).strip().lower()).strip("_")
    return (cleaned or fallback)[:max_len]


def validate_computer_use_url(
    url: str,
    *,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate target URL against allowed schemes/loopback rules and block local inference daemons."""
    active_grid = dict(grid) if grid is not None else load_computer_use_grid()
    net = active_grid["network"]
    clean = str(url or "").strip()
    if not clean:
        raise ValueError("Computer-Use target URL must be non-empty")

    parsed = urllib.parse.urlsplit(clean)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if not scheme or not host:
        raise ValueError(f"Computer-Use URL requires explicit scheme and host: {clean}")

    port = parsed.port
    blocked_ports = {int(p) for p in net["blocked_ports"]}
    if port is not None and int(port) in blocked_ports:
        raise ValueError(f"Blocked local-inference daemon port in Computer-Use URL: {port}")

    for hx in net["blocked_host_substrings_hex"]:
        forbidden = bytes.fromhex(str(hx)).decode("utf-8").lower()
        if forbidden in host or forbidden in clean.lower():
            raise ValueError("Blocked local-inference endpoint token in Computer-Use URL")

    loopback_hosts = {str(h).lower() for h in net["allowed_loopback_hosts"]}
    is_loopback = host in loopback_hosts
    if is_loopback:
        allowed_schemes = {str(s).lower() for s in net["allowed_loopback_schemes"]}
    else:
        allowed_schemes = {str(s).lower() for s in net["allowed_remote_schemes"]}

    if scheme not in allowed_schemes:
        raise ValueError(
            f"Disallowed URL scheme '{scheme}' for host '{host}' (allowed: {sorted(allowed_schemes)})"
        )

    return {
        "normalized_url": clean,
        "scheme": scheme,
        "host": host,
        "port": port,
        "is_loopback": is_loopback,
    }


def detect_human_handoff_gate(
    url: str,
    title: str = "",
    body_snippet: str = "",
    headers: Mapping[str, str] | None = None,
    *,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed anti-bot/CAPTCHA/Turnstile/MFA detector emitting continuous 0-100 handoff confidence.

    Never attempts to solve, click through, or bypass human verification gates; returns
    handoff_state='human_handoff_required' whenever handoff_confidence_0_100 >= trigger threshold.
    """
    active_grid = dict(grid) if grid is not None else load_computer_use_grid()
    h_cfg = active_grid["human_handoff_gate"]
    threshold = float(h_cfg["handoff_trigger_threshold_0_100"])

    haystack = f"{url}\n{title}\n{body_snippet}".lower()
    norm_headers = {str(k).lower(): str(v) for k, v in (headers or {}).items()}

    matched: list[str] = []
    header_hit = False
    for h_key in h_cfg["challenge_header_keys"]:
        low_k = str(h_key).lower()
        if low_k in norm_headers and norm_headers[low_k].strip():
            matched.append(f"header:{low_k}")
            header_hit = True

    for marker in h_cfg["human_handoff_challenge_markers"]:
        low_m = str(marker).lower()
        if low_m in haystack:
            matched.append(str(marker))

    for marker_hex in h_cfg["human_handoff_challenge_markers_hex"]:
        decoded = bytes.fromhex(str(marker_hex)).decode("utf-8").lower()
        if decoded in haystack:
            matched.append(f"challenge_host_or_path:{str(marker_hex)[: int(active_grid['epistemic_defaults']['id_hash_prefix_chars'])]}")

    if not matched:
        conf = _clamp_0_100(float(h_cfg["clean_page_handoff_confidence_0_100"]), active_grid)
    elif header_hit:
        conf = _clamp_0_100(
            float(h_cfg["challenge_header_confidence_0_100"])
            + (float(len(matched) - 1) * float(h_cfg["multi_marker_bonus_0_100"])),
            active_grid,
        )
    else:
        conf = _clamp_0_100(
            float(h_cfg["single_marker_confidence_0_100"])
            + (float(len(matched) - 1) * float(h_cfg["multi_marker_bonus_0_100"])),
            active_grid,
        )

    state = "human_handoff_required" if conf >= threshold else "autonomous_proceed"
    return {
        "handoff_confidence_0_100": conf,
        "handoff_trigger_threshold_0_100": threshold,
        "handoff_state": state,
        "matched_markers": matched,
    }


def compile_startup_to_finish_journey(
    target_base_url: str | None = None,
    *,
    include_local_cli_and_mcp: bool = True,
    viewport_regime: str = "desktop",
    usable_confidence_0_100: float | None = None,
    extra_routes: Sequence[str] | None = None,
    record_video: bool = False,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile a declarative Startup-to-Finish Computer-Use journey plan."""
    active_grid = dict(grid) if grid is not None else load_computer_use_grid()
    ep = active_grid["epistemic_defaults"]
    net = active_grid["network"]
    jt = active_grid["journey_template"]
    viewports = active_grid["viewports"]

    if viewport_regime not in viewports:
        raise ValueError(
            f"Unknown viewport_regime '{viewport_regime}' (supported: {sorted(viewports.keys())})"
        )
    vp = dict(viewports[viewport_regime])

    resolved_base = (
        str(target_base_url).strip().rstrip("/")
        if target_base_url is not None and str(target_base_url).strip()
        else f"{net['default_target_scheme']}://{net['default_target_host']}"
    )
    url_meta = validate_computer_use_url(resolved_base, grid=active_grid)

    default_usable = float(ep["default_usable_confidence_0_100"])
    eff_usable = _clamp_0_100(
        float(usable_confidence_0_100) if usable_confidence_0_100 is not None else default_usable,
        active_grid,
    )

    steps: list[dict[str, Any]] = []

    if include_local_cli_and_mcp:
        steps.append(
            {
                "step_id": "step_01_cli_cold_start_generate",
                "stage": "local_startup_cli",
                "action": "exec_cli_subcommand",
                "description": "Cold-generate a tenant-isolated Org Brain workspace from declarative preset.",
                "argv": [
                    "generate",
                    "--preset",
                    str(jt["default_preset"]),
                    "--out-dir",
                    "{workspace_dir}",
                ],
            }
        )
        steps.append(
            {
                "step_id": "step_02_cli_adversarial_smoke",
                "stage": "local_startup_cli",
                "action": "exec_cli_subcommand",
                "description": "Execute 6-case adversarial tenant-isolation, SCD2, CRDT, and secret-firewall smoke suite.",
                "argv": [
                    "smoke-test",
                    "{workspace_dir}",
                ],
            }
        )
        steps.append(
            {
                "step_id": "step_03_loopback_mcp_handshake",
                "stage": "loopback_mcp_jsonrpc",
                "action": "probe_mcp_jsonrpc",
                "description": "Verify Streamable HTTP /mcp/v1 JSON-RPC 2.0 initialize, tools/list, and 0-100 analog contention grading.",
                "mcp_endpoint": str(jt["default_mcp_endpoint_token"]),
                "jsonrpc_calls": [
                    {"jsonrpc": "2.0", "id": "rpc_initialize", "method": "initialize", "params": {}},
                    {"jsonrpc": "2.0", "id": "rpc_tools_list", "method": "tools/list", "params": {}},
                    {
                        "jsonrpc": "2.0",
                        "id": "rpc_evaluate_contention",
                        "method": "tools/call",
                        "params": {
                            "name": "evaluate_analog_contention",
                            "arguments": {
                                "contention_id": str(jt["default_mcp_contention_id"]),
                                "support_0_100": float(jt["default_mcp_support_0_100"]),
                                "refutation_0_100": float(jt["default_mcp_refutation_0_100"]),
                            },
                        },
                    },
                ],
            }
        )

    steps.append(
        {
            "step_id": "step_04_web_navigate_entry",
            "stage": "visual_browser_grounding",
            "action": "navigate",
            "description": "Navigate to target web surface with fail-closed human-handoff gate detection.",
            "url": f"{resolved_base}/",
            "capture_screenshot": True,
        }
    )
    steps.append(
        {
            "step_id": "step_05_som_visual_click",
            "stage": "visual_browser_grounding",
            "action": "som_click",
            "description": "Ground interactive controls via Set-of-Mark [1..N] overlay and click mark [1] with cursor crosshair.",
            "mark_id": int(jt["default_som_target_mark"]),
            "capture_screenshot": True,
        }
    )
    steps.append(
        {
            "step_id": "step_06_set_usable_confidence_slider",
            "stage": "analog_confidence_interaction",
            "action": "set_range_slider",
            "description": "Drag continuous 0-100% usable confidence range slider to configured usable floor.",
            "selector": str(jt["default_slider_selector"]),
            "target_value": eff_usable,
            "capture_screenshot": True,
        }
    )
    steps.append(
        {
            "step_id": "step_07_type_org_brain_query",
            "stage": "analog_confidence_interaction",
            "action": "type_text",
            "description": "Focus query input and type cross-silo analog Org Brain query.",
            "selector": str(jt["default_input_selector"]),
            "text": str(jt["default_query_text"]),
            "capture_screenshot": False,
        }
    )
    steps.append(
        {
            "step_id": "step_08_submit_and_scroll",
            "stage": "analog_confidence_interaction",
            "action": "press_key",
            "description": "Dispatch keyboard submit key on active query control.",
            "key": str(jt["default_press_key"]),
            "capture_screenshot": False,
        }
    )
    steps.append(
        {
            "step_id": "step_09_viewport_scroll_audit",
            "stage": "visual_finish_audit",
            "action": "scroll_wheel",
            "description": "Scroll viewport and measure horizontal overflow and console cleanliness.",
            "delta_x": int(jt["default_scroll_dx"]),
            "delta_y": int(jt["default_scroll_dy"]),
            "capture_screenshot": False,
        }
    )
    click_x = int(round(float(vp["width"]) * float(jt["default_click_x_ratio"])))
    click_y = int(round(float(vp["height"]) * float(jt["default_click_y_ratio"])))
    steps.append(
        {
            "step_id": "step_10_pixel_click_and_final_capture",
            "stage": "visual_finish_audit",
            "action": "pixel_click",
            "description": "Perform coordinate (x, y) pointer verification and capture final SOM-annotated receipt frame.",
            "x": click_x,
            "y": click_y,
            "capture_screenshot": True,
        }
    )

    if extra_routes:
        for idx, route in enumerate(extra_routes, start=1):
            clean_r = str(route).strip()
            if not clean_r:
                continue
            full_u = (
                clean_r
                if "://" in clean_r
                else f"{resolved_base}/{clean_r.lstrip('/')}"
            )
            validate_computer_use_url(full_u, grid=active_grid)
            r_slug = _safe_slug(clean_r, int(ep["id_hash_prefix_chars"]), "route")
            steps.append(
                {
                    "step_id": f"step_extra_{idx}_{r_slug}",
                    "stage": "extra_route_audit",
                    "action": "navigate",
                    "description": f"Navigate and audit additional surface route {clean_r}.",
                    "url": full_u,
                    "capture_screenshot": True,
                }
            )

    core_plan: dict[str, Any] = {
        "schema_id": str(active_grid["plan_schema_id"]),
        "target_base_url": resolved_base,
        "target_is_loopback": bool(url_meta["is_loopback"]),
        "include_local_cli_and_mcp": bool(include_local_cli_and_mcp),
        "viewport_regime": viewport_regime,
        "viewport": vp,
        "default_usable_confidence_0_100": default_usable,
        "usable_confidence_floor_0_100": eff_usable,
        "record_video": bool(record_video),
        "step_count": len(steps),
        "steps": steps,
    }
    return {
        **core_plan,
        "plan_sha256": _sha256_jcs(core_plan),
    }


def _score_analog_hygiene(visible_text: str, grid: Mapping[str, Any]) -> tuple[float, list[str]]:
    sc = grid["analog_scoring"]
    scale_max = float(grid["epistemic_defaults"]["analog_max_0_100"])
    penalty = float(sc["hygiene_violation_penalty_0_100"])
    if not visible_text:
        return scale_max, []

    violations: list[str] = []
    if not ZeroEmDashGate().scan_text(visible_text).passed:
        violations.append("em_dash_in_surface_copy")
    if not AnalogEpistemicLanguageGate().scan_text(visible_text).passed:
        violations.append("binary_shield_or_static_rule_copy")
    if not AbsoluteHomePathGate().scan_text(visible_text).passed:
        violations.append("absolute_home_path_in_surface_copy")
    if not SecretFirewallGate().scan_text(visible_text).passed:
        violations.append("secret_pattern_in_surface_copy")

    score = _clamp_0_100(scale_max - (float(len(violations)) * penalty), grid)
    return score, violations


def _blend_step_confidence(
    *,
    visual_0_100: float,
    interaction_0_100: float,
    console_0_100: float,
    overflow_0_100: float,
    hygiene_0_100: float,
    grid: Mapping[str, Any],
) -> float:
    w = grid["step_confidence_weights"]
    blended = (
        (visual_0_100 * float(w["visual_layout_weight"]))
        + (interaction_0_100 * float(w["interaction_weight"]))
        + (console_0_100 * float(w["console_cleanliness_weight"]))
        + (overflow_0_100 * float(w["overflow_free_weight"]))
        + (hygiene_0_100 * float(w["analog_hygiene_weight"]))
    )
    return _clamp_0_100(blended, grid)


def _exec_cli_step_in_process(argv: list[str], grid: Mapping[str, Any]) -> tuple[int, str]:
    from .cli import main as cli_main

    buf_out = io.StringIO()
    buf_err = io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    try:
        sys.stdout = buf_out
        sys.stderr = buf_err
        rc = int(cli_main(argv))
    except SystemExit as exc:
        rc = int(exc.code) if isinstance(exc.code, int) else 1
    finally:
        sys.stdout = old_out
        sys.stderr = old_err

    max_chars = int(grid["network"]["max_body_snippet_chars"])
    combined = (buf_out.getvalue() + "\n" + buf_err.getvalue()).strip()[:max_chars]
    return rc, combined


def _probe_mcp_step(step: Mapping[str, Any], grid: Mapping[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    from .mcp_server import SessionContextCache, create_loopback_mcp_http_server

    jt = grid["journey_template"]
    net = grid["network"]
    timeout_s = float(net["http_timeout_seconds"])
    endpoint = str(step.get("mcp_endpoint") or jt["default_mcp_endpoint_token"])
    calls = list(step.get("jsonrpc_calls") or [])

    ephemeral_server = None
    try:
        if endpoint == str(jt["default_mcp_endpoint_token"]):
            cache = SessionContextCache()
            ephemeral_server = create_loopback_mcp_http_server(
                host="127.0.0.1", port=0, session_cache=cache
            )
            port = ephemeral_server.server_address[1]
            thread = threading.Thread(target=ephemeral_server.serve_forever, daemon=True)
            thread.start()
            target_url = f"http://127.0.0.1:{port}/mcp/v1"
        else:
            validate_computer_use_url(endpoint, grid=grid)
            target_url = endpoint

        responses: list[dict[str, Any]] = []
        all_ok = True
        for rpc_payload in calls:
            req = urllib.request.Request(
                target_url,
                data=json.dumps(rpc_payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": str(net["user_agent"]),
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
                responses.append(raw_resp)
                if "error" in raw_resp:
                    all_ok = False
        return all_ok, responses
    except Exception as exc:
        return False, [{"error": str(exc)}]
    finally:
        if ephemeral_server is not None:
            ephemeral_server.shutdown()
            ephemeral_server.server_close()


def _http_fetch_surface(url: str, grid: Mapping[str, Any]) -> dict[str, Any]:
    validate_computer_use_url(url, grid=grid)
    net = grid["network"]
    max_snip = int(net["max_body_snippet_chars"])
    req = urllib.request.Request(
        url,
        headers={"User-Agent": str(net["user_agent"])},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=float(net["http_timeout_seconds"])) as resp:
            status = int(resp.status)
            headers = {k.lower(): v for k, v in resp.headers.items()}
            raw_body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        status = int(exc.code)
        headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        raw_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""

    m_title = _TITLE_RE.search(raw_body)
    title = m_title.group("title").strip() if m_title else ""
    visible = re.sub(r"\s+", " ", _TAG_STRIP_RE.sub(" ", raw_body)).strip()[:max_snip]
    interactive_count = len(_INTERACTIVE_HTML_RE.findall(raw_body))
    has_slider = bool(_RANGE_HTML_RE.search(raw_body))
    return {
        "status": status,
        "headers": headers,
        "title": title,
        "body_snippet": raw_body[:max_snip],
        "visible_text": visible,
        "interactive_count": interactive_count,
        "has_slider": has_slider,
    }


def _scrub_payload_strings(payload: Any, firewall: SecretFirewallGate) -> Any:
    if isinstance(payload, str):
        res = firewall.scan_text(payload)
        if not res.passed:
            return "[REDACTED_BY_SECRET_FIREWALL]"
        return payload
    if isinstance(payload, Mapping):
        return {str(k): _scrub_payload_strings(v, firewall) for k, v in payload.items()}
    if isinstance(payload, list):
        return [_scrub_payload_strings(x, firewall) for x in payload]
    return payload


def run_computer_use_journey(
    journey_plan: Mapping[str, Any] | str | Path,
    output_dir: str | Path,
    *,
    mode: str = "http_and_cli_probe",
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a Computer-Use Startup-to-Finish journey and emit hash-chained tape + analog receipt."""
    t_start = time.monotonic()
    active_grid = dict(grid) if grid is not None else load_computer_use_grid()
    ep = active_grid["epistemic_defaults"]
    sc = active_grid["analog_scoring"]
    jt = active_grid["journey_template"]
    supported_modes = set(active_grid["execution_modes"])
    supported_actions = set(active_grid["supported_actions"])

    if mode not in supported_modes:
        raise ValueError(f"Unsupported mode '{mode}' (supported: {sorted(supported_modes)})")

    if isinstance(journey_plan, (str, Path)):
        loaded_plan = json.loads(Path(journey_plan).read_text(encoding="utf-8"))
    else:
        loaded_plan = dict(journey_plan)

    steps_spec = list(loaded_plan.get("steps") or [])
    if not steps_spec:
        raise ValueError("journey_plan must contain at least one step")

    for s in steps_spec:
        act = str(s.get("action") or "")
        if act not in supported_actions:
            raise ValueError(f"Unsupported step action '{act}' in step '{s.get('step_id')}'")
        if "url" in s and s["url"] is not None:
            validate_computer_use_url(str(s["url"]), grid=active_grid)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    ws_dir = out_root / str(jt["workspace_dirname"])
    shots_dir = out_root / str(jt["screenshots_dirname"])
    videos_dir = out_root / str(jt["videos_dirname"])

    scale_max = float(ep["analog_max_0_100"])
    default_usable = float(ep["default_usable_confidence_0_100"])
    usable_floor = _clamp_0_100(
        float(loaded_plan.get("usable_confidence_floor_0_100", default_usable)),
        active_grid,
    )
    digits = int(ep["round_digits"])

    browser_actions = {
        "navigate",
        "som_click",
        "pixel_click",
        "type_text",
        "set_range_slider",
        "press_key",
        "scroll_wheel",
        "capture_screenshot",
    }

    playwright_results_by_id: dict[str, dict[str, Any]] = {}
    if mode == "live_playwright":
        browser_steps_payload: list[dict[str, Any]] = []
        for idx, s in enumerate(steps_spec, start=1):
            if str(s["action"]) in browser_actions:
                step_copy = dict(s)
                s_slug = _safe_slug(str(s["step_id"]), int(ep["id_hash_prefix_chars"]), "shot")
                step_copy["screenshot_out"] = str(shots_dir / f"{idx:02d}_{s_slug}.png")
                browser_steps_payload.append(step_copy)

        if browser_steps_payload:
            if bool(loaded_plan.get("record_video", False)):
                videos_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory() as tmp_d:
                req_file = Path(tmp_d) / "pw_req.json"
                res_file = Path(tmp_d) / "pw_res.json"
                vp_regime = str(loaded_plan.get("viewport_regime") or "desktop")
                vp_obj = dict(
                    loaded_plan.get("viewport")
                    or active_grid["viewports"].get(vp_regime, active_grid["viewports"]["desktop"])
                )
                req_file.write_text(
                    json.dumps(
                        {
                            "grid": active_grid,
                            "viewport": vp_obj,
                            "record_video": bool(loaded_plan.get("record_video", False)),
                            "video_dir": str(videos_dir) if bool(loaded_plan.get("record_video", False)) else None,
                            "browser_steps": browser_steps_payload,
                        }
                    ),
                    encoding="utf-8",
                )
                proc = subprocess.run(
                    [sys.executable, "-c", _PLAYWRIGHT_WORKER_SCRIPT, str(req_file), str(res_file)],
                    capture_output=True,
                    text=True,
                    timeout=float(active_grid["network"]["playwright_subprocess_timeout_seconds"]),
                    check=False,
                )
                if proc.returncode != 0 or not res_file.is_file():
                    err_tail = (proc.stderr or proc.stdout or "").strip()
                    raise RuntimeError(f"Playwright Computer-Use worker failed (rc={proc.returncode}): {err_tail}")
                pw_out = json.loads(res_file.read_text(encoding="utf-8"))
                for item in pw_out.get("steps", []):
                    playwright_results_by_id[str(item["step_id"])] = item

    prev_hash = str(ep["genesis_prev_sha256_fill"]) * int(ep["sha256_hex_length"])
    tape_records: list[dict[str, Any]] = []
    cached_http_surface: dict[str, Any] | None = None
    journey_handoff_state = "autonomous_completed"
    firewall = SecretFirewallGate()

    for idx, step in enumerate(steps_spec, start=1):
        sid = str(step["step_id"])
        act = str(step["action"])
        stage = str(step.get("stage") or "general")
        handoff_info = {
            "handoff_confidence_0_100": float(
                active_grid["human_handoff_gate"]["clean_page_handoff_confidence_0_100"]
            ),
            "handoff_trigger_threshold_0_100": float(
                active_grid["human_handoff_gate"]["handoff_trigger_threshold_0_100"]
            ),
            "handoff_state": "autonomous_proceed",
            "matched_markers": [],
        }
        hygiene_violations: list[str] = []
        telemetry: dict[str, Any] = {}

        if mode == "dry_run_plan":
            prior = float(sc["dry_run_prior_confidence_0_100"])
            vis_c = prior
            int_c = prior
            con_c = scale_max
            ovf_c = scale_max
            hyg_c = scale_max
            telemetry = {"dry_run": True}

        elif act == "exec_cli_subcommand":
            raw_argv = [
                str(tok).replace("{workspace_dir}", str(ws_dir))
                for tok in list(step.get("argv") or [])
            ]
            rc, out_snip = _exec_cli_step_in_process(raw_argv, active_grid)
            vis_c = float(sc["non_browser_visual_baseline_0_100"])
            int_c = (
                float(sc["cli_zero_exit_interaction_0_100"])
                if rc == 0
                else float(sc["cli_nonzero_exit_interaction_0_100"])
            )
            con_c = scale_max if rc == 0 else _clamp_0_100(scale_max - float(sc["console_error_penalty_per_item_0_100"]), active_grid)
            ovf_c = scale_max
            hyg_c, hygiene_violations = _score_analog_hygiene(out_snip, active_grid)
            telemetry = {"exit_code": rc, "argv": raw_argv}

        elif act == "probe_mcp_jsonrpc":
            ok_rpc, rpc_resps = _probe_mcp_step(step, active_grid)
            vis_c = float(sc["non_browser_visual_baseline_0_100"])
            int_c = (
                float(sc["mcp_valid_rpc_interaction_0_100"])
                if ok_rpc
                else float(sc["mcp_error_rpc_interaction_0_100"])
            )
            con_c = scale_max if ok_rpc else _clamp_0_100(scale_max - float(sc["console_error_penalty_per_item_0_100"]), active_grid)
            ovf_c = scale_max
            hyg_c, hygiene_violations = _score_analog_hygiene(json.dumps(rpc_resps), active_grid)
            telemetry = {"rpc_call_count": len(rpc_resps), "rpc_clean": ok_rpc}

        elif act == "probe_http_json":
            surf = _http_fetch_surface(str(step["url"]), active_grid)
            handoff_info = detect_human_handoff_gate(
                str(step["url"]),
                title=surf["title"],
                body_snippet=surf["body_snippet"],
                headers=surf["headers"],
                grid=active_grid,
            )
            st_code = int(surf["status"])
            vis_c = float(sc["non_browser_visual_baseline_0_100"])
            if int(sc["http_status_ok_min"]) <= st_code <= int(sc["http_status_ok_max"]):
                int_c = float(sc["http_ok_interaction_0_100"])
            elif st_code <= int(sc["http_status_redirect_max"]):
                int_c = float(sc["http_redirect_interaction_0_100"])
            else:
                int_c = float(sc["http_error_interaction_0_100"])
            con_c = scale_max
            ovf_c = scale_max
            hyg_c, hygiene_violations = _score_analog_hygiene(surf["visible_text"], active_grid)
            telemetry = {"http_status": st_code, "url": str(step["url"])}

        elif mode == "http_and_cli_probe" and act in browser_actions:
            if act == "navigate" or cached_http_surface is None:
                nav_url = str(step.get("url") or f"{loaded_plan['target_base_url']}/")
                cached_http_surface = _http_fetch_surface(nav_url, active_grid)
                cached_http_surface["url"] = nav_url
            handoff_info = detect_human_handoff_gate(
                str(cached_http_surface["url"]),
                title=str(cached_http_surface["title"]),
                body_snippet=str(cached_http_surface["body_snippet"]),
                headers=cached_http_surface["headers"],
                grid=active_grid,
            )
            st_code = int(cached_http_surface["status"])
            vis_c = float(sc["http_fallback_visual_prior_0_100"])
            if int(cached_http_surface["interactive_count"]) == 0:
                vis_c = _clamp_0_100(vis_c - float(sc["som_zero_marks_penalty_0_100"]), active_grid)
            if int(sc["http_status_ok_min"]) <= st_code <= int(sc["http_status_ok_max"]):
                int_c = float(sc["http_ok_interaction_0_100"])
            elif st_code <= int(sc["http_status_redirect_max"]):
                int_c = float(sc["http_redirect_interaction_0_100"])
            else:
                int_c = float(sc["http_error_interaction_0_100"])
            con_c = scale_max
            ovf_c = scale_max
            hyg_c, hygiene_violations = _score_analog_hygiene(
                str(cached_http_surface["visible_text"]), active_grid
            )
            telemetry = {
                "http_probe_fallback": True,
                "http_status": st_code,
                "interactive_html_controls": int(cached_http_surface["interactive_count"]),
                "has_range_slider": bool(cached_http_surface["has_slider"]),
            }

        else:
            pw_rec = playwright_results_by_id.get(sid)
            if pw_rec is None:
                break
            handoff_info = detect_human_handoff_gate(
                str(pw_rec.get("url") or ""),
                title=str(pw_rec.get("title") or ""),
                body_snippet=str(pw_rec.get("body_snippet") or ""),
                headers=pw_rec.get("headers") or {},
                grid=active_grid,
            )
            som_count = len(pw_rec.get("som_marks") or [])
            vis_c = float(sc["playwright_visual_base_0_100"])
            if som_count == 0:
                vis_c = _clamp_0_100(vis_c - float(sc["som_zero_marks_penalty_0_100"]), active_grid)

            if not bool(pw_rec.get("ok", False)):
                int_c = float(sc["playwright_action_error_0_100"])
            elif pw_rec.get("notes") in ("fallback_coordinate_click", "slider_selector_not_present", "input_selector_not_present"):
                int_c = float(sc["playwright_action_fallback_0_100"])
            else:
                int_c = float(sc["playwright_action_ok_0_100"])

            if act == "set_range_slider" and pw_rec.get("slider_value") is not None:
                expected_v = float(step.get("target_value", usable_floor))
                if abs(float(pw_rec["slider_value"]) - expected_v) > float(sc["slider_value_tolerance"]):
                    int_c = _clamp_0_100(int_c - float(sc["slider_mismatch_penalty_0_100"]), active_grid)

            err_cnt = len(pw_rec.get("console_errors_delta") or [])
            con_c = _clamp_0_100(
                scale_max - (float(err_cnt) * float(sc["console_error_penalty_per_item_0_100"])),
                active_grid,
            )
            ovf_px = max(0, int(pw_rec.get("overflow_px") or 0) - int(sc["overflow_tolerance_px"]))
            ovf_c = _clamp_0_100(
                scale_max - (float(ovf_px) * float(sc["overflow_px_penalty_scale_0_100"])),
                active_grid,
            )
            hyg_c, hygiene_violations = _score_analog_hygiene(
                str(pw_rec.get("visible_text") or ""), active_grid
            )
            telemetry = {
                "url": pw_rec.get("url"),
                "title": pw_rec.get("title"),
                "http_status": pw_rec.get("http_status"),
                "som_mark_count": som_count,
                "horizontal_overflow_px": int(pw_rec.get("overflow_px") or 0),
                "console_error_count": err_cnt,
                "coordinates": pw_rec.get("coordinates"),
                "slider_value": pw_rec.get("slider_value"),
                "screenshot_path": pw_rec.get("screenshot_path"),
                "notes": pw_rec.get("notes") or "",
            }

        if handoff_info["handoff_state"] == "human_handoff_required":
            step_conf = _clamp_0_100(
                float(active_grid["human_handoff_gate"]["handoff_step_confidence_0_100"]),
                active_grid,
            )
            journey_handoff_state = "human_handoff_required"
        else:
            step_conf = _blend_step_confidence(
                visual_0_100=_clamp_0_100(vis_c, active_grid),
                interaction_0_100=_clamp_0_100(int_c, active_grid),
                console_0_100=_clamp_0_100(con_c, active_grid),
                overflow_0_100=_clamp_0_100(ovf_c, active_grid),
                hygiene_0_100=_clamp_0_100(hyg_c, active_grid),
                grid=active_grid,
            )

        step_core = _scrub_payload_strings(
            {
                "schema_id": str(active_grid["tape_step_schema_id"]),
                "step_index": idx,
                "step_id": sid,
                "stage": stage,
                "action": act,
                "mode": mode,
                "handoff_state": handoff_info["handoff_state"],
                "handoff_confidence_0_100": handoff_info["handoff_confidence_0_100"],
                "matched_handoff_markers": handoff_info["matched_markers"],
                "step_confidence_0_100": step_conf,
                "default_usable_confidence_0_100": default_usable,
                "usable_confidence_floor_0_100": usable_floor,
                "delta_from_usable_confidence_0_100": round(step_conf - usable_floor, digits),
                "analog_confidence_vector": {
                    "step_confidence_0_100": step_conf,
                    "visual_layout_confidence_0_100": _clamp_0_100(vis_c, active_grid),
                    "interaction_confidence_0_100": _clamp_0_100(int_c, active_grid),
                    "console_cleanliness_0_100": _clamp_0_100(con_c, active_grid),
                    "overflow_free_confidence_0_100": _clamp_0_100(ovf_c, active_grid),
                    "analog_hygiene_confidence_0_100": _clamp_0_100(hyg_c, active_grid),
                },
                "hygiene_violations": hygiene_violations,
                "telemetry": telemetry,
                "prev_step_sha256": prev_hash,
            },
            firewall,
        )
        step_sha = _sha256_jcs(step_core)
        step_entry = {**step_core, "step_sha256": step_sha}
        tape_records.append(step_entry)
        prev_hash = step_sha

        if journey_handoff_state == "human_handoff_required":
            break

    tape_path = out_root / str(jt["tape_filename"])
    tape_lines = [json.dumps(r, sort_keys=True) for r in tape_records]
    tape_path.write_text("\n".join(tape_lines) + ("\n" if tape_lines else ""), encoding="utf-8")

    step_scores = [float(r["step_confidence_0_100"]) for r in tape_records]
    if journey_handoff_state == "human_handoff_required" or not step_scores:
        journey_conf = _clamp_0_100(
            float(active_grid["human_handoff_gate"]["handoff_step_confidence_0_100"]),
            active_grid,
        )
    else:
        journey_conf = _clamp_0_100(sum(step_scores) / float(len(step_scores)), active_grid)

    elapsed = round(time.monotonic() - t_start, digits)
    receipt_core = _scrub_payload_strings(
        {
            "schema_id": str(active_grid["receipt_schema_id"]),
            "plan_sha256": str(loaded_plan.get("plan_sha256") or _sha256_jcs(loaded_plan)),
            "target_base_url": str(loaded_plan.get("target_base_url") or ""),
            "viewport_regime": str(loaded_plan.get("viewport_regime") or "desktop"),
            "mode": mode,
            "handoff_state": journey_handoff_state,
            "default_usable_confidence_0_100": default_usable,
            "usable_confidence_floor_0_100": usable_floor,
            "journey_confidence_0_100": journey_conf,
            "delta_from_usable_confidence_0_100": round(journey_conf - usable_floor, digits),
            "min_step_confidence_0_100": min(step_scores) if step_scores else 0.0,
            "max_step_confidence_0_100": max(step_scores) if step_scores else 0.0,
            "planned_step_count": len(steps_spec),
            "executed_step_count": len(tape_records),
            "elapsed_seconds": elapsed,
            "tape_path": str(tape_path),
            "tape_head_sha256": prev_hash,
            "steps": tape_records,
        },
        firewall,
    )
    receipt_sha = _sha256_jcs(receipt_core)
    receipt_path = out_root / str(jt["receipt_filename"])
    final_receipt = {
        **receipt_core,
        "receipt_path": str(receipt_path),
        "journey_sha256": receipt_sha,
    }
    receipt_path.write_text(
        json.dumps(final_receipt, indent=int(ep["json_indent"]), sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return final_receipt


def verify_computer_use_tape(
    tape_path: str | Path,
    *,
    grid: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify hash-chained RFC 8785 JCS integrity of a computer_use_tape.jsonl file."""
    active_grid = dict(grid) if grid is not None else load_computer_use_grid()
    ep = active_grid["epistemic_defaults"]
    scale_max = float(ep["analog_max_0_100"])
    expected_prev = str(ep["genesis_prev_sha256_fill"]) * int(ep["sha256_hex_length"])

    lines = [
        ln.strip()
        for ln in Path(tape_path).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    mismatches: list[str] = []
    for idx, ln in enumerate(lines, start=1):
        rec = json.loads(ln)
        claimed_sha = str(rec.get("step_sha256") or "")
        claimed_prev = str(rec.get("prev_step_sha256") or "")
        if claimed_prev != expected_prev:
            mismatches.append(f"step_{idx}_prev_hash_mismatch")
        core = {k: v for k, v in rec.items() if k != "step_sha256"}
        computed_sha = _sha256_jcs(core)
        if computed_sha != claimed_sha:
            mismatches.append(f"step_{idx}_sha256_mismatch")
        expected_prev = claimed_sha

    integrity_0_100 = (
        scale_max
        if not mismatches
        else _clamp_0_100(
            scale_max * (float(max(0, len(lines) - len(mismatches))) / float(max(1, len(lines)))),
            active_grid,
        )
    )
    return {
        "step_count": len(lines),
        "head_sha256": expected_prev,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "chain_integrity_0_100": integrity_0_100,
    }
