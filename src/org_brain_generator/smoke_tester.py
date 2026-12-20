"""Executable end-to-end adversarial smoke test verifier for generated workspaces."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from .grid_runtime import ResolvedConfig, load_config


@dataclass(frozen=True)
class SmokeCaseResult:
    """Result of a single adversarial smoke test case."""

    case_id: str
    passed: bool
    detail: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "passed": self.passed,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class SmokeReport:
    """Aggregated smoke test report for a generated Org Brain workspace."""

    generated_dir: str
    brain_id: str
    backend: str
    passed: bool
    cases_passed: int
    cases_total: int
    cases: tuple[SmokeCaseResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_dir": self.generated_dir,
            "brain_id": self.brain_id,
            "backend": self.backend,
            "passed": self.passed,
            "cases_passed": self.cases_passed,
            "cases_total": self.cases_total,
            "cases": [case.to_dict() for case in self.cases],
        }


def _load_runtime_module(generated_dir: Path) -> ModuleType:
    runtime_path = generated_dir / "brain_runtime.py"
    if not runtime_path.is_file():
        raise FileNotFoundError(f"Generated runtime missing: {runtime_path}")
    mod_name = f"generated_brain_runtime_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(mod_name, runtime_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec from {runtime_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pick_namespaces(
    runtime_cfg: dict[str, Any],
    grid_cfg: ResolvedConfig,
) -> tuple[str, str, str]:
    namespaces = list(runtime_cfg.get("namespaces", []))
    tenants = [str(ns["name"]) for ns in namespaces if str(ns.get("role")) == "tenant"]
    commons = [str(ns["name"]) for ns in namespaces if str(ns.get("role")) == "commons"]
    min_tenants = int(grid_cfg.const("min_tenant_namespaces_for_smoke"))
    min_commons = int(grid_cfg.const("min_commons_namespaces_for_smoke"))
    if len(tenants) < min_tenants:
        raise ValueError(
            f"Smoke test requires at least {min_tenants} tenant namespaces; found {len(tenants)}"
        )
    if len(commons) < min_commons:
        raise ValueError(
            f"Smoke test requires at least {min_commons} commons namespace; found {len(commons)}"
        )
    return tenants[0], tenants[1], commons[0]


def run_smoke_test(
    generated_dir: str | Path,
    cfg: ResolvedConfig | None = None,
    regime: str | None = None,
) -> SmokeReport:
    """Execute all adversarial situations against a generated workspace in a temp SQLite DB."""
    active_cfg = cfg or load_config(regime=regime)
    suite = dict(active_cfg.const("smoke_suite"))
    target = Path(generated_dir).resolve()
    runtime = _load_runtime_module(target)
    runtime_cfg = runtime.load_runtime_config(target / "runtime_config.json")
    tenant_a, tenant_b, commons_ns = _pick_namespaces(runtime_cfg, active_cfg)
    cases: list[SmokeCaseResult] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "smoke.sqlite"
        runtime.init_db(db_path, config=runtime_cfg)

        # Case 1: Multi-namespace ingest & lexical FTS5 recall (exact + prefix + synonym).
        exact_token = str(suite["exact_query_token"])
        prefix_query = str(suite["prefix_query_token"])
        syn_map = dict(suite["synonym_map"])
        syn_key = next(iter(syn_map))
        syn_probe = str(syn_map[syn_key][0])

        runtime.ingest(
            db_path,
            namespace=tenant_a,
            entity_key="recall_alpha",
            title=f"Baseline {exact_token}",
            body=f"Measured {exact_token} procedure and {syn_key} reference.",
            config=runtime_cfg,
        )
        runtime.ingest(
            db_path,
            namespace=tenant_b,
            entity_key="recall_beta",
            title="Beta Private Note",
            body="Unrelated private entry stored in secondary partition.",
            config=runtime_cfg,
        )
        exact_hits = runtime.search_fts(
            db_path, tenant_a, exact_token, include_commons=False, config=runtime_cfg
        )
        prefix_hits = runtime.search_fts(
            db_path, tenant_a, prefix_query, include_commons=False, config=runtime_cfg
        )
        syn_hits = runtime.search_fts(
            db_path, tenant_a, syn_probe, include_commons=False, config=runtime_cfg
        )
        recall_ok = bool(exact_hits) and bool(prefix_hits) and bool(syn_hits)
        cases.append(
            SmokeCaseResult(
                case_id="multi_namespace_fts_recall",
                passed=recall_ok,
                detail={
                    "exact_hits": len(exact_hits),
                    "prefix_hits": len(prefix_hits),
                    "synonym_hits": len(syn_hits),
                    "synonym_probe": syn_probe,
                },
            )
        )

        # Case 2: Cross-tenant isolation leak test + commons visibility + read-only guard.
        sentinel = f"{suite['sentinel_prefix']}{uuid.uuid4().hex}"
        commons_token = str(suite["commons_token"])
        runtime.ingest(
            db_path,
            namespace=tenant_b,
            entity_key="isolated_secret_note",
            title="Tenant B Only",
            body=f"Private record marker {sentinel}.",
            config=runtime_cfg,
        )
        runtime.ingest(
            db_path,
            namespace=commons_ns,
            entity_key="shared_reference",
            title="Commons Reference",
            body=f"Shared reference beacon {commons_token}.",
            allow_commons_write=True,
            config=runtime_cfg,
        )
        ro_blocked = False
        try:
            runtime.ingest(
                db_path,
                namespace=commons_ns,
                entity_key="unauthorized_commons_write",
                title="Should Block",
                body="Tenant writes to read-only commons must fail closed.",
                allow_commons_write=False,
                config=runtime_cfg,
            )
        except runtime.NamespaceAccessError:
            ro_blocked = True

        leak_hits = runtime.search_fts(
            db_path, tenant_a, sentinel, include_commons=True, config=runtime_cfg
        )
        beta_self_hits = runtime.search_fts(
            db_path, tenant_b, sentinel, include_commons=True, config=runtime_cfg
        )
        commons_from_a = runtime.search_fts(
            db_path, tenant_a, commons_token, include_commons=True, config=runtime_cfg
        )
        commons_from_b = runtime.search_fts(
            db_path, tenant_b, commons_token, include_commons=True, config=runtime_cfg
        )
        iso_ok = (
            len(leak_hits) == 0
            and len(beta_self_hits) == 1
            and len(commons_from_a) == 1
            and len(commons_from_b) == 1
            and ro_blocked
        )
        cases.append(
            SmokeCaseResult(
                case_id="cross_tenant_isolation_and_commons",
                passed=iso_ok,
                detail={
                    "alpha_leak_hits": len(leak_hits),
                    "beta_self_hits": len(beta_self_hits),
                    "commons_visible_alpha": len(commons_from_a),
                    "commons_visible_beta": len(commons_from_b),
                    "commons_write_blocked": ro_blocked,
                },
            )
        )

        # Case 3: Secret firewall blocks dynamically assembled synthetic token.
        fake_secret = str(suite["secret_probe_prefix"]) + (
            str(suite["secret_probe_body_repeat"]) * int(suite["secret_probe_repeat_count"])
        )
        secret_blocked = False
        error_msg = ""
        try:
            runtime.ingest(
                db_path,
                namespace=tenant_a,
                entity_key="bad_secret_payload",
                title="Credential Leak Probe",
                body=f"Synthetic token {fake_secret}",
                config=runtime_cfg,
            )
        except runtime.SecretFirewallError as exc:
            secret_blocked = True
            error_msg = str(exc)
        cases.append(
            SmokeCaseResult(
                case_id="secret_firewall_fail_closed",
                passed=secret_blocked,
                detail={"blocked": secret_blocked, "reason": error_msg},
            )
        )

        # Case 4: SCD2 history revision closes prior row and keeps exact total row count.
        entity_key = str(suite["scd2_entity_key"])
        runtime.scd2_upsert(
            db_path,
            namespace=tenant_a,
            entity_key=entity_key,
            title=str(suite["scd2_title_v1"]),
            body=str(suite["scd2_body_v1"]),
            effective_at=str(suite["scd2_ts_v1"]),
            config=runtime_cfg,
        )
        runtime.scd2_upsert(
            db_path,
            namespace=tenant_a,
            entity_key=entity_key,
            title=str(suite["scd2_title_v2"]),
            body=str(suite["scd2_body_v2"]),
            effective_at=str(suite["scd2_ts_v2"]),
            config=runtime_cfg,
        )
        rows = runtime.query_records(
            db_path,
            namespace=tenant_a,
            entity_key=entity_key,
            include_commons=False,
            current_only=False,
            config=runtime_cfg,
        )
        expected_rows = int(suite["scd2_expected_total_rows"])
        closed_rows = [r for r in rows if int(r["is_current"]) == 0 and r["effective_to"]]
        active_rows = [r for r in rows if int(r["is_current"]) == 1 and r["effective_to"] is None]
        scd2_ok = len(rows) == expected_rows and len(closed_rows) == 1 and len(active_rows) == 1
        cases.append(
            SmokeCaseResult(
                case_id="scd2_history_revision",
                passed=scd2_ok,
                detail={
                    "total_rows": len(rows),
                    "closed_rows": len(closed_rows),
                    "active_rows": len(active_rows),
                },
            )
        )

        # Case 5: Multi-hop recursive CTE graph traversal + cycle safety.
        node_a = str(suite["graph_node_a"])
        node_b = str(suite["graph_node_b"])
        node_c = str(suite["graph_node_c"])
        expected_hops = int(suite["graph_expected_chain_hops"])
        hop_limit = min(int(suite["graph_traversal_limit_hops"]), int(runtime_cfg["max_query_hops"]))
        runtime.add_edge(db_path, tenant_a, node_a, node_b, relation="links_to", config=runtime_cfg)
        runtime.add_edge(db_path, tenant_a, node_b, node_c, relation="links_to", config=runtime_cfg)
        runtime.add_edge(db_path, tenant_a, node_b, node_a, relation="cycles_to", config=runtime_cfg)
        walk = runtime.traverse_graph(
            db_path, tenant_a, node_a, max_hops=hop_limit, include_commons=True, config=runtime_cfg
        )
        hops_by_node = {str(item["node_id"]): int(item["hops"]) for item in walk}
        graph_ok = (
            hops_by_node.get(node_a) == 0
            and hops_by_node.get(node_b) == 1
            and hops_by_node.get(node_c) == expected_hops
        )
        cases.append(
            SmokeCaseResult(
                case_id="recursive_cte_graph_and_cycle_safety",
                passed=graph_ok,
                detail={"hops_by_node": hops_by_node, "hop_limit": hop_limit},
            )
        )

        # Case 6: CRDT Lamport multi-writer monotonicity and order-independent merge.
        writer_a = str(suite["crdt_writer_a"])
        writer_b = str(suite["crdt_writer_b"])
        per_writer = int(suite["crdt_event_count_per_writer"])
        db_w1 = Path(tmpdir) / "writer_one.sqlite"
        db_w2 = Path(tmpdir) / "writer_two.sqlite"
        db_m1 = Path(tmpdir) / "merge_forward.sqlite"
        db_m2 = Path(tmpdir) / "merge_reverse.sqlite"
        for p in (db_w1, db_w2, db_m1, db_m2):
            runtime.init_db(p, config=runtime_cfg)

        events_w1: list[dict[str, Any]] = []
        events_w2: list[dict[str, Any]] = []
        idx = 0
        while idx < per_writer:
            events_w1.append(
                runtime.append_crdt_event(
                    db_w1,
                    namespace=tenant_a,
                    writer_id=writer_a,
                    entity_key=f"doc_a_{idx}",
                    op="put",
                    payload={"seq": idx, "writer": writer_a},
                    config=runtime_cfg,
                )
            )
            events_w2.append(
                runtime.append_crdt_event(
                    db_w2,
                    namespace=tenant_a,
                    writer_id=writer_b,
                    entity_key=f"doc_b_{idx}",
                    op="put",
                    payload={"seq": idx, "writer": writer_b},
                    config=runtime_cfg,
                )
            )
            idx += 1

        forward_res = runtime.merge_crdt_events(
            db_m1, [*events_w1, *events_w2], config=runtime_cfg
        )
        reverse_res = runtime.merge_crdt_events(
            db_m2, [*events_w2, *events_w1], config=runtime_cfg
        )
        fwd_keys = [
            (e["lamport_ts"], e["writer_id"], e["event_id"]) for e in forward_res["events"]
        ]
        rev_keys = [
            (e["lamport_ts"], e["writer_id"], e["event_id"]) for e in reverse_res["events"]
        ]
        expected_total = len(events_w1) + len(events_w2)
        w1_clocks = [int(e["lamport_ts"]) for e in events_w1]
        w2_clocks = [int(e["lamport_ts"]) for e in events_w2]
        monotonic_w1 = all(w1_clocks[i] < w1_clocks[i + 1] for i in range(len(w1_clocks) - 1))
        monotonic_w2 = all(w2_clocks[i] < w2_clocks[i + 1] for i in range(len(w2_clocks) - 1))
        crdt_ok = (
            forward_res["count"] == expected_total
            and reverse_res["count"] == expected_total
            and fwd_keys == rev_keys
            and monotonic_w1
            and monotonic_w2
        )
        cases.append(
            SmokeCaseResult(
                case_id="crdt_lamport_multi_writer_merge",
                passed=crdt_ok,
                detail={
                    "merged_count": forward_res["count"],
                    "expected_count": expected_total,
                    "order_independent": fwd_keys == rev_keys,
                    "monotonic_writer_one": monotonic_w1,
                    "monotonic_writer_two": monotonic_w2,
                    "final_lamport_ts": forward_res["final_lamport_ts"],
                },
            )
        )

    passed_count = sum(1 for item in cases if item.passed)
    return SmokeReport(
        generated_dir=str(target),
        brain_id=str(runtime_cfg["brain_id"]),
        backend=str(runtime_cfg["backend"]),
        passed=passed_count == len(cases),
        cases_passed=passed_count,
        cases_total=len(cases),
        cases=tuple(cases),
    )


def write_smoke_report(report: SmokeReport, out_path: str | Path, indent: int) -> None:
    """Persist smoke test report JSON to out_path."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report.to_dict(), indent=indent) + "\n", encoding="utf-8")
