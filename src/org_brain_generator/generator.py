"""Workspace generator emitting self-contained runnable Org Brain packages."""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .blueprint import OrgBrainBlueprint
from .grid_runtime import ResolvedConfig, load_config

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


@dataclass(frozen=True)
class GeneratedWorkspace:
    """Summary of emitted artifacts for a generated Org Brain workspace."""

    out_dir: Path
    brain_id: str
    backend: str
    regime: str
    composable_axes: dict[str, str]
    files: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "out_dir": str(self.out_dir),
            "brain_id": self.brain_id,
            "backend": self.backend,
            "regime": self.regime,
            "composable_axes": dict(self.composable_axes),
            "file_count": len(self.files),
            "files": list(self.files),
        }


def _read_template(name: str) -> str:
    target = _TEMPLATES_DIR / name
    if not target.is_file():
        raise FileNotFoundError(f"Template not found: {target}")
    return target.read_text(encoding="utf-8")


def _write_json(path: Path, payload: Any, indent: int) -> None:
    path.write_text(json.dumps(payload, indent=indent, sort_keys=False) + "\n", encoding="utf-8")


def _collect_adapter_env_slots(bp: OrgBrainBlueprint, cfg: ResolvedConfig) -> dict[str, list[str]]:
    slot_map = dict(cfg.const("adapter_env_slots"))
    axes = bp.composable_axes()
    resolved: dict[str, list[str]] = {}
    for axis_name, chosen in axes.items():
        resolved[axis_name] = list(dict(slot_map.get(axis_name, {})).get(chosen, []))
    return resolved


def _render_sqlite_ddl(bp: OrgBrainBlueprint) -> str:
    parts = [
        f"-- SQLite FTS5 + SCD2 + Graph + CRDT schema for {bp.brain_id}.",
        "PRAGMA foreign_keys = ON;",
        "",
        "CREATE TABLE IF NOT EXISTS namespaces (",
        "    namespace TEXT PRIMARY KEY,",
        "    role TEXT NOT NULL CHECK (role IN ('tenant', 'commons', 'system')),",
        "    read_only INTEGER NOT NULL DEFAULT 0,",
        "    description TEXT NOT NULL",
        ");",
        "",
        "CREATE TABLE IF NOT EXISTS records (",
        "    record_id TEXT PRIMARY KEY,",
        "    namespace TEXT NOT NULL REFERENCES namespaces(namespace),",
        "    entity_key TEXT NOT NULL,",
        "    title TEXT NOT NULL,",
        "    body TEXT NOT NULL,",
        "    metadata_json TEXT NOT NULL DEFAULT '{}',",
        "    version INTEGER NOT NULL DEFAULT 1,",
        "    effective_from TEXT NOT NULL,",
        "    effective_to TEXT,",
        "    is_current INTEGER NOT NULL DEFAULT 1,",
        "    created_at TEXT NOT NULL,",
        "    writer_id TEXT NOT NULL",
        ");",
        "",
        "CREATE INDEX IF NOT EXISTS idx_records_ns_entity_current",
        "    ON records(namespace, entity_key, is_current);",
        "",
        "CREATE VIRTUAL TABLE IF NOT EXISTS records_fts USING fts5(",
        "    record_id UNINDEXED,",
        "    namespace UNINDEXED,",
        "    entity_key UNINDEXED,",
        "    title,",
        "    body,",
        "    tokenize = 'unicode61'",
        ");",
        "",
        "CREATE TABLE IF NOT EXISTS edges (",
        "    edge_id INTEGER PRIMARY KEY AUTOINCREMENT,",
        "    src_id TEXT NOT NULL,",
        "    dst_id TEXT NOT NULL,",
        "    relation TEXT NOT NULL,",
        "    namespace TEXT NOT NULL REFERENCES namespaces(namespace),",
        "    weight REAL NOT NULL DEFAULT 1.0,",
        "    effective_from TEXT NOT NULL,",
        "    effective_to TEXT,",
        "    is_current INTEGER NOT NULL DEFAULT 1",
        ");",
        "",
        "CREATE INDEX IF NOT EXISTS idx_edges_ns_src",
        "    ON edges(namespace, src_id, is_current);",
        "",
        "CREATE TABLE IF NOT EXISTS crdt_events (",
        "    event_id TEXT PRIMARY KEY,",
        "    namespace TEXT NOT NULL REFERENCES namespaces(namespace),",
        "    writer_id TEXT NOT NULL,",
        "    lamport_ts INTEGER NOT NULL,",
        "    entity_key TEXT NOT NULL,",
        "    op TEXT NOT NULL,",
        "    payload_json TEXT NOT NULL,",
        "    created_at TEXT NOT NULL,",
        "    UNIQUE(writer_id, lamport_ts, event_id)",
        ");",
        "",
        "CREATE INDEX IF NOT EXISTS idx_crdt_ns_clock",
        "    ON crdt_events(namespace, lamport_ts, writer_id, event_id);",
    ]
    if bp.storage.backend in {"edge_sql_object_kv", "libsql_turso", "qdrant_plus_sql"}:
        parts.extend(
            [
                "",
                "CREATE TABLE IF NOT EXISTS vector_refs (",
                "    ref_id TEXT PRIMARY KEY,",
                "    record_id TEXT NOT NULL REFERENCES records(record_id),",
                "    namespace TEXT NOT NULL REFERENCES namespaces(namespace),",
                "    index_prefix TEXT NOT NULL,",
                "    dimensions INTEGER NOT NULL",
                ");",
                "",
                "CREATE TABLE IF NOT EXISTS object_refs (",
                "    object_key TEXT PRIMARY KEY,",
                "    record_id TEXT NOT NULL REFERENCES records(record_id),",
                "    namespace TEXT NOT NULL REFERENCES namespaces(namespace),",
                "    content_sha256 TEXT NOT NULL",
                ");",
                "",
                "CREATE TABLE IF NOT EXISTS kv_flags (",
                "    flag_key TEXT PRIMARY KEY,",
                "    namespace TEXT NOT NULL,",
                "    flag_value TEXT NOT NULL,",
                "    updated_at TEXT NOT NULL",
                ");",
            ]
        )
    if bp.temporal.bitemporal_enabled or bp.temporal.verification_tables_enabled:
        parts.extend(
            [
                "",
                "CREATE TABLE IF NOT EXISTS source_lineage (",
                "    source_id TEXT PRIMARY KEY,",
                "    root_source_id TEXT NOT NULL,",
                "    namespace TEXT NOT NULL REFERENCES namespaces(namespace),",
                "    source_tier TEXT NOT NULL,",
                "    locator TEXT NOT NULL,",
                "    published_at TEXT NOT NULL,",
                "    received_at TEXT NOT NULL",
                ");",
                "",
                "CREATE TABLE IF NOT EXISTS claims (",
                "    claim_id TEXT PRIMARY KEY,",
                "    namespace TEXT NOT NULL REFERENCES namespaces(namespace),",
                "    entity_key TEXT NOT NULL,",
                "    predicate TEXT NOT NULL,",
                "    value_text TEXT NOT NULL,",
                "    as_of TEXT NOT NULL,",
                "    published_at TEXT NOT NULL,",
                "    received_at TEXT NOT NULL,",
                "    effective_from TEXT NOT NULL,",
                "    effective_to TEXT,",
                "    is_current INTEGER NOT NULL DEFAULT 1,",
                "    source_id TEXT NOT NULL REFERENCES source_lineage(source_id),",
                "    confidence_tier TEXT NOT NULL",
                ");",
                "",
                "CREATE INDEX IF NOT EXISTS idx_claims_ns_entity_pred",
                "    ON claims(namespace, entity_key, predicate, is_current);",
                "",
                "CREATE TABLE IF NOT EXISTS cannot_link (",
                "    constraint_id TEXT PRIMARY KEY,",
                "    namespace TEXT NOT NULL REFERENCES namespaces(namespace),",
                "    entity_a TEXT NOT NULL,",
                "    entity_b TEXT NOT NULL,",
                "    reason TEXT NOT NULL,",
                "    created_at TEXT NOT NULL,",
                "    UNIQUE(namespace, entity_a, entity_b)",
                ");",
            ]
        )
    return "\n".join(parts) + "\n"


def _render_postgres_ddl(bp: OrgBrainBlueprint) -> str:
    dims = bp.storage.vector_dimensions
    parts = [
        f"-- PostgreSQL + pgvector sovereign schema for {bp.brain_id}.",
        "CREATE EXTENSION IF NOT EXISTS vector;",
        "",
        "CREATE TABLE IF NOT EXISTS namespaces (",
        "    namespace TEXT PRIMARY KEY,",
        "    role TEXT NOT NULL CHECK (role IN ('tenant', 'commons', 'system')),",
        "    read_only BOOLEAN NOT NULL DEFAULT FALSE,",
        "    description TEXT NOT NULL",
        ");",
        "",
        "CREATE TABLE IF NOT EXISTS records (",
        "    record_id TEXT PRIMARY KEY,",
        "    namespace TEXT NOT NULL REFERENCES namespaces(namespace),",
        "    entity_key TEXT NOT NULL,",
        "    title TEXT NOT NULL,",
        "    body TEXT NOT NULL,",
        "    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,",
        "    search_tsv TSVECTOR GENERATED ALWAYS AS (",
        "        to_tsvector('english', coalesce(title, '') || ' ' || coalesce(body, ''))",
        "    ) STORED,",
        f"    embedding VECTOR({dims}),",
        "    version INTEGER NOT NULL DEFAULT 1,",
        "    effective_from TIMESTAMPTZ NOT NULL,",
        "    effective_to TIMESTAMPTZ,",
        "    is_current BOOLEAN NOT NULL DEFAULT TRUE,",
        "    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),",
        "    writer_id TEXT NOT NULL",
        ");",
        "",
        "CREATE INDEX IF NOT EXISTS idx_records_search_tsv ON records USING GIN (search_tsv);",
        "CREATE INDEX IF NOT EXISTS idx_records_ns_entity_current",
        "    ON records (namespace, entity_key, is_current);",
        "",
        "CREATE TABLE IF NOT EXISTS edges (",
        "    edge_id BIGSERIAL PRIMARY KEY,",
        "    src_id TEXT NOT NULL,",
        "    dst_id TEXT NOT NULL,",
        "    relation TEXT NOT NULL,",
        "    namespace TEXT NOT NULL REFERENCES namespaces(namespace),",
        "    weight DOUBLE PRECISION NOT NULL DEFAULT 1.0,",
        "    effective_from TIMESTAMPTZ NOT NULL,",
        "    effective_to TIMESTAMPTZ,",
        "    is_current BOOLEAN NOT NULL DEFAULT TRUE",
        ");",
        "",
        "CREATE TABLE IF NOT EXISTS crdt_events (",
        "    event_id TEXT PRIMARY KEY,",
        "    namespace TEXT NOT NULL REFERENCES namespaces(namespace),",
        "    writer_id TEXT NOT NULL,",
        "    lamport_ts BIGINT NOT NULL,",
        "    entity_key TEXT NOT NULL,",
        "    op TEXT NOT NULL,",
        "    payload_json JSONB NOT NULL,",
        "    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),",
        "    UNIQUE (writer_id, lamport_ts, event_id)",
        ");",
        "",
        "ALTER TABLE records ENABLE ROW LEVEL SECURITY;",
        "ALTER TABLE edges ENABLE ROW LEVEL SECURITY;",
        "ALTER TABLE crdt_events ENABLE ROW LEVEL SECURITY;",
        "",
        "CREATE POLICY records_tenant_isolation ON records",
        "    USING (namespace = current_setting('app.tenant_namespace', true) OR namespace = 'commons');",
        "CREATE POLICY edges_tenant_isolation ON edges",
        "    USING (namespace = current_setting('app.tenant_namespace', true) OR namespace = 'commons');",
        "CREATE POLICY crdt_tenant_isolation ON crdt_events",
        "    USING (namespace = current_setting('app.tenant_namespace', true));",
    ]
    return "\n".join(parts) + "\n"


def _render_recursive_graph_sql(bp: OrgBrainBlueprint) -> str:
    return "\n".join(
        [
            f"-- Cycle-safe recursive graph traversal query for {bp.brain_id}.",
            "-- Bind params: :start_id, :start_id, :max_hops, :tenant_namespace",
            "WITH RECURSIVE walk(node_id, depth, path, relation) AS (",
            "    SELECT :start_id, 0, '|' || :start_id || '|', 'root'",
            "    UNION ALL",
            "    SELECT",
            "        e.dst_id,",
            "        w.depth + 1,",
            "        w.path || e.dst_id || '|',",
            "        e.relation",
            "    FROM walk w",
            "    JOIN edges e ON e.src_id = w.node_id",
            "    WHERE e.is_current = 1",
            "      AND w.depth < :max_hops",
            "      AND (e.namespace = :tenant_namespace OR e.namespace = 'commons')",
            "      AND instr(w.path, '|' || e.dst_id || '|') = 0",
            ")",
            "SELECT node_id, MIN(depth) AS hops, path, relation",
            "FROM walk",
            "GROUP BY node_id",
            "ORDER BY hops, node_id;",
            "",
        ]
    )


def _render_discrepancy_sql(bp: OrgBrainBlueprint) -> str:
    return "\n".join(
        [
            f"-- Factual bitemporal discrepancy detection query for {bp.brain_id}.",
            "-- Reports record mismatches strictly without legal or subjective conclusions.",
            "SELECT",
            "    a.entity_key,",
            "    a.predicate,",
            "    a.claim_id AS claim_a,",
            "    a.value_text AS value_a,",
            "    a.as_of AS as_of_a,",
            "    a.source_id AS source_a,",
            "    b.claim_id AS claim_b,",
            "    b.value_text AS value_b,",
            "    b.as_of AS as_of_b,",
            "    b.source_id AS source_b",
            "FROM claims AS a",
            "JOIN claims AS b",
            "  ON a.entity_key = b.entity_key",
            " AND a.predicate = b.predicate",
            " AND a.claim_id < b.claim_id",
            " AND a.value_text <> b.value_text",
            "WHERE a.is_current = 1",
            "  AND b.is_current = 1",
            "  AND (a.namespace = :tenant_namespace OR a.namespace = 'commons')",
            "  AND (b.namespace = :tenant_namespace OR b.namespace = 'commons')",
            "ORDER BY a.entity_key, a.predicate, a.claim_id, b.claim_id;",
            "",
        ]
    )


def _build_runtime_config(bp: OrgBrainBlueprint, cfg: ResolvedConfig) -> dict[str, Any]:
    local_schema = (
        "local_smoke.sql" if bp.storage.backend != "sqlite_fts5_local" else "schema.sql"
    )
    return {
        "brain_id": bp.brain_id,
        "version": bp.version,
        "preset_kind": bp.preset_kind,
        "backend": bp.storage.backend,
        "composable_axes": bp.composable_axes(),
        "regime": cfg.regime,
        "local_schema_file": local_schema,
        "namespaces": [ns.to_dict() for ns in bp.namespaces],
        "max_ingest_bytes": int(cfg.param("max_ingest_bytes")),
        "default_search_limit": int(cfg.param("default_search_limit")),
        "max_search_limit": int(cfg.param("max_search_limit")),
        "default_query_hops": bp.graph.default_hops,
        "max_query_hops": bp.graph.max_hops,
        "default_effective_from": bp.temporal.default_effective_from,
        "scd2_enabled": bp.temporal.scd2_enabled,
        "bitemporal_enabled": bp.temporal.bitemporal_enabled,
        "verification_tables_enabled": bp.temporal.verification_tables_enabled,
        "crdt_enabled": bp.sync.crdt_enabled,
        "crdt_writers": list(bp.sync.writers),
        "secret_firewall": bp.security.secret_firewall,
        "tenant_isolation_mode": bp.security.tenant_isolation_mode,
        "handshake_and_auth": bp.security.handshake_and_auth,
        "allow_commons_fallback": bp.security.allow_commons_fallback,
        "api_key_slots": list(bp.security.api_key_slots),
        "embedding_slot": bp.embedding_slot.to_dict(),
        "inference": bp.inference.to_dict(),
        "secret_patterns": list(cfg.const("secret_patterns")),
        "synonyms": {k: list(v) for k, v in sorted(bp.synonyms.items())},
    }


def _build_handshake_contract(bp: OrgBrainBlueprint, cfg: ResolvedConfig) -> dict[str, Any]:
    adapter_slots = _collect_adapter_env_slots(bp, cfg)
    all_slots = sorted(
        {
            *bp.security.api_key_slots,
            *(slot for values in adapter_slots.values() for slot in values),
        }
    )
    return {
        "schema_id": str(cfg.const("handshake_contract_schema_id")),
        "brain_id": bp.brain_id,
        "protocol_mode": bp.security.handshake_and_auth,
        "protocol_version": str(cfg.const("handshake_protocol_version")),
        "headers": {
            "tenant_namespace": str(cfg.const("handshake_namespace_header")),
            "handshake_version": str(cfg.const("handshake_version_header")),
        },
        "clamped_bounds": {
            "max_ingest_bytes": int(cfg.param("max_ingest_bytes")),
            "default_search_limit": int(cfg.param("default_search_limit")),
            "max_search_limit": int(cfg.param("max_search_limit")),
            "max_query_hops": bp.graph.max_hops,
            "vector_dimensions": bp.storage.vector_dimensions,
        },
        "security_invariants": {
            "secret_firewall_required": bp.security.secret_firewall,
            "tenant_isolation_mode": bp.security.tenant_isolation_mode,
            "commons_read_only": bp.commons_namespaces(),
            "local_inference_fallback": False,
            "fallback_on_missing_token": bp.inference.fallback_on_missing_token,
        },
        "required_env_slots_names_only": all_slots,
    }


def _render_provider_adapters_md(bp: OrgBrainBlueprint, cfg: ResolvedConfig) -> str:
    adapter_slots = _collect_adapter_env_slots(bp, cfg)
    axes = bp.composable_axes()
    rows = []
    for axis_name, selected in axes.items():
        slots = adapter_slots.get(axis_name, [])
        slot_str = ", ".join(f"`{name}`" for name in slots) if slots else "none (local/deterministic)"
        rows.append(f"| `{axis_name}` | `{selected}` | {slot_str} |")

    return "\n".join(
        [
            f"# PROVIDER_ADAPTERS.md ({bp.brain_id})",
            "",
            "All provider credentials are referenced strictly by environment-variable slot names only. Zero inline secret values are stored in this workspace.",
            "",
            "## Composable Adapter Selection",
            "",
            "| Axis | Selected Adapter | Env-Var Slots (Names Only) |",
            "| --- | --- | --- |",
            *rows,
            "",
            "## Cloud-First Routing Order (Zero Local Daemon Fallback)",
            "",
            "1. Run deterministic metadata, SQLite/SQL lexical FTS, and exact graph lookups first.",
            f"2. If configured (`{bp.embedding_slot.backend}`), resolve embedding tokens solely from env slots; never probe local loopback model daemons.",
            f"3. If configured (`{bp.inference.provider}`), invoke the managed/cloud HTTPS provider slot only when its env-var token slot is present.",
            f"4. When a cloud token slot is absent, fail closed or degrade deterministically to `{bp.inference.fallback_on_missing_token}`.",
            "5. Screen every payload through `secret_check` before storage, embedding, or queue dispatch.",
            "",
        ]
    )


def _build_plugin_manifest(bp: OrgBrainBlueprint, cfg: ResolvedConfig) -> dict[str, Any]:
    mapping = dict(cfg.const("manifest_mapping"))
    backend_meta = dict(mapping[bp.storage.backend])
    adapter_slots = _collect_adapter_env_slots(bp, cfg)
    secret_slots = sorted(
        {
            *bp.security.api_key_slots,
            *(slot for values in adapter_slots.values() for slot in values),
        }
    )
    capabilities = [
        "fts5_search",
        "scd2_history",
        "recursive_graph_cte",
        "tenant_partition_isolation",
        "secret_firewall",
        "crdt_lamport_sync",
    ]
    if bp.storage.vector_index:
        capabilities.append("vector_index_partitioning")
    if bp.temporal.bitemporal_enabled:
        capabilities.append("bitemporal_claims")
    return {
        "schema_id": str(cfg.const("plugin_manifest_schema_id")),
        "plugin_id": bp.brain_id,
        "version": bp.version,
        "family": str(backend_meta["family"]),
        "capabilities": capabilities,
        "runtime_target": str(backend_meta["runtime_target"]),
        "data_backend_compat": list(backend_meta["data_backend_compat"]),
        "license_tier": str(cfg.const("plugin_license_tier")),
        "config_grid_axes": list(cfg.const("plugin_config_grid_axes")),
        "health_probe": str(cfg.const("plugin_health_probe")),
        "secret_env_slots": secret_slots,
    }


def _build_mcp_tools(bp: OrgBrainBlueprint) -> dict[str, Any]:
    tools = [
        {
            "name": "brain_ingest",
            "description": "Screen payload with the secret firewall and ingest a record into a validated namespace.",
            "input_schema": {
                "type": "object",
                "required": ["namespace", "entity_key", "title", "body"],
                "properties": {
                    "namespace": {"type": "string"},
                    "entity_key": {"type": "string"},
                    "title": {"type": "string"},
                    "body": {"type": "string"},
                },
            },
        },
        {
            "name": "brain_search_fts",
            "description": "Search tenant records plus optional read-only commons using parameterized isolation clauses.",
            "input_schema": {
                "type": "object",
                "required": ["namespace", "query"],
                "properties": {
                    "namespace": {"type": "string"},
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                    "include_commons": {"type": "boolean"},
                },
            },
        },
        {
            "name": "brain_traverse_graph",
            "description": "Traverse entity edges with cycle-safe recursive CTE hop bounding.",
            "input_schema": {
                "type": "object",
                "required": ["namespace", "start_id"],
                "properties": {
                    "namespace": {"type": "string"},
                    "start_id": {"type": "string"},
                    "max_hops": {"type": "integer"},
                },
            },
        },
        {
            "name": "brain_scd2_upsert",
            "description": "Close the prior active version and insert a new current SCD2 row.",
            "input_schema": {
                "type": "object",
                "required": ["namespace", "entity_key", "title", "body"],
                "properties": {
                    "namespace": {"type": "string"},
                    "entity_key": {"type": "string"},
                    "title": {"type": "string"},
                    "body": {"type": "string"},
                    "effective_at": {"type": "string"},
                },
            },
        },
        {
            "name": "brain_append_crdt_event",
            "description": "Append an idempotent Lamport-ordered event for multi-writer deterministic merging.",
            "input_schema": {
                "type": "object",
                "required": ["namespace", "writer_id", "entity_key", "op", "payload"],
                "properties": {
                    "namespace": {"type": "string"},
                    "writer_id": {"type": "string"},
                    "entity_key": {"type": "string"},
                    "op": {"type": "string"},
                    "payload": {"type": "object"},
                },
            },
        },
        {
            "name": "brain_secret_check",
            "description": "Verify text or structured payloads contain no credential-shaped strings.",
            "input_schema": {
                "type": "object",
                "required": ["payload"],
                "properties": {"payload": {}},
            },
        },
    ]
    if bp.temporal.bitemporal_enabled or bp.temporal.verification_tables_enabled:
        tools.append(
            {
                "name": "brain_find_discrepancies",
                "description": "List factual record mismatches across overlapping active bitemporal claims.",
                "input_schema": {
                    "type": "object",
                    "required": ["namespace"],
                    "properties": {"namespace": {"type": "string"}},
                },
            }
        )
    return {
        "schema_id": "universal.mcp_tools.v1",
        "brain_id": bp.brain_id,
        "tools": tools,
    }


def _render_generated_skill_md(bp: OrgBrainBlueprint) -> str:
    ns_list = ", ".join(f"`{ns.name}` ({ns.role})" for ns in bp.namespaces)
    return "\n".join(
        [
            "---",
            f"name: {bp.brain_id}",
            f"description: Generated Org Brain workspace ({bp.storage.backend}) with strict tenant isolation, SCD2 history, cycle-safe graph traversal, CRDT Lamport sync, and secret firewall enforcement.",
            "---",
            "",
            f"# {bp.brain_id}",
            "",
            bp.description,
            "",
            "## Namespaces",
            "",
            f"Declared partitions: {ns_list}.",
            "",
            "## Composable Stack",
            "",
            f"- `storage_backend`: `{bp.storage.backend}`",
            f"- `graph_backend`: `{bp.graph.backend}`",
            f"- `embedding_backend`: `{bp.embedding_slot.backend}`",
            f"- `inference_provider`: `{bp.inference.provider}`",
            f"- `queue_backend`: `{bp.sync.queue_backend}`",
            f"- `handshake_and_auth`: `{bp.security.handshake_and_auth}`",
            "",
            "## Runtime Commands",
            "",
            "```bash",
            "python3 brain_runtime.py health",
            "python3 brain_runtime.py init --db ./brain.sqlite",
            "python3 brain_runtime.py ingest --db ./brain.sqlite --namespace tenant_alpha --entity-key ent_one --title \"Sample\" --body \"Sample record\"",
            "python3 brain_runtime.py search --db ./brain.sqlite --namespace tenant_alpha --query \"sample\"",
            "python3 brain_runtime.py traverse --db ./brain.sqlite --namespace tenant_alpha --start-id node_alpha",
            "```",
            "",
            "## Guardrails",
            "",
            "- Never bypass parameterized namespace isolation clauses when querying records, edges, or claims.",
            "- Never disable the secret firewall or store inline credentials inside blueprint or runtime files.",
            "- Treat `commons` partitions as read-only for normal tenant writes.",
            "- Local inference fallback is disabled (`local_inference_fallback: false`).",
            "",
        ]
    )


def _render_agents_md(bp: OrgBrainBlueprint) -> str:
    return "\n".join(
        [
            f"# AGENTS.md ({bp.brain_id})",
            "",
            "## Operating Contract",
            "",
            f"- Storage backend: `{bp.storage.backend}`",
            f"- Graph backend: `{bp.graph.backend}`",
            f"- Embedding backend: `{bp.embedding_slot.backend}`",
            f"- Inference provider: `{bp.inference.provider}` (missing token fallback: `{bp.inference.fallback_on_missing_token}`)",
            f"- Queue backend: `{bp.sync.queue_backend}`",
            f"- Handshake/auth mode: `{bp.security.handshake_and_auth}`",
            f"- Isolation mode: `{bp.security.tenant_isolation_mode}`",
            f"- Graph traversal max hops: `{bp.graph.max_hops}` (cycle-safe required)",
            "- Always invoke `brain_runtime.py` or parameterized queries that enforce tenant namespace scoping.",
            "- Screen all untrusted payloads through `secret_check` before storage or queue emission.",
            "- Keep all API tokens and passwords strictly in env-var slots documented in `PROVIDER_ADAPTERS.md` and `handshake_contract.json`.",
            "",
        ]
    )


def _render_readme_md(bp: OrgBrainBlueprint, files: list[str]) -> str:
    rows = [f"| `{name}` | Generated workspace artifact |" for name in sorted(files)]
    return "\n".join(
        [
            f"# {bp.brain_id}",
            "",
            bp.description,
            "",
            "License: MIT",
            "",
            "## Quickstart",
            "",
            "```bash",
            "python3 brain_runtime.py health",
            "python3 brain_runtime.py init --db ./brain.sqlite",
            "python3 brain_runtime.py search --db ./brain.sqlite --namespace tenant_alpha --query \"record\"",
            "```",
            "",
            "## Artifacts",
            "",
            "| File | Role |",
            "| --- | --- |",
            *rows,
            "",
        ]
    )


def _render_template(template_name: str, replacements: dict[str, str]) -> str:
    content = _read_template(template_name)
    for key, value in replacements.items():
        content = content.replace(key, value)
    return content


def generate_workspace(
    blueprint: OrgBrainBlueprint,
    out_dir: str | Path,
    cfg: ResolvedConfig | None = None,
    regime: str | None = None,
) -> GeneratedWorkspace:
    """Emit a complete, self-contained runnable Org Brain workspace."""
    active_cfg = cfg or load_config(regime=regime)
    indent = int(active_cfg.const("json_indent"))
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    emitted: list[str] = []

    def emit_text(rel_name: str, text: str, executable: bool = False) -> None:
        dest = target / rel_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
        if executable:
            mode = dest.stat().st_mode
            os.chmod(dest, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        emitted.append(rel_name)

    def emit_json(rel_name: str, payload: Any) -> None:
        dest = target / rel_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        _write_json(dest, payload, indent=indent)
        emitted.append(rel_name)

    emit_json("blueprint.json", blueprint.to_dict())
    emit_json("runtime_config.json", _build_runtime_config(blueprint, active_cfg))
    emit_json("plugin_manifest.json", _build_plugin_manifest(blueprint, active_cfg))
    emit_json("handshake_contract.json", _build_handshake_contract(blueprint, active_cfg))
    emit_json("mcp_tools.json", _build_mcp_tools(blueprint))
    emit_text("PROVIDER_ADAPTERS.md", _render_provider_adapters_md(blueprint, active_cfg))

    if blueprint.storage.backend == "postgres_pgvector":
        emit_text("schema.sql", _render_postgres_ddl(blueprint))
        emit_text("local_smoke.sql", _render_sqlite_ddl(blueprint))
    elif blueprint.storage.backend != "sqlite_fts5_local":
        emit_text("schema.sql", _render_sqlite_ddl(blueprint))
        emit_text("local_smoke.sql", _render_sqlite_ddl(blueprint))
    else:
        emit_text("schema.sql", _render_sqlite_ddl(blueprint))

    emit_text("queries.sql", _render_recursive_graph_sql(blueprint))
    emit_text("brain_runtime.py", _read_template("brain_runtime.py.tmpl"))
    emit_text("SKILL.md", _render_generated_skill_md(blueprint))
    emit_text("AGENTS.md", _render_agents_md(blueprint))

    replacements = {
        "__BRAIN_ID__": blueprint.brain_id,
        "__DB_PORT__": str(blueprint.storage.db_port),
        "__VECTOR_DIMENSIONS__": str(blueprint.storage.vector_dimensions),
        "__QUEUE_BATCH_SIZE__": str(blueprint.storage.queue_batch_size),
        "__RETRY_COUNT__": str(int(active_cfg.param("default_retry_count"))),
        "__DEFAULT_TTL_SECONDS__": str(int(active_cfg.param("default_ttl_seconds"))),
        "__MAX_INGEST_BYTES__": str(int(active_cfg.param("max_ingest_bytes"))),
        "__DEFAULT_SEARCH_LIMIT__": str(int(active_cfg.param("default_search_limit"))),
        "__BACKUP_RETENTION_DAYS__": str(blueprint.storage.backup_retention_days),
        "__TENANT_NAMESPACES_JSON__": json.dumps(blueprint.tenant_namespaces()),
        "__COMMONS_NAMESPACES_JSON__": json.dumps(blueprint.commons_namespaces()),
        "__API_KEY_SLOTS_JSON__": json.dumps(list(blueprint.security.api_key_slots)),
    }

    if blueprint.storage.backend == "edge_sql_object_kv":
        emit_text(
            "wrangler_template.jsonc",
            _render_template("wrangler_template.jsonc.tmpl", replacements),
        )
        emit_text("worker.ts", _render_template("worker.ts.tmpl", replacements))
        emit_json(
            "vector_index_spec.json",
            {
                "index_name": f"{blueprint.brain_id}-vectors",
                "dimensions": blueprint.storage.vector_dimensions,
                "metric": "cosine",
                "partition_strategy": "namespace_prefix",
                "namespaces": [ns.name for ns in blueprint.namespaces],
            },
        )
        emit_json(
            "object_landing_layout.json",
            {
                "bucket_name": f"{blueprint.brain_id}-landing",
                "prefix_template": "raw/{namespace}/{year}/{month}/{record_id}.json",
                "commons_prefix": "commons/published/",
            },
        )
        emit_json(
            "kv_flag_map.json",
            {
                "secret_firewall_enabled": blueprint.security.secret_firewall,
                "tenant_isolation_mode": blueprint.security.tenant_isolation_mode,
                "local_inference_fallback": False,
                "default_ttl_seconds": int(active_cfg.param("default_ttl_seconds")),
            },
        )
        emit_json(
            "ingest_queue_config.json",
            {
                "queue_name": f"{blueprint.brain_id}-ingest",
                "queue_backend": blueprint.sync.queue_backend,
                "max_batch_size": blueprint.storage.queue_batch_size,
                "max_retries": int(active_cfg.param("default_retry_count")),
                "dead_letter_queue": f"{blueprint.brain_id}-dlq",
            },
        )
        emit_json(
            "embedding_slot_config.json",
            blueprint.embedding_slot.to_dict(),
        )

    if blueprint.storage.backend == "postgres_pgvector":
        emit_text(
            "docker-compose.yml",
            _render_template("docker-compose.yml.tmpl", replacements),
        )
        emit_text("recursive_graph.sql", _render_recursive_graph_sql(blueprint))
        emit_text(
            "backup.sh",
            _render_template("backup.sh.tmpl", replacements),
            executable=True,
        )

    if blueprint.storage.backend == "libsql_turso":
        emit_json(
            "replica_sync_config.json",
            {
                "storage_backend": blueprint.storage.backend,
                "sync_strategy": blueprint.sync.strategy,
                "queue_backend": blueprint.sync.queue_backend,
                "url_env_slot": "LIBSQL_DATABASE_URL",
                "token_env_slot": "LIBSQL_AUTH_TOKEN",
            },
        )

    if blueprint.storage.backend == "qdrant_plus_sql":
        emit_json(
            "vector_store_config.json",
            {
                "storage_backend": blueprint.storage.backend,
                "dimensions": blueprint.storage.vector_dimensions,
                "endpoint_env_slot": "QDRANT_ENDPOINT_URL",
                "token_env_slot": "QDRANT_API_KEY",
                "sql_dsn_env_slot": "SQL_STORE_DSN",
            },
        )

    if blueprint.preset_kind == "multi_tenant_agency_fleet":
        emit_json(
            "crdt_event_log_spec.json",
            {
                "strategy": blueprint.sync.strategy,
                "ordering_tuple": ["lamport_ts", "writer_id", "event_id"],
                "writers": list(blueprint.sync.writers),
                "append_only": True,
                "idempotent_merge": True,
            },
        )
        emit_json(
            "api_key_slot_manifest.json",
            {
                "schema_id": "universal.api_key_slot_manifest.v1",
                "names_only": True,
                "slots": list(blueprint.security.api_key_slots),
            },
        )
        emit_json(
            "tenant_isolation_policy.json",
            {
                "mode": blueprint.security.tenant_isolation_mode,
                "tenants": blueprint.tenant_namespaces(),
                "commons_read_only": blueprint.commons_namespaces(),
            },
        )

    if blueprint.preset_kind == "hybrid_local_plus_edge_sync":
        emit_json(
            "hybrid_sync_manifest.json",
            {
                "local_mirror_schema": "local_smoke.sql",
                "edge_hub_schema": "schema.sql",
                "sync_strategy": blueprint.sync.strategy,
                "queue_backend": blueprint.sync.queue_backend,
                "writers": list(blueprint.sync.writers),
                "handshake_protocol": blueprint.security.handshake_and_auth,
            },
        )

    if blueprint.preset_kind == "zero_llm_airgapped_catalog":
        emit_json(
            "airgap_policy.json",
            {
                "outbound_network_allowed": False,
                "api_key_slots_required": False,
                "embedding_backend": blueprint.embedding_slot.backend,
                "inference_provider": blueprint.inference.provider,
                "local_inference_fallback": False,
            },
        )

    if blueprint.temporal.bitemporal_enabled or blueprint.temporal.verification_tables_enabled:
        emit_text("discrepancy_query.sql", _render_discrepancy_sql(blueprint))
        emit_json(
            "bitemporal_contract.json",
            {
                "bitemporal_columns": [
                    "as_of",
                    "published_at",
                    "received_at",
                    "effective_from",
                    "effective_to",
                    "is_current",
                ],
                "lineage_table": "source_lineage",
                "cannot_link_table": "cannot_link",
                "discrepancy_judgment": "none_factual_only",
            },
        )

    readme_files = [*emitted, "README.md"]
    emit_text("README.md", _render_readme_md(blueprint, readme_files))

    return GeneratedWorkspace(
        out_dir=target,
        brain_id=blueprint.brain_id,
        backend=blueprint.storage.backend,
        regime=active_cfg.regime,
        composable_axes=blueprint.composable_axes(),
        files=tuple(sorted(emitted)),
    )
