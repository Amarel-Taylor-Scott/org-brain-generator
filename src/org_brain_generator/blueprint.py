"""Typed declarative blueprint schema, composable axis validator, and preset loaders."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .gates import DomainAgnosticNamingGate, SecretFirewallGate
from .grid_runtime import ResolvedConfig, load_config, resolve_presets_dir


class BlueprintValidationError(ValueError):
    """Raised when an OrgBrainBlueprint JSON payload or axis combo fails validation."""


@dataclass(frozen=True)
class StorageSpec:
    backend: str
    vector_index: bool
    object_store: bool
    kv_cache: bool
    task_queue: bool
    db_port: int
    vector_dimensions: int
    backup_retention_days: int
    queue_batch_size: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "vector_index": self.vector_index,
            "object_store": self.object_store,
            "kv_cache": self.kv_cache,
            "task_queue": self.task_queue,
            "db_port": self.db_port,
            "vector_dimensions": self.vector_dimensions,
            "backup_retention_days": self.backup_retention_days,
            "queue_batch_size": self.queue_batch_size,
        }


@dataclass(frozen=True)
class NamespaceSpec:
    name: str
    role: str
    read_only: bool
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "read_only": self.read_only,
            "description": self.description,
        }


@dataclass(frozen=True)
class GraphSpec:
    enabled: bool
    backend: str
    default_hops: int
    max_hops: int
    cycle_safe: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "backend": self.backend,
            "default_hops": self.default_hops,
            "max_hops": self.max_hops,
            "cycle_safe": self.cycle_safe,
        }


@dataclass(frozen=True)
class TemporalSpec:
    scd2_enabled: bool
    bitemporal_enabled: bool
    verification_tables_enabled: bool
    default_effective_from: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "scd2_enabled": self.scd2_enabled,
            "bitemporal_enabled": self.bitemporal_enabled,
            "verification_tables_enabled": self.verification_tables_enabled,
            "default_effective_from": self.default_effective_from,
        }


@dataclass(frozen=True)
class SyncSpec:
    crdt_enabled: bool
    strategy: str
    queue_backend: str
    writers: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "crdt_enabled": self.crdt_enabled,
            "strategy": self.strategy,
            "queue_backend": self.queue_backend,
            "writers": list(self.writers),
        }


@dataclass(frozen=True)
class SecuritySpec:
    secret_firewall: bool
    tenant_isolation_mode: str
    handshake_and_auth: str
    api_key_slots: tuple[str, ...]
    allow_commons_fallback: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "secret_firewall": self.secret_firewall,
            "tenant_isolation_mode": self.tenant_isolation_mode,
            "handshake_and_auth": self.handshake_and_auth,
            "api_key_slots": list(self.api_key_slots),
            "allow_commons_fallback": self.allow_commons_fallback,
        }


@dataclass(frozen=True)
class EmbeddingSlotSpec:
    mode: str
    backend: str
    provider_env_slot: str
    endpoint_env_slot: str
    local_inference_fallback: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "backend": self.backend,
            "provider_env_slot": self.provider_env_slot,
            "endpoint_env_slot": self.endpoint_env_slot,
            "local_inference_fallback": self.local_inference_fallback,
        }


@dataclass(frozen=True)
class InferenceSpec:
    provider: str
    api_key_env_slot: str
    endpoint_env_slot: str
    fallback_on_missing_token: str
    local_inference_fallback: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "api_key_env_slot": self.api_key_env_slot,
            "endpoint_env_slot": self.endpoint_env_slot,
            "fallback_on_missing_token": self.fallback_on_missing_token,
            "local_inference_fallback": self.local_inference_fallback,
        }


@dataclass(frozen=True)
class OrgBrainBlueprint:
    schema_id: str
    brain_id: str
    version: str
    preset_kind: str
    description: str
    storage: StorageSpec
    namespaces: tuple[NamespaceSpec, ...]
    graph: GraphSpec
    temporal: TemporalSpec
    sync: SyncSpec
    security: SecuritySpec
    embedding_slot: EmbeddingSlotSpec
    inference: InferenceSpec
    synonyms: dict[str, tuple[str, ...]]

    @property
    def storage_backend(self) -> str:
        return self.storage.backend

    @property
    def graph_backend(self) -> str:
        return self.graph.backend

    @property
    def embedding_backend(self) -> str:
        return self.embedding_slot.backend

    @property
    def inference_provider(self) -> str:
        return self.inference.provider

    @property
    def queue_backend(self) -> str:
        return self.sync.queue_backend

    @property
    def handshake_and_auth(self) -> str:
        return self.security.handshake_and_auth

    def tenant_namespaces(self) -> list[str]:
        return [ns.name for ns in self.namespaces if ns.role == "tenant"]

    def commons_namespaces(self) -> list[str]:
        return [ns.name for ns in self.namespaces if ns.role == "commons"]

    def composable_axes(self) -> dict[str, str]:
        return {
            "storage_backend": self.storage.backend,
            "graph_backend": self.graph.backend,
            "embedding_backend": self.embedding_slot.backend,
            "inference_provider": self.inference.provider,
            "queue_backend": self.sync.queue_backend,
            "handshake_and_auth": self.security.handshake_and_auth,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_id": self.schema_id,
            "brain_id": self.brain_id,
            "version": self.version,
            "preset_kind": self.preset_kind,
            "description": self.description,
            "storage": self.storage.to_dict(),
            "namespaces": [ns.to_dict() for ns in self.namespaces],
            "graph": self.graph.to_dict(),
            "temporal": self.temporal.to_dict(),
            "sync": self.sync.to_dict(),
            "security": self.security.to_dict(),
            "embedding_slot": self.embedding_slot.to_dict(),
            "inference": self.inference.to_dict(),
            "synonyms": {k: list(v) for k, v in sorted(self.synonyms.items())},
        }


def _require_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BlueprintValidationError(f"Field '{label}' must be a non-empty string")
    return value.strip()


def _require_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise BlueprintValidationError(f"Field '{label}' must be a boolean")
    return value


def _require_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BlueprintValidationError(f"Field '{label}' must be an integer")
    return value


def _require_obj(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise BlueprintValidationError(f"Field '{label}' must be a JSON object")
    return value


def _require_str_list(value: Any, label: str, allow_empty: bool = False) -> list[str]:
    if not isinstance(value, list):
        raise BlueprintValidationError(f"Field '{label}' must be a list of strings")
    if not allow_empty and not value:
        raise BlueprintValidationError(f"Field '{label}' must not be empty")
    return [_require_str(entry, label) for entry in value]


def check_combo_compatibility(
    storage_backend: str,
    graph_backend: str,
    embedding_backend: str,
    inference_provider: str,
    queue_backend: str,
    handshake_and_auth: str,
    preset_kind: str = "custom",
    cfg: ResolvedConfig | None = None,
    regime: str | None = None,
) -> list[str]:
    """Return a list of compatibility violations for a 6-axis stack combination."""
    active_cfg = cfg or load_config(regime=regime)
    rules = dict(active_cfg.const("compatibility_rules"))
    errors: list[str] = []

    external_storage = set(rules["external_storage_backends"])
    external_queues = set(rules["external_queue_backends"])
    loopback_disallowed_presets = set(rules["loopback_disallowed_presets"])
    graph_matrix = dict(rules["graph_storage_matrix"])

    allowed_storage_for_graph = set(graph_matrix.get(graph_backend, []))
    if storage_backend not in allowed_storage_for_graph:
        errors.append(
            f"Incompatible graph_backend '{graph_backend}' with storage_backend '{storage_backend}'"
        )

    if handshake_and_auth == "none_loopback":
        if not bool(active_cfg.param("allow_loopback_auth")):
            errors.append(
                f"handshake_and_auth 'none_loopback' is disallowed under regime '{active_cfg.regime}'"
            )
        if storage_backend in external_storage:
            errors.append(
                f"handshake_and_auth 'none_loopback' cannot be used with external storage_backend '{storage_backend}'"
            )
        if queue_backend in external_queues:
            errors.append(
                f"handshake_and_auth 'none_loopback' cannot be used with external queue_backend '{queue_backend}'"
            )
        if preset_kind in loopback_disallowed_presets:
            errors.append(
                f"handshake_and_auth 'none_loopback' is disallowed for preset_kind '{preset_kind}'"
            )
        if embedding_backend in set(rules["cloud_embedding_backends"]):
            errors.append(
                f"handshake_and_auth 'none_loopback' cannot pair with cloud embedding_backend '{embedding_backend}'"
            )
        if inference_provider in set(rules["cloud_inference_providers"]):
            errors.append(
                f"handshake_and_auth 'none_loopback' cannot pair with cloud inference_provider '{inference_provider}'"
            )

    return errors


def apply_blueprint_overrides(
    raw: dict[str, Any],
    storage_backend: str | None = None,
    graph_backend: str | None = None,
    embedding_backend: str | None = None,
    inference_provider: str | None = None,
    queue_backend: str | None = None,
    handshake_and_auth: str | None = None,
    cfg: ResolvedConfig | None = None,
) -> dict[str, Any]:
    """Return a copied blueprint dict with requested composable-axis overrides applied."""
    active_cfg = cfg or load_config()
    updated = copy.deepcopy(raw)
    rules = dict(active_cfg.const("compatibility_rules"))

    if storage_backend is not None:
        updated.setdefault("storage", {})["backend"] = storage_backend
    if graph_backend is not None:
        updated.setdefault("graph", {})["backend"] = graph_backend
    if embedding_backend is not None:
        embed = updated.setdefault("embedding_slot", {})
        embed["backend"] = embedding_backend
        if embedding_backend == "deterministic_lexical_only":
            embed["mode"] = "none"
        elif embedding_backend == "precomputed_vector_import":
            embed["mode"] = "precomputed_import"
        else:
            embed["mode"] = "cloud_api_slot"
    if inference_provider is not None:
        inf = updated.setdefault("inference", {})
        inf["provider"] = inference_provider
        inf["fallback_on_missing_token"] = str(rules["required_inference_fallback"])
        inf["local_inference_fallback"] = False
    if queue_backend is not None:
        updated.setdefault("sync", {})["queue_backend"] = queue_backend
    if handshake_and_auth is not None:
        updated.setdefault("security", {})["handshake_and_auth"] = handshake_and_auth
    return updated


def validate_blueprint(
    raw: dict[str, Any],
    cfg: ResolvedConfig | None = None,
    regime: str | None = None,
) -> OrgBrainBlueprint:
    """Validate a raw dict against universal.org_brain_blueprint.v1 and active grid regime."""
    active_cfg = cfg or load_config(regime=regime)
    root = _require_obj(raw, "blueprint")

    required_fields = list(active_cfg.const("required_blueprint_fields"))
    missing = [key for key in required_fields if key not in root]
    if missing:
        raise BlueprintValidationError(
            f"Blueprint missing required field(s): {', '.join(missing)}"
        )

    expected_schema = str(active_cfg.const("blueprint_schema_id"))
    schema_id = _require_str(root["schema_id"], "schema_id")
    if schema_id != expected_schema:
        raise BlueprintValidationError(
            f"Expected schema_id '{expected_schema}', got '{schema_id}'"
        )

    ident_re = re.compile(str(active_cfg.const("identifier_regex")))
    ns_re = re.compile(str(active_cfg.const("namespace_regex")))
    semver_re = re.compile(str(active_cfg.const("semver_regex")))
    env_slot_re = re.compile(str(active_cfg.const("env_slot_regex")))
    local_inf_re = re.compile(str(active_cfg.const("disallowed_local_inference_pattern")))

    brain_id = _require_str(root["brain_id"], "brain_id")
    if not ident_re.match(brain_id):
        raise BlueprintValidationError(f"Invalid brain_id '{brain_id}'")

    version = _require_str(root["version"], "version")
    if not semver_re.match(version):
        raise BlueprintValidationError(f"Invalid version '{version}'")

    preset_kind = _require_str(root["preset_kind"], "preset_kind")
    valid_presets = set(active_cfg.const("valid_preset_kinds"))
    if preset_kind not in valid_presets:
        raise BlueprintValidationError(
            f"Invalid preset_kind '{preset_kind}'. Expected one of {sorted(valid_presets)}"
        )

    description = _require_str(root["description"], "description")
    serialized = json.dumps(root, sort_keys=True)

    # Disallow local loopback inference daemon endpoints fail-closed.
    if local_inf_re.search(serialized):
        raise BlueprintValidationError(
            "Blueprint references disallowed local inference endpoint"
        )

    # Security firewall scan on the entire raw blueprint.
    secret_result = SecretFirewallGate(active_cfg.grid).scan_payload(root, location=brain_id)
    if not secret_result.passed:
        raise BlueprintValidationError(
            f"Blueprint blocked by secret firewall: {secret_result.findings[0].message}"
        )

    # Domain-agnostic naming scan on the entire raw blueprint.
    naming_result = DomainAgnosticNamingGate(active_cfg.grid).scan_text(
        serialized, location=brain_id
    )
    if not naming_result.passed:
        raise BlueprintValidationError(
            f"Blueprint violated domain-agnostic naming gate: {naming_result.findings[0].message}"
        )

    # Storage validation
    raw_storage = _require_obj(root["storage"], "storage")
    for req in active_cfg.const("required_storage_fields"):
        if req not in raw_storage:
            raise BlueprintValidationError(f"storage missing required field '{req}'")
    storage_backend = _require_str(raw_storage["backend"], "storage.backend")
    valid_storage = set(active_cfg.const("valid_storage_backends"))
    if storage_backend not in valid_storage:
        raise BlueprintValidationError(
            f"Invalid storage.backend '{storage_backend}'. Expected one of {sorted(valid_storage)}"
        )
    db_port = _require_int(raw_storage["db_port"], "storage.db_port")
    if not active_cfg.grid.axes["default_db_port"].bounds.contains(db_port):
        raise BlueprintValidationError(f"storage.db_port {db_port} is outside allowed bounds")
    vector_dimensions = _require_int(
        raw_storage.get("vector_dimensions", active_cfg.param("vector_dimensions")),
        "storage.vector_dimensions",
    )
    if not active_cfg.grid.axes["vector_dimensions"].bounds.contains(vector_dimensions):
        raise BlueprintValidationError(
            f"storage.vector_dimensions {vector_dimensions} is not in allowed grid choices"
        )
    backup_retention = _require_int(
        raw_storage.get("backup_retention_days", active_cfg.param("backup_retention_days")),
        "storage.backup_retention_days",
    )
    if not active_cfg.grid.axes["backup_retention_days"].bounds.contains(backup_retention):
        raise BlueprintValidationError(
            f"storage.backup_retention_days {backup_retention} is out of grid bounds"
        )
    queue_batch_size = _require_int(
        raw_storage.get("queue_batch_size", active_cfg.param("queue_batch_size")),
        "storage.queue_batch_size",
    )
    if not active_cfg.grid.axes["queue_batch_size"].bounds.contains(queue_batch_size):
        raise BlueprintValidationError(
            f"storage.queue_batch_size {queue_batch_size} is out of grid bounds"
        )
    storage = StorageSpec(
        backend=storage_backend,
        vector_index=_require_bool(raw_storage["vector_index"], "storage.vector_index"),
        object_store=_require_bool(raw_storage["object_store"], "storage.object_store"),
        kv_cache=_require_bool(raw_storage["kv_cache"], "storage.kv_cache"),
        task_queue=_require_bool(raw_storage["task_queue"], "storage.task_queue"),
        db_port=db_port,
        vector_dimensions=vector_dimensions,
        backup_retention_days=backup_retention,
        queue_batch_size=queue_batch_size,
    )

    # Namespaces validation
    raw_namespaces = root["namespaces"]
    if not isinstance(raw_namespaces, list) or not raw_namespaces:
        raise BlueprintValidationError("namespaces must be a non-empty list")
    min_ns = int(active_cfg.param("min_namespaces"))
    max_ns = int(active_cfg.param("max_namespaces"))
    if len(raw_namespaces) < min_ns or len(raw_namespaces) > max_ns:
        raise BlueprintValidationError(
            f"Namespace count {len(raw_namespaces)} outside regime range [{min_ns}, {max_ns}]"
        )
    valid_roles = set(active_cfg.const("valid_namespace_roles"))
    req_ns_fields = list(active_cfg.const("required_namespace_fields"))
    seen_ns: set[str] = set()
    parsed_ns: list[NamespaceSpec] = []
    require_ro_commons = bool(active_cfg.param("require_read_only_commons"))
    for idx, entry in enumerate(raw_namespaces):
        obj = _require_obj(entry, f"namespaces[{idx}]")
        for req in req_ns_fields:
            if req not in obj:
                raise BlueprintValidationError(f"namespaces[{idx}] missing '{req}'")
        name = _require_str(obj["name"], f"namespaces[{idx}].name")
        if not ns_re.match(name):
            raise BlueprintValidationError(f"Invalid namespace name '{name}'")
        if name in seen_ns:
            raise BlueprintValidationError(f"Duplicate namespace '{name}'")
        seen_ns.add(name)
        role = _require_str(obj["role"], f"namespaces[{idx}].role")
        if role not in valid_roles:
            raise BlueprintValidationError(
                f"Invalid role '{role}' on namespace '{name}'. Expected {sorted(valid_roles)}"
            )
        read_only = _require_bool(obj["read_only"], f"namespaces[{idx}].read_only")
        if role == "commons" and require_ro_commons and not read_only:
            raise BlueprintValidationError(
                f"Commons namespace '{name}' must have read_only=true under regime '{active_cfg.regime}'"
            )
        ns_desc = _require_str(obj["description"], f"namespaces[{idx}].description")
        parsed_ns.append(
            NamespaceSpec(name=name, role=role, read_only=read_only, description=ns_desc)
        )

    tenant_count = sum(1 for item in parsed_ns if item.role == "tenant")
    if tenant_count < 1:
        raise BlueprintValidationError("At least one namespace with role='tenant' is required")

    # Graph validation
    raw_graph = _require_obj(root["graph"], "graph")
    graph_backend = _require_str(raw_graph["backend"], "graph.backend")
    valid_graphs = set(active_cfg.const("valid_graph_backends"))
    if graph_backend not in valid_graphs:
        raise BlueprintValidationError(
            f"Invalid graph.backend '{graph_backend}'. Expected one of {sorted(valid_graphs)}"
        )
    max_hops_cap = int(active_cfg.param("max_query_hops"))
    default_hops = _require_int(raw_graph["default_hops"], "graph.default_hops")
    max_hops = _require_int(raw_graph["max_hops"], "graph.max_hops")
    if default_hops < 1 or max_hops < default_hops:
        raise BlueprintValidationError("graph hops must satisfy 1 <= default_hops <= max_hops")
    if max_hops > max_hops_cap:
        raise BlueprintValidationError(
            f"graph.max_hops {max_hops} exceeds regime limit ({max_hops_cap})"
        )
    graph = GraphSpec(
        enabled=_require_bool(raw_graph["enabled"], "graph.enabled"),
        backend=graph_backend,
        default_hops=default_hops,
        max_hops=max_hops,
        cycle_safe=_require_bool(raw_graph["cycle_safe"], "graph.cycle_safe"),
    )
    if graph.enabled and not graph.cycle_safe:
        raise BlueprintValidationError("graph.cycle_safe must be true when graph is enabled")

    # Temporal validation
    raw_temporal = _require_obj(root["temporal"], "temporal")
    temporal = TemporalSpec(
        scd2_enabled=_require_bool(raw_temporal["scd2_enabled"], "temporal.scd2_enabled"),
        bitemporal_enabled=_require_bool(
            raw_temporal["bitemporal_enabled"], "temporal.bitemporal_enabled"
        ),
        verification_tables_enabled=_require_bool(
            raw_temporal.get("verification_tables_enabled", False),
            "temporal.verification_tables_enabled",
        ),
        default_effective_from=_require_str(
            raw_temporal.get("default_effective_from", active_cfg.const("default_effective_from")),
            "temporal.default_effective_from",
        ),
    )

    # Sync / queue validation
    raw_sync = _require_obj(root["sync"], "sync")
    strategy = _require_str(raw_sync["strategy"], "sync.strategy")
    valid_strategies = set(active_cfg.const("valid_crdt_strategies"))
    if strategy not in valid_strategies:
        raise BlueprintValidationError(
            f"Invalid sync.strategy '{strategy}'. Expected {sorted(valid_strategies)}"
        )
    queue_backend = _require_str(raw_sync["queue_backend"], "sync.queue_backend")
    valid_queues = set(active_cfg.const("valid_queue_backends"))
    if queue_backend not in valid_queues:
        raise BlueprintValidationError(
            f"Invalid sync.queue_backend '{queue_backend}'. Expected one of {sorted(valid_queues)}"
        )
    writers = _require_str_list(raw_sync["writers"], "sync.writers", allow_empty=False)
    sync = SyncSpec(
        crdt_enabled=_require_bool(raw_sync["crdt_enabled"], "sync.crdt_enabled"),
        strategy=strategy,
        queue_backend=queue_backend,
        writers=tuple(writers),
    )

    # Security / auth validation
    raw_sec = _require_obj(root["security"], "security")
    secret_firewall = _require_bool(raw_sec["secret_firewall"], "security.secret_firewall")
    if bool(active_cfg.param("require_secret_firewall")) and not secret_firewall:
        raise BlueprintValidationError(
            f"security.secret_firewall must be true under regime '{active_cfg.regime}'"
        )
    isolation_mode = _require_str(raw_sec["tenant_isolation_mode"], "security.tenant_isolation_mode")
    valid_isolation = set(active_cfg.const("valid_isolation_modes"))
    if isolation_mode not in valid_isolation:
        raise BlueprintValidationError(
            f"Invalid tenant_isolation_mode '{isolation_mode}'. Expected {sorted(valid_isolation)}"
        )
    handshake_and_auth = _require_str(raw_sec["handshake_and_auth"], "security.handshake_and_auth")
    valid_auth = set(active_cfg.const("valid_handshake_and_auth"))
    if handshake_and_auth not in valid_auth:
        raise BlueprintValidationError(
            f"Invalid security.handshake_and_auth '{handshake_and_auth}'. Expected {sorted(valid_auth)}"
        )
    api_key_slots = _require_str_list(
        raw_sec.get("api_key_slots", []), "security.api_key_slots", allow_empty=True
    )
    max_slots = int(active_cfg.param("max_api_key_slots"))
    if len(api_key_slots) > max_slots:
        raise BlueprintValidationError(
            f"security.api_key_slots count {len(api_key_slots)} exceeds max_api_key_slots ({max_slots})"
        )
    for slot in api_key_slots:
        if "=" in slot or ":" in slot or not env_slot_re.match(slot):
            raise BlueprintValidationError(
                f"Invalid api_key_slots entry '{slot}': env variable names only"
            )
    security = SecuritySpec(
        secret_firewall=secret_firewall,
        tenant_isolation_mode=isolation_mode,
        handshake_and_auth=handshake_and_auth,
        api_key_slots=tuple(api_key_slots),
        allow_commons_fallback=_require_bool(
            raw_sec.get("allow_commons_fallback", active_cfg.param("allow_commons_fallback")),
            "security.allow_commons_fallback",
        ),
    )

    # Embedding slot validation
    raw_embed = _require_obj(root["embedding_slot"], "embedding_slot")
    embed_mode = _require_str(raw_embed["mode"], "embedding_slot.mode")
    valid_embed_modes = set(active_cfg.const("valid_embedding_modes"))
    if embed_mode not in valid_embed_modes:
        raise BlueprintValidationError(
            f"Invalid embedding_slot.mode '{embed_mode}'. Expected {sorted(valid_embed_modes)}"
        )
    embed_backend = _require_str(raw_embed["backend"], "embedding_slot.backend")
    valid_embed_backends = set(active_cfg.const("valid_embedding_backends"))
    if embed_backend not in valid_embed_backends:
        raise BlueprintValidationError(
            f"Invalid embedding_slot.backend '{embed_backend}'. Expected {sorted(valid_embed_backends)}"
        )
    provider_slot = _require_str(
        raw_embed["provider_env_slot"], "embedding_slot.provider_env_slot"
    )
    endpoint_slot = _require_str(
        raw_embed["endpoint_env_slot"], "embedding_slot.endpoint_env_slot"
    )
    for slot in (provider_slot, endpoint_slot):
        if "=" in slot or ":" in slot or not env_slot_re.match(slot):
            raise BlueprintValidationError(
                f"Invalid embedding env slot '{slot}': env variable names only"
            )
    embed_local_fallback = _require_bool(
        raw_embed["local_inference_fallback"], "embedding_slot.local_inference_fallback"
    )
    if bool(active_cfg.param("forbid_local_inference")) and embed_local_fallback:
        raise BlueprintValidationError(
            "embedding_slot.local_inference_fallback must be false (zero local inference fallback)"
        )
    embedding_slot = EmbeddingSlotSpec(
        mode=embed_mode,
        backend=embed_backend,
        provider_env_slot=provider_slot,
        endpoint_env_slot=endpoint_slot,
        local_inference_fallback=embed_local_fallback,
    )

    # Inference provider validation (strict cloud-first / deterministic-zero-llm only).
    raw_inf = _require_obj(root["inference"], "inference")
    inf_provider = _require_str(raw_inf["provider"], "inference.provider")
    valid_inf = set(active_cfg.const("valid_inference_providers"))
    if inf_provider not in valid_inf:
        raise BlueprintValidationError(
            f"Invalid inference.provider '{inf_provider}'. Expected {sorted(valid_inf)}"
        )
    inf_key_slot = _require_str(raw_inf["api_key_env_slot"], "inference.api_key_env_slot")
    inf_ep_slot = _require_str(raw_inf["endpoint_env_slot"], "inference.endpoint_env_slot")
    for slot in (inf_key_slot, inf_ep_slot):
        if "=" in slot or ":" in slot or not env_slot_re.match(slot):
            raise BlueprintValidationError(
                f"Invalid inference env slot '{slot}': env variable names only"
            )
    rules = dict(active_cfg.const("compatibility_rules"))
    required_fallback = str(rules["required_inference_fallback"])
    fallback_mode = _require_str(
        raw_inf["fallback_on_missing_token"], "inference.fallback_on_missing_token"
    )
    if fallback_mode != required_fallback:
        raise BlueprintValidationError(
            f"inference.fallback_on_missing_token must be '{required_fallback}', got '{fallback_mode}'"
        )
    inf_local_fallback = _require_bool(
        raw_inf["local_inference_fallback"], "inference.local_inference_fallback"
    )
    if bool(active_cfg.param("forbid_local_inference")) and inf_local_fallback:
        raise BlueprintValidationError(
            "inference.local_inference_fallback must be false (zero local inference fallback)"
        )
    inference = InferenceSpec(
        provider=inf_provider,
        api_key_env_slot=inf_key_slot,
        endpoint_env_slot=inf_ep_slot,
        fallback_on_missing_token=fallback_mode,
        local_inference_fallback=inf_local_fallback,
    )

    # Cross-axis compatibility enforcement.
    combo_errors = check_combo_compatibility(
        storage_backend=storage.backend,
        graph_backend=graph.backend,
        embedding_backend=embedding_slot.backend,
        inference_provider=inference.provider,
        queue_backend=sync.queue_backend,
        handshake_and_auth=security.handshake_and_auth,
        preset_kind=preset_kind,
        cfg=active_cfg,
    )
    if combo_errors:
        raise BlueprintValidationError("; ".join(combo_errors))

    # Optional synonyms
    raw_synonyms = root.get("synonyms", {})
    if not isinstance(raw_synonyms, dict):
        raise BlueprintValidationError("synonyms must be a JSON object")
    synonyms: dict[str, tuple[str, ...]] = {}
    for key, val in raw_synonyms.items():
        clean_key = _require_str(key, "synonyms key").lower()
        terms = _require_str_list(val, f"synonyms.{clean_key}", allow_empty=True)
        synonyms[clean_key] = tuple(term.lower() for term in terms)

    return OrgBrainBlueprint(
        schema_id=schema_id,
        brain_id=brain_id,
        version=version,
        preset_kind=preset_kind,
        description=description,
        storage=storage,
        namespaces=tuple(parsed_ns),
        graph=graph,
        temporal=temporal,
        sync=sync,
        security=security,
        embedding_slot=embedding_slot,
        inference=inference,
        synonyms=synonyms,
    )


def load_blueprint(
    path: str | Path,
    cfg: ResolvedConfig | None = None,
    regime: str | None = None,
) -> OrgBrainBlueprint:
    """Load and validate an OrgBrainBlueprint JSON file."""
    target = Path(path)
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BlueprintValidationError(f"Failed to read blueprint {target}: {exc}") from exc
    return validate_blueprint(raw, cfg=cfg, regime=regime)


def list_presets(cfg: ResolvedConfig | None = None) -> list[dict[str, Any]]:
    """Return metadata summaries for all built-in preset blueprints."""
    active_cfg = cfg or load_config()
    baseline_cfg = active_cfg.grid.resolve_regime(active_cfg.grid.default_regime)
    presets_dir = resolve_presets_dir()
    summaries: list[dict[str, Any]] = []
    for preset_name in list(active_cfg.const("preset_names")):
        path = presets_dir / f"{preset_name}.json"
        if not path.is_file():
            raise BlueprintValidationError(f"Built-in preset file missing: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        bp = validate_blueprint(raw, cfg=baseline_cfg)
        regime_ok = True
        regime_error = ""
        if active_cfg.regime != baseline_cfg.regime:
            try:
                validate_blueprint(raw, cfg=active_cfg)
            except BlueprintValidationError as exc:
                regime_ok = False
                regime_error = str(exc)
        summaries.append(
            {
                "preset": preset_name,
                "brain_id": bp.brain_id,
                "description": bp.description,
                "namespaces": [ns.name for ns in bp.namespaces],
                "bitemporal_enabled": bp.temporal.bitemporal_enabled,
                "compatible_with_regime": regime_ok,
                "regime_error": regime_error,
                **bp.composable_axes(),
            }
        )
    return copy.deepcopy(summaries)


def load_preset_raw(
    preset_name: str,
    cfg: ResolvedConfig | None = None,
    regime: str | None = None,
) -> dict[str, Any]:
    """Load raw JSON dict for a named built-in preset."""
    active_cfg = cfg or load_config(regime=regime)
    valid_names = list(active_cfg.const("preset_names"))
    if preset_name not in valid_names:
        raise BlueprintValidationError(
            f"Unknown preset '{preset_name}'. Available: {', '.join(valid_names)}"
        )
    path = resolve_presets_dir() / f"{preset_name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_preset(
    preset_name: str,
    cfg: ResolvedConfig | None = None,
    regime: str | None = None,
) -> OrgBrainBlueprint:
    """Load and validate a named built-in preset blueprint."""
    active_cfg = cfg or load_config(regime=regime)
    return validate_blueprint(load_preset_raw(preset_name, cfg=active_cfg), cfg=active_cfg)


def list_matrix_combos(
    cfg: ResolvedConfig | None = None,
    regime: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Inspect composable axis choices and representative valid vs rejected combinations."""
    active_cfg = cfg or load_config(regime=regime)
    display_cap = (
        int(limit)
        if limit is not None
        else int(active_cfg.const("max_matrix_combos_display"))
    )
    storages = list(active_cfg.const("valid_storage_backends"))
    graphs = list(active_cfg.const("valid_graph_backends"))
    embeddings = list(active_cfg.const("valid_embedding_backends"))
    inferences = list(active_cfg.const("valid_inference_providers"))
    queues = list(active_cfg.const("valid_queue_backends"))
    auths = list(active_cfg.const("valid_handshake_and_auth"))

    total_space = (
        len(storages)
        * len(graphs)
        * len(embeddings)
        * len(inferences)
        * len(queues)
        * len(auths)
    )
    valid_samples: list[dict[str, Any]] = []
    rejected_samples: list[dict[str, Any]] = []

    for storage in storages:
        for graph in graphs:
            for auth in auths:
                queue = (
                    "inline_sync"
                    if storage == "sqlite_fts5_local"
                    else "edge_async_queue_dlq"
                )
                embed = (
                    "deterministic_lexical_only"
                    if auth == "none_loopback"
                    else "cloud_api_embed"
                )
                inf = (
                    "deterministic_zero_llm"
                    if auth == "none_loopback"
                    else "cloud_frontier_api_slot"
                )
                issues = check_combo_compatibility(
                    storage_backend=storage,
                    graph_backend=graph,
                    embedding_backend=embed,
                    inference_provider=inf,
                    queue_backend=queue,
                    handshake_and_auth=auth,
                    preset_kind="custom",
                    cfg=active_cfg,
                )
                entry = {
                    "storage_backend": storage,
                    "graph_backend": graph,
                    "embedding_backend": embed,
                    "inference_provider": inf,
                    "queue_backend": queue,
                    "handshake_and_auth": auth,
                }
                if not issues and len(valid_samples) < display_cap:
                    valid_samples.append(entry)
                elif issues and len(rejected_samples) < display_cap:
                    rejected_samples.append({**entry, "reasons": issues})

    return {
        "regime": active_cfg.regime,
        "axes": {
            "storage_backend": storages,
            "graph_backend": graphs,
            "embedding_backend": embeddings,
            "inference_provider": inferences,
            "queue_backend": queues,
            "handshake_and_auth": auths,
        },
        "total_cartesian_space": total_space,
        "valid_samples": valid_samples,
        "rejected_samples": rejected_samples,
        "presets": list_presets(cfg=active_cfg),
    }
