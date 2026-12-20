# Open-Core Model: Build Your Own Org Brain (MIT) vs. Teleion Labs Managed SaaS

This repository packages the **free, MIT-licensed, zero-lock-in engine** so any team or engineer can build, inspect, test, and self-host an analog-epistemic organizational brain with full control of storage, embeddings, graph, inference, and verification gates.

**Teleion Labs SaaS** runs the exact same open data contracts, `0..100` analog grids, and tenant isolation primitives as a **zero-infrastructure managed service**, so organizations get the full operating system without hiring a staff engineer to deploy, sync, supervise, calibrate, and secure it.

| Capability | Open-Source (`org-brain-generator`, MIT) | Teleion Labs Managed SaaS |
| :--- | :--- | :--- |
| Declarative blueprint & workspace generator (`7` presets, `6` composable axes) | Included (free, self-hosted) | Included (guided UI + presets) |
| Analog `0..100` epistemic engine (`10` dimension sets, `70` axes, dual-channel contentions, echo collapse, Pareto ranking) | Included (MIT stdlib) | Managed with live calibration dashboards |
| `12` reusable question sets (`96` questions) & `24` dual-channel analog labels (`5` facets) | Included (JSON packs, extensible) | Managed marketplace + org-specific packs |
| Offline deterministic Blake2b hash embeddings (`256`-dim) & swappable cloud slot config | Included (air-gapped ready) | Managed vector/hybrid indexes + auto re-embed |
| Hard fail-closed invariants (secret firewall, tenant fences, `cannot_link`, AST gates) | Included (local tests & CLI) | Enforced continuously across edge workers |
| Managed edge SQL/Vector/Graph/Queue hosting, DNS, TLS, and multi-region backups | Self-managed | Fully managed (zero DevOps) |
| Connectors (cloud drives, repos, mail, issue trackers, webhooks) & continuous sync | DIY via generated adapter slots | Turnkey OAuth/IAM connectors & schedulers |
| `24/7` supervisor daemons, drift detection, Brier/ECE recalibration alerts, multi-writer CRDT reconciliation | DIY cron/systemd | Fully operated with SLA & receipts |
| SSO, org-wide RBAC/ABAC vaults, cross-team audit trails, and enterprise onboarding | Self-managed | Included in Pro / Team / Enterprise |

## Quickstart (Open-Source Self-Hosted, Zero Dependencies)

```bash
# 1. Inspect declared 0-100 dimension sets and 12 reusable question sets
org-brain-generator analog-dimensions
org-brain-generator analog-question-sets

# 2. Generate a runnable local SQLite Org Brain workspace
org-brain-generator generate --preset solo_local_sqlite --out-dir ./my_org_brain
org-brain-generator smoke-test ./my_org_brain

# 3. Tag any record analogly (0-100 dual-channel labels + facet ambiguity + question routing)
org-brain-generator analog-tag record.json --regime strict_audit
```

## Migration Path (Zero Lock-In)

1. Start free with `org-brain-generator` locally or on your own cloud account.
2. Adopt the JSON grid schemas (`universal.analog_epistemic_grid.v1`, `universal.analog_question_sets.v1`, `universal.analog_label_taxonomy.v1`, `universal.embedding_router_grid.v1`).
3. Move to Teleion Labs Managed SaaS whenever operating connectors, edge storage, vector pipelines, backups, and `24/7` supervisor loops stops being the highest-leverage use of your engineering team, or export straight back to self-hosted SQLite/Postgres at any time.
