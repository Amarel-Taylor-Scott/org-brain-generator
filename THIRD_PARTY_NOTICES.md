# Third-Party Notices

This package (`org-brain-generator`) declares **zero third-party runtime dependencies** (`Python 3.10+` standard library only).

## Development & CI Tooling (Not Bundled in Distribution Wheels)

- `pytest` (MIT License) - executed externally during test runs and CI.
- `setuptools` (MIT License) - build backend specified in `pyproject.toml`.
- `actions/checkout` (MIT License) and `actions/setup-python` (MIT License) - referenced by pinned commit SHA in `.github/workflows/ci.yml`.

## Optional External Provider Slots (Env-Var Names Only)

No third-party SDKs, credentials, or client libraries are bundled. Blueprint templates emit environment-variable slot names only so operators can connect their own licensed services (edge SQL/vector, OpenAI-compatible APIs, cloud IAM foundation endpoints, or self-hosted Postgres/Qdrant/LibSQL deployments) under each provider's own terms.

## Upstream Rights Reminder

Users who ingest third-party documents, open-source repositories, or datasets into a generated Org Brain remain responsible for retaining upstream copyright notices, license compliance, privacy consents, and quotation/citation attribution.
