# Changelog

All notable changes to `geo-rails` are documented in this file.

## [v0.2.0] - 2026-12-25

### Packaging & CI
- Fixed editable and wheel builds by declaring `[build-system]` (`setuptools>=68`) and restricting package discovery to `geo_rails*` (excluding `demo*`, `docs*`, `scripts*`, `skills*`, and `tests*`).
- Added MIT `LICENSE` and package metadata.
- Hardened `.github/workflows/ci.yml` with `permissions: contents: read`, weekly scheduled runs, and `geo-rails --help` / `geo-rails-index --help` CLI smoke checks.

### Proof Gate, Retrieval & Tool Resilience
- Hardened deterministic proof gate (`_detective_gate.py`) to block exact/near-duplicate self-matches, enforce corroborated visual locks and rival checks, and preserve uncalibrated heuristic status on the evidence ledger (`evidence_bayes.py`).
- Added local MegaLoc visual retrieval with calibrated similarity gating (`DEFAULT_MIN_SIMILARITY = 0.10`) and exact float32 memmap caching (`reference_index.py`, `_reference_cache.py`).
- Bounded Turn-0 intake, detective batches, and Overpass mirror stalls with wall-clock deadlines (`_detective_deadline.py`, `overpass_intersect.py`), added Esri `sat_grid` fallback, and hardened reverse-search / indoor / crop filters.

### Evaluation Hygiene & Portability
- Replaced machine-specific default data/model/tool paths with configurable environment variables (`GEO_RAILS_DATA_DIR`, `GEO_RAILS_MODELS_DIR`, `GEO_RAILS_TOOLS_DIR`, `GEO_LLM_ROLES_PATH`, `GEO_RAILS_ROOMPRINTS_PATH`) and standard `~/.config/geo_rails` defaults.
- Consolidated verified development-set and frozen-holdout evaluation metrics (including Wilson 95% confidence intervals and abstention accounting) into [`docs/EVALUATION.md`](docs/EVALUATION.md).
- Removed internal planning specs from the repository root and scrubbed personal paths from documentation and history.
