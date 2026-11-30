# 0003 Phase 1b dependencies and data-store calls

Date: 2026-11-30. Status: accepted.

New runtime dependencies beyond the stack in decision 0001:

- **PyYAML**: reads the YAML config files (`config/*.yaml`). The standard library has no YAML parser.
- **httpx**: HTTP client for source adapters. Its built-in `MockTransport` lets tests run without the network and without an extra mocking library.

Dev dependencies: pytest, hypothesis, ruff, pyright (already in the stack), and types-PyYAML (type stubs so pyright can check YAML code). Pyright is installed with its `nodejs` extra, a pinned Node LTS from PyPI, because the Node v26 on the dev machine crashes pyright.

Data-store calls recorded in ARCHITECTURE.md §4.4–4.6:

- A failed fetch for one source does not block a refresh; the snapshot is rebuilt from raw files on disk and the series is reported stale. A build or blocking-check failure publishes nothing.
- A snapshot is stale when the last refresh failed or it is older than `settings.stale_after_hours`.
- Holiday calendars are explicit date lists in `config/calendars/`, included in the snapshot id, instead of a calendar library.
- The curation code version is a hash of the curation source files, so it cannot be forgotten.
- Cross-check and quality thresholds live in `curation.yaml`, because they set the curated `quality` column and so belong in the snapshot id.
