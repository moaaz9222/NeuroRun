# Preparation status

Date: 2026-10-10.

Historical preparation snapshot. Full implementation, data, models and verification
are now complete; see `docs/DELIVERY_STATUS.md`. Unstarted work below describes
the original preparation milestone only.

- Plan, scope, decisions, initial config and source review: created.
- Project package and environment-check script: created.
- Virtual environment: created at .venv with Python 3.12.14.
- Core imports: passed for all 11 checked distributions including NeuroRun.
- Pygame headless rendering: passed; no GUI window was opened.
- pip check: passed; no broken requirements found.
- Ruff checks for src/ and scripts/: passed.
- Dependency lock: requirements-lock.txt, 64 exact distribution versions.
- Selected pinned reference snapshots: prepared; 19 toolkit files and 8 game files.
- Toolkit commit: b2f7c9ad69068c88b5dde9e81280c82398c7a47b.
- Game commit: 650880ced0311f3d8eea8fdfd1f942906493fc9b.
- Source manifest and per-file SHA-256 hashes: references/upstream_sources.json.
- Source integrity: verified all 27 reference files against saved SHA-256 hashes.
- Config preflight: 480 samples per epoch; declared run/subject sets disjoint;
  personal cohort entirely inside future cross-subject training cohort.
- EEG download and data validation: not started.
- Training, game integration and final test evaluation: not started.

Preparation is complete. The next implementation task is DATA-01, followed by
DATA-02 and DATA-03. No scientific pipeline or trained game demo is implemented
yet. Config preflight checks do not substitute for future dataset leakage tests.

Machine-readable evidence: reports/environment_check.json and
reports/preparation_check.json. Fresh-environment reproduction and a 10-minute
integrated EEG/game run are release checks, not completed preparation checks.
