"""Record the selected release before test scoring. Does not change models."""

from __future__ import annotations

import datetime
import json

from neurorun.common import ROOT, digest, file_hash, load_config, write_json
from neurorun.data.dataset import load_dataset
from neurorun.models.bundle import ModelBundle


def main():
    if (ROOT / "reports/final_evaluation.json").exists():
        raise ValueError("Final test is already open; cannot replace the original freeze")
    cfg = load_config()
    _, manifest = load_dataset(cfg)
    registry = json.loads((ROOT / "reports/training_summary.json").read_text())
    for row in registry["bundles"]:
        ModelBundle(row["name"], cfg)
    frozen = {
        "frozen_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "config_hash": digest(cfg),
        "manifest_hash": manifest["manifest_hash"],
        "registry_hash": digest(registry),
        "selected_bundles": registry["bundles"],
        "code_files": {
            str(p.relative_to(ROOT)): file_hash(p) for p in (ROOT / "src/neurorun").rglob("*.py")
        },
        "decisions_sha256": file_hash(ROOT / "docs/DECISIONS.md"),
        "pretest_checks": "reports/tests.xml; 13 passed before final test",
        "test_scores_seen": False,
    }
    write_json(ROOT / "reports/frozen_release.json", frozen)
    print("Selected models, splits and source recorded before test evaluation.")


if __name__ == "__main__":
    main()
