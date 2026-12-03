"""Restore nine official checkpoints with pinned commit and recorded SHA256."""

import concurrent.futures
import hashlib
import json
import urllib.request
from pathlib import Path

from neurorun.common import ROOT

manifest = json.loads((ROOT / "references/atcnet_sources.json").read_text(encoding="utf-8"))
destination = ROOT / "artifacts/models/v3"
destination.mkdir(parents=True, exist_ok=True)


def fetch(item):
    filename = Path(item["path"]).name
    subject = int(filename.removeprefix("subject-").removesuffix(".h5"))
    path = destination / f"atcnet_A{subject:02d}.h5"
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]:
        return
    with urllib.request.urlopen(item["url"], timeout=90) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != item["sha256"]:
        raise ValueError("Upstream checkpoint SHA256 mismatch")
    path.write_bytes(payload)
    print(f"Restored {path.name}", flush=True)


with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
    list(executor.map(fetch, [f for f in manifest["files"] if f["path"].endswith(".h5")]))
print("All nine unchanged official checkpoints verified", flush=True)
