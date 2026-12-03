"""Verify the updated Keras wheel against the official PyPI release digest."""

import hashlib
import json
import urllib.request
from pathlib import Path

root = Path(__file__).resolve().parents[1]
wheel = root / "tmp/gpu-wheels/keras-3.15.1-py3-none-any.whl"
with urllib.request.urlopen("https://pypi.org/pypi/keras/3.15.1/json", timeout=30) as response:
    release = json.load(response)
entry = next(item for item in release["urls"] if item["filename"] == wheel.name)
digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
assert digest == entry["digests"]["sha256"], "Keras wheel digest differs from PyPI"
result = {"filename": wheel.name, "sha256": digest, "url": entry["url"]}
(root / "tmp/gpu-wheels/keras_update_verified.json").write_text(
    json.dumps(result, indent=2) + "\n", encoding="utf-8"
)
print(f"Official Keras wheel SHA256 verified: {digest}")
