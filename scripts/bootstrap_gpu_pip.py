"""Install verified official pip into the WSL venv without changing Ubuntu packages."""

import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

root = Path(__file__).resolve().parents[1]
destination = root / "tmp/dependencies/pip-25.2-py3-none-any.whl"
destination.parent.mkdir(parents=True, exist_ok=True)
with urllib.request.urlopen("https://pypi.org/pypi/pip/25.2/json", timeout=90) as response:
    metadata = json.load(response)
wheel = next(item for item in metadata["urls"] if item["filename"] == destination.name)
if not destination.exists():
    with urllib.request.urlopen(wheel["url"], timeout=90) as response:
        destination.write_bytes(response.read())
if hashlib.sha256(destination.read_bytes()).hexdigest() != wheel["digests"]["sha256"]:
    raise ValueError("pip wheel SHA256 differs from official PyPI metadata")
environment = dict(os.environ, PYTHONPATH=str(destination))
subprocess.run(
    [sys.executable, "-m", "pip", "install", "--no-deps", str(destination)],
    env=environment,
    check=True,
)
