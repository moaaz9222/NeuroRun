"""Verified resumable PyPI downloads for the offline Windows demo environment."""

import concurrent.futures
import hashlib
import importlib.metadata
import json
import socket
import time
import urllib.request
from pathlib import Path

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

root = Path("tmp/dependencies")
root.mkdir(parents=True, exist_ok=True)
supported = set(sys_tags())
resolve = socket.getaddrinfo
addresses = {
    host: resolve(host, 443, socket.AF_INET, socket.SOCK_STREAM)
    for host in ("pypi.org", "files.pythonhosted.org")
}


def cached_resolve(host, port, *args, **kwargs):
    return (
        addresses[host]
        if host in addresses and port == 443
        else resolve(host, port, *args, **kwargs)
    )


socket.getaddrinfo = cached_resolve
packages = {
    "absl-py": "2.5.1",
    "astunparse": "1.6.3",
    "flatbuffers": "25.12.19",
    "gast": "0.7.0",
    "google-pasta": "0.2.0",
    "libclang": "18.1.1",
    "opt-einsum": "3.4.0",
    "termcolor": "3.3.0",
    "wrapt": "2.5.0",
    "grpcio": "1.84.0",
    "tensorboard": "2.20.0",
    "keras": "3.15.1",
    "h5py": "3.16.0",
    "ml-dtypes": "0.6.0",
    "wheel": "0.48.0",
    "setuptools": "84.0.0",
    "markdown": "3.11",
    "tensorboard-data-server": "0.7.2",
    "werkzeug": "3.1.9",
    "rich": "15.0.0",
    "namex": "0.1.0",
    "optree": "0.20.0",
    "markdown-it-py": "4.2.0",
    "mdurl": "0.1.2",
}


def fetch_json(url):
    for attempt in range(10):
        try:
            return json.load(urllib.request.urlopen(url, timeout=20))
        except Exception:
            if attempt == 9:
                raise
            time.sleep(1)


def package_download(pair):
    package, version = pair
    try:
        if importlib.metadata.version(package) == version:
            return
    except importlib.metadata.PackageNotFoundError:
        pass
    info = fetch_json(f"https://pypi.org/pypi/{package}/{version}/json")
    item = next(
        x
        for x in info["urls"]
        if x["filename"].endswith(".whl") and parse_wheel_filename(x["filename"])[3] & supported
    )
    target = root / item["filename"]
    if (
        target.exists()
        and hashlib.sha256(target.read_bytes()).hexdigest() == item["digests"]["sha256"]
    ):
        return
    data = []
    chunk = 1024 * 1024
    for index, start in enumerate(range(0, item["size"], chunk)):
        end = min(start + chunk, item["size"])
        part = root / f"{package}-{version}-part-{index:03d}"
        if not part.exists() or part.stat().st_size != end - start:
            for attempt in range(10):
                try:
                    req = urllib.request.Request(
                        item["url"], headers={"Range": f"bytes={start}-{end - 1}"}
                    )
                    with urllib.request.urlopen(req, timeout=20) as response:
                        block = response.read()
                    if len(block) != end - start:
                        raise ValueError("Unexpected range length")
                    part.write_bytes(block)
                    break
                except Exception:
                    if attempt == 9:
                        raise
                    time.sleep(1)
        data.append(part.read_bytes())
    payload = b"".join(data)
    if hashlib.sha256(payload).hexdigest() != item["digests"]["sha256"]:
        raise ValueError(f"Invalid PyPI SHA256: {package}")
    target.write_bytes(payload)
    print(f"Verified {package} {version}: {len(payload) / 1e6:.1f} MB", flush=True)


with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
    list(executor.map(package_download, packages.items()))
print("Offline deep-model dependency wheels ready", flush=True)
