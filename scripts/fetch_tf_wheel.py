"""Range-download the official PyPI wheel and verify its published SHA256."""

import concurrent.futures
import hashlib
import json
import socket
import time
import urllib.request
from pathlib import Path

root = Path("tmp/dependencies")
root.mkdir(parents=True, exist_ok=True)
# Resolve once using IPv4; repeated parallel DNS lookups were failing on this host.
resolve = socket.getaddrinfo
addresses = {}
for hostname in ("pypi.org", "files.pythonhosted.org"):
    for attempt in range(10):
        try:
            addresses[hostname] = resolve(hostname, 443, socket.AF_INET, socket.SOCK_STREAM)
            break
        except OSError:
            time.sleep(1)


def cached_resolve(host, port, *args, **kwargs):
    if host in addresses and port == 443:
        return addresses[host]
    return resolve(host, port, *args, **kwargs)


socket.getaddrinfo = cached_resolve
info = json.load(urllib.request.urlopen("https://pypi.org/pypi/tensorflow/2.20.0/json", timeout=30))
item = next(x for x in info["urls"] if x["filename"].endswith("cp312-cp312-win_amd64.whl"))
size = item["size"]
chunk = 4 * 1024 * 1024
tasks = [
    (index, start, min(size, start + chunk)) for index, start in enumerate(range(0, size, chunk))
]


def download(task):
    index, start, end = task
    path = root / f"tensorflow-part-{index:03d}"
    if path.exists() and path.stat().st_size == end - start:
        return path
    for attempt in range(10):
        try:
            request = urllib.request.Request(
                item["url"], headers={"Range": f"bytes={start}-{end - 1}"}
            )
            with urllib.request.urlopen(request, timeout=25) as response:
                if response.status != 206:
                    raise ValueError("Server did not honor the requested byte range")
                data = response.read()
            if len(data) != end - start:
                raise ValueError("Incomplete chunk")
            path.write_bytes(data)
            print(f"Wheel chunk {index + 1}/{len(tasks)}", flush=True)
            return path
        except Exception as exc:
            print(f"Retry chunk {index + 1}: {type(exc).__name__}", flush=True)
            if attempt == 9:
                raise
            time.sleep(1)


with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
    paths = list(executor.map(download, tasks))
target = root / item["filename"]
sha = hashlib.sha256()
with target.open("wb") as out:
    for path in paths:
        data = path.read_bytes()
        sha.update(data)
        out.write(data)
if sha.hexdigest() != item["digests"]["sha256"]:
    raise ValueError("Wheel SHA256 differs from the official PyPI metadata")
print(f"Verified official wheel: {target}", flush=True)
