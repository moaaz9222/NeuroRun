"""Resume parallel ranges and verify every WSL wheel against pip's PyPI SHA256."""

import concurrent.futures
import hashlib
import json
import socket
import time
import urllib.parse
import urllib.request
from pathlib import Path

root = Path(__file__).resolve().parents[1]
plan = json.loads((root / "tmp/gpu_install_plan.json").read_text())
destination = root / "tmp/gpu-wheels"
destination.mkdir(parents=True, exist_ok=True)
original_resolve = socket.getaddrinfo
cached_dns = {}
for host in ("files.pythonhosted.org", "pypi.org"):
    cached_dns[host] = original_resolve(host, 443, socket.AF_INET, socket.SOCK_STREAM)


def resolve(host, port, *args, **kwargs):
    return (
        cached_dns[host]
        if host in cached_dns and port == 443
        else original_resolve(host, port, *args, **kwargs)
    )


socket.getaddrinfo = resolve
manifest = []
for item in plan["install"]:
    info = item["download_info"]
    url = info["url"]
    filename = urllib.parse.unquote(urllib.parse.urlparse(url).path.rsplit("/", 1)[1])
    target = destination / filename
    expected = info["archive_info"]["hashes"]["sha256"]
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
        print(f"Already verified: {filename}", flush=True)
        manifest.append({"filename": filename, "sha256": expected})
        continue
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as response:
        size = int(response.headers["Content-Length"])
    parts = destination / (filename + ".parts")
    parts.mkdir(exist_ok=True)
    chunk = 4 * 1024 * 1024
    tasks = [(i, start, min(start + chunk, size)) for i, start in enumerate(range(0, size, chunk))]

    def fetch(task):
        index, start, end = task
        part = parts / f"{index:04d}"
        if part.exists() and part.stat().st_size == end - start:
            return part
        for attempt in range(12):
            try:
                request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
                with urllib.request.urlopen(request, timeout=20) as response:
                    if response.status != 206:
                        raise ValueError("Byte range not honored")
                    data = response.read()
                if len(data) != end - start:
                    raise ValueError("Incomplete wheel range")
                part.write_bytes(data)
                return part
            except Exception as error:
                if attempt == 11:
                    raise
                print(f"Retry {filename} range {index}: {type(error).__name__}", flush=True)
                time.sleep(min(attempt + 1, 3))

    print(f"Fetching {filename}: {size / 1e6:.1f} MB in {len(tasks)} resumable parts", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch, task) for task in tasks]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            if index % 25 == 0 or index == len(tasks):
                print(f"  {index}/{len(tasks)} parts", flush=True)
    digest = hashlib.sha256()
    with target.open("wb") as stream:
        for index, _, _ in tasks:
            data = (parts / f"{index:04d}").read_bytes()
            stream.write(data)
            digest.update(data)
    if digest.hexdigest() != expected:
        raise ValueError(f"Official PyPI hash mismatch: {filename}")
    manifest.append({"filename": filename, "sha256": expected, "bytes": size, "url": url})
    (destination / "verified.json").write_text(json.dumps(manifest, indent=2))
    print(f"Verified {filename}", flush=True)
print(f"All {len(manifest)} GPU-environment wheels verified", flush=True)
(destination / "verified.json").write_text(json.dumps(manifest, indent=2))
(destination / "READY.json").write_text(json.dumps({"verified_wheels": len(manifest)}))
