"""Download original BNCI 001-2014 MAT files without altering source data."""

import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from scipy.io import loadmat

from neurorun.common import ROOT, file_hash, write_json

BASE = "https://bnci-horizon-2020.eu/database/data-sets/001-2014/"


def download(name):
    path = ROOT / "data/raw/bnci2014_001" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        part = path.with_suffix(".part")
        request = urllib.request.Request(BASE + name, headers={"User-Agent": "NeuroRun research"})
        with urllib.request.urlopen(request, timeout=180) as src, part.open("wb") as dst:
            while block := src.read(1024 * 1024):
                dst.write(block)
        loadmat(part, variable_names=["data"])
        part.replace(path)
    print(f"{name}: {path.stat().st_size:,} bytes", flush=True)
    return {
        "filename": name,
        "url": BASE + name,
        "sha256": file_hash(path),
        "bytes": path.stat().st_size,
        "checksum_origin": "computed locally; no publisher checksum",
    }


if __name__ == "__main__":
    names = [f"A{s:02d}{session}.mat" for s in range(1, 10) for session in ("T", "E")]
    rows = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for result in as_completed([pool.submit(download, name) for name in names]):
            rows.append(result.result())
    write_json(ROOT / "reports/v2/bnci_download.json", {"source": BASE, "files": rows})
