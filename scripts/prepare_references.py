"""Fetch pinned source snapshots for the two selected starting projects.

Only downloads and inventories files. It never imports or executes upstream code.
"""

from __future__ import annotations

import hashlib
import io
import json
import stat
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORIES = (
    "SethR0ice/eeg-bci-toolkit",
    "goyalyatin/Car-Racing-Pygame",
)


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "NeuroRun-preparation"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def extract_snapshot(archive: bytes, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    resolved_root = destination.resolve()
    with zipfile.ZipFile(io.BytesIO(archive)) as source:
        for member in source.infolist():
            parts = member.filename.split("/")[1:]
            if not parts or not any(parts):
                continue
            if ".." in parts or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Unsafe archive entry: {member.filename}")
            target = destination.joinpath(*parts)
            target.resolve().relative_to(resolved_root)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                if target.exists():
                    raise FileExistsError(f"Reference file already exists: {target}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read(member))


def main() -> None:
    manifest_path = ROOT / "references" / "upstream_sources.json"
    pins = {}
    if manifest_path.exists():
        stored = json.loads(manifest_path.read_text(encoding="utf-8"))
        pins = {source["repository"]: source for source in stored["sources"]}
    snapshots = []
    for repository in REPOSITORIES:
        if repository in pins:
            pinned = pins[repository]
            branch = pinned["branch_at_fetch"]
            sha = pinned["commit"]
            metadata = {
                "html_url": pinned["url"],
                "license": {"spdx_id": pinned["license"]},
            }
        else:
            metadata = json.loads(fetch(f"https://api.github.com/repos/{repository}"))
            branch = metadata["default_branch"]
            commit = json.loads(
                fetch(f"https://api.github.com/repos/{repository}/commits/{branch}")
            )
            sha = commit["sha"]
        destination = ROOT / "references" / "upstream" / repository.replace("/", "__") / sha
        if not destination.exists():
            archive = fetch(f"https://codeload.github.com/{repository}/zip/{sha}")
            extract_snapshot(archive, destination)
        files = []
        for path in sorted(destination.rglob("*")):
            if path.is_file():
                files.append(
                    {
                        "path": path.relative_to(destination).as_posix(),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "bytes": path.stat().st_size,
                    }
                )
        if not (destination / "LICENSE").is_file():
            raise RuntimeError(f"Expected original LICENSE missing in {repository}")
        snapshots.append(
            {
                "repository": repository,
                "url": metadata["html_url"],
                "commit": sha,
                "branch_at_fetch": branch,
                "license": (metadata.get("license") or {}).get("spdx_id"),
                "local_directory": destination.relative_to(ROOT).as_posix(),
                "files": files,
                "upstream_executed": False,
            }
        )
        print(f"Prepared {repository} at {sha}: {len(files)} files")

    manifest = {
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Reviewed reference snapshots; no upstream code executed",
        "sources": snapshots,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
