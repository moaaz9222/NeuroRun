"""Write exact installed dependency versions without an absolute editable path."""

from __future__ import annotations

import importlib.metadata
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    installed = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata["Name"]
        if name.lower() in {"pip", "neurorun"}:
            continue
        installed[name] = distribution.version
    lines = [
        "# Exact versions installed and checked for NeuroRun preparation.",
        f"# Reference interpreter: Python {platform.python_version()} on Windows x64.",
        "# Install this file, then install the local project with --no-deps -e .",
    ]
    lines.extend(f"{name}=={installed[name]}" for name in sorted(installed, key=str.lower))
    target = ROOT / "requirements-lock.txt"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Locked {len(installed)} distributions: {target}")


if __name__ == "__main__":
    main()
