"""Check required imports and optionally exercise headless Pygame rendering."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import platform
import sys

PACKAGES = {
    "numpy": "numpy",
    "scipy": "scipy",
    "mne": "mne",
    "PyWavelets": "pywt",
    "scikit-learn": "sklearn",
    "pygame": "pygame",
    "streamlit": "streamlit",
    "plotly": "plotly",
    "PyYAML": "yaml",
    "joblib": "joblib",
    "neurorun": "neurorun",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless-game", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    if args.headless_game:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        os.environ["SDL_AUDIODRIVER"] = "dummy"

    report: dict[str, object] = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": {},
        "errors": [],
    }
    versions = report["packages"]
    errors = report["errors"]
    for distribution, module_name in PACKAGES.items():
        try:
            importlib.import_module(module_name)
            versions[distribution] = importlib.metadata.version(distribution)
        except Exception as exc:
            errors.append({"package": distribution, "error": str(exc)})

    if args.headless_game and "pygame" in versions:
        pygame = importlib.import_module("pygame")
        try:
            pygame.display.init()
            surface = pygame.display.set_mode((64, 64))
            surface.fill((0, 0, 0))
            pygame.draw.rect(surface, (255, 255, 255), (10, 10, 10, 10))
            pygame.display.flip()
            if tuple(surface.get_at((15, 15)))[:3] != (255, 255, 255):
                raise RuntimeError("Rendered pixel does not match the expected color")
            report["headless_game"] = "passed"
        except Exception as exc:
            errors.append({"check": "headless_game", "error": str(exc)})
        finally:
            pygame.quit()

    report["ready"] = not errors
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
