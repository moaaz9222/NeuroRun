"""Render every Streamlit page and exercise playback controls without a browser."""

from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from streamlit.testing.v1 import AppTest

from neurorun.common import ROOT, write_json


def main():
    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=60)
    app.run()
    pages = ["Overview", "Signal Lab", "Model Evaluation", "BCI Game", "Manual Game", "Experiments"]
    results = []
    try:
        for page in pages:
            app.sidebar.radio[0].set_value(page).run()
            errors = [str(exc.value) for exc in app.exception]
            results.append({"page": page, "errors": errors})
            if errors:
                raise AssertionError(f"{page}: {errors}")
            print(f"UI passed: {page}", flush=True)
            if page == "Signal Lab":
                app.selectbox[1].set_value("sym5").run()
                if app.exception:
                    raise AssertionError("Exploration wavelet failed")
            if page == "BCI Game":
                # Use a development recording when exercising the control flow.
                app.selectbox[1].set_value(4).run()
                for label in ("▶ Start / Resume", "⏸ Pause", "■ Stop", "↺ Reset"):
                    next(button for button in app.button if button.label == label).click().run()
                    if app.exception:
                        raise AssertionError(f"Playback control failed: {label}")
        write_json(
            ROOT / "reports/ui_check.json",
            {
                "passed": True,
                "pages": results,
                "playback_controls": ["start", "pause", "stop", "reset"],
                "exploration_wavelet_changed": "sym5",
            },
        )
    finally:
        try:
            app.session_state["worker"].close()
        except KeyError:
            pass


if __name__ == "__main__":
    main()
