"""Smoke-check the real local HTTP service with the published default-seed model."""

import json
import time
import urllib.request

import numpy as np

from neurorun.common import ROOT
from neurorun.models.fusion import save_json, sha256

BASE = "http://127.0.0.1:8501"
CLIENT = "neurocross_final_smoke"


def request(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        BASE + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.load(response)


def main():
    catalog = request("/api/catalog")
    source = next(r for r in catalog["sources"] if r["id"] == "bnci_neurocross")
    if source["subjects"] != list(range(1, 10)) or source["n_classes"] != 4:
        raise ValueError("New catalog source is incomplete")
    evaluation = json.loads(
        (ROOT / "artifacts/experiments/neurocross_mi/run_v1/evaluation.json").read_text()
    )
    deployed = next(
        r for r in request("/api/evaluation")["results"] if r["source"] == "bnci_neurocross"
    )
    seed = next(r for r in evaluation["seeds"] if r["seed"] == evaluation["default_seed"])
    if not np.isclose(deployed["mean_balanced_accuracy"], seed["mean_participant_ba"]):
        raise ValueError("Application accuracy differs from the predefined deployment seed")
    config = request(
        "/api/configure",
        {
            "client": CLIENT,
            "source": "bnci_neurocross",
            "subject": 1,
            "run": 1,
            "session": "E",
            "mode": "bci",
        },
    )
    if config["n_classes"] != 4 or config["source"] != "bnci_neurocross":
        raise ValueError("Configured model differs from the selected source")
    request("/api/command", {"client": CLIENT, "action": "start", "speed": 16})
    try:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            snapshot = request(f"/api/state?client={CLIENT}")
            if snapshot["trace"]:
                break
            time.sleep(0.1)
        else:
            raise ValueError("Local service did not produce a replay prediction")
        first = snapshot["trace"][0]
        expected = next(
            r for r in evaluation["predictions"] if r["seed"] == 42 and r["trial_id"] == "A01ER1T00"
        )
        np.testing.assert_allclose(
            first["probabilities"], expected["probabilities"], atol=1e-4, rtol=1e-3
        )
        if first["signal_window_seconds"] != 4 or first["status"] != "accepted":
            raise ValueError("Service replay contract failed")
        if first["model_sha256"] != source["models"][0]["weights_sha256"]:
            raise ValueError("Service used another model artifact")
        report = {
            "status": "passed",
            "url": BASE,
            "source": "bnci_neurocross",
            "published_participants": 9,
            "n_classes": 4,
            "default_seed": 42,
            "deployment_E_balanced_accuracy": deployed["mean_balanced_accuracy"],
            "first_E_prediction_parity": True,
            "signal_window_seconds": 4,
            "command": first["action"],
            "sample_cursor": first["sample_cursor"],
            "evaluation_sha256": sha256(
                ROOT / "artifacts/experiments/neurocross_mi/run_v1/evaluation.json"
            ),
            "verification_code_sha256": sha256(__file__),
        }
        save_json(ROOT / "reports/neurocross_mi/web_verification.json", report)
        print(json.dumps(report, indent=2))
    finally:
        request("/api/command", {"client": CLIENT, "action": "stop"})


if __name__ == "__main__":
    main()
