"""Actual trained-model API smoke check on session T; no E feedback."""

import json as jsonlib
import socket
import threading
import time
import urllib.error
import urllib.request

import uvicorn

from neurorun.common import ROOT
from neurorun.models.fusion import save_json
from neurorun.web import app


class LocalClient:
    def __init__(self, base_url):
        self.base_url = base_url

    def request(self, method, path, json=None, params=None):
        if params:
            from urllib.parse import urlencode

            path += "?" + urlencode(params)
        data = jsonlib.dumps(json).encode() if json is not None else None
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        try:
            response = urllib.request.urlopen(request, timeout=30)
        except urllib.error.HTTPError as error:
            response = error
        return LocalResponse(response.status, jsonlib.loads(response.read()))

    def post(self, path, **kwargs):
        return self.request("POST", path, **kwargs)

    def get(self, path, **kwargs):
        return self.request("GET", path, **kwargs)


class LocalResponse:
    def __init__(self, status, body):
        self.status_code = status
        self.body = body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}: {self.body}")

    def json(self):
        return self.body


listener = socket.socket()
listener.bind(("127.0.0.1", 0))
port = listener.getsockname()[1]
server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
worker = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
worker.start()
client = LocalClient(f"http://127.0.0.1:{port}")
try:
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started, "Local API server did not start"
    response = client.post(
        "/api/configure",
        json={
            "client": "fusion_verification",
            "source": "bnci_fusion",
            "subject": 1,
            "session": "T",
            "run": 1,
            "mode": "bci",
        },
    )
    response.raise_for_status()
    metadata = response.json()
    assert metadata["n_classes"] == 4
    assert metadata["candidate"]["classifier"] == "from_scratch"
    client.post(
        "/api/command",
        json={
            "client": "fusion_verification",
            "action": "start",
            "speed": 8,
        },
    ).raise_for_status()
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        response = client.get("/api/state", params={"client": "fusion_verification"})
        response.raise_for_status()
        state = response.json()
        if state["latest"].get("probabilities"):
            break
        time.sleep(0.1)
    else:
        raise TimeoutError("No trained-model EEG decision reached the API")
    assert len(state["latest"]["probabilities"]) == 4
    assert state["latest"]["bundle"].startswith("fusion_A01")
    assert (
        client.post(
            "/api/command",
            json={
                "client": "fusion_verification",
                "action": "jump",
            },
        ).status_code
        == 400
    )
    client.post(
        "/api/command",
        json={
            "client": "fusion_verification",
            "action": "pause",
        },
    ).raise_for_status()
    result = {
        "session": "T",
        "metadata": metadata,
        "first_decision": state["latest"],
        "four_probabilities_reached_game": True,
        "keyboard_cannot_override_EEG_mode": True,
    }
    save_json(ROOT / "reports/fusion/api_check_T.json", result)
    print("Trained-model API passed: real four-class EEG decision; T only")
finally:
    server.should_exit = True
    worker.join(timeout=10)
    listener.close()
