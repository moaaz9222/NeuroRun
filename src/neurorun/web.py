"""Local dashboard API. Authoritative EEG decisions; browser renders at display refresh."""

from __future__ import annotations

import json
import threading
import time
import uuid
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from scipy.signal import welch

from neurorun.common import ROOT, write_json
from neurorun.control.replay import ReplaySession
from neurorun.control.worker import ReplayWorker
from neurorun.data.multisource import read_source, source_config
from neurorun.features.extract import wavelet_analysis
from neurorun.game.engine import GameEngine
from neurorun.models.fusion_bundle import MODELS as FUSION_MODELS
from neurorun.models.fusion_bundle import FusionBundle, read_fusion
from neurorun.models.neurocross_bundle import REGISTRY as NEUROCROSS_REGISTRY
from neurorun.models.neurocross_bundle import NeuroCrossBundle, read_neurocross
from neurorun.models.pretrained import (
    CLASSES,
    PretrainedBundle,
    four_config,
    read_four,
)
from neurorun.models.pretrained import (
    REPORTS as DEEP_REPORTS,
)
from neurorun.models.v2 import REPORTS, SpatialBundle


class ManualSession:
    def __init__(self):
        self.cfg = four_config()
        self.game = GameEngine(self.cfg)
        self.reset()

    def reset(self):
        self.session_id = uuid.uuid4().hex[:12]
        self.state = "ready"
        self.game.reset()
        self.game.running = False
        self.trace, self.events = [], []

    def start(self):
        if self.state in ("ready", "paused"):
            self.state = "running"
            self.game.running = True

    def pause(self):
        if self.state == "running":
            self.state = "paused"
            self.game.running = False

    def stop(self):
        self.state = "stopped"
        self.game.running = False

    def advance(self, dt, game_dt=None):
        self.game.step(dt if game_dt is None else game_dt)

    def snapshot(self):
        return {
            "session_id": self.session_id,
            "state": self.state,
            "seconds": self.game.elapsed,
            "duration": 0,
            "latest": {"status": "manual", "probabilities": None},
            "trace": self.trace,
            "events": self.events,
            "game": self.game.snapshot(),
            "signal": np.empty((0, 0)),
            "raw": np.empty((0, 0)),
        }

    def export(self):
        path = ROOT / f"reports/sessions/{self.session_id}.json"
        write_json(
            path, {"mode": "manual", "decisions": self.trace, "final_game": self.game.snapshot()}
        )
        return path


workers = {}
manager_lock = threading.RLock()


@asynccontextmanager
async def lifespan(app):
    yield
    with manager_lock:
        for worker in workers.values():
            worker.close()
        workers.clear()


app = FastAPI(title="NeuroRun", lifespan=lifespan)


class Configure(BaseModel):
    client: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    source: str = "bnci4"
    subject: int = Field(default=1, ge=1, le=109)
    run: int = 1
    session: str = "E"
    mode: str = "bci"


class Command(BaseModel):
    client: str
    action: str
    speed: float | None = None


def get_worker(client):
    with manager_lock:
        worker = workers.get(client)
        if worker is None or worker.closed.is_set():
            raise HTTPException(409, "Configure a replay session first")
        return worker


@app.get("/api/catalog")
def catalog():
    sources = []
    if NEUROCROSS_REGISTRY.exists():
        registry = json.loads(NEUROCROSS_REGISTRY.read_text())
        models = sorted(registry["bundles"], key=lambda entry: entry["subject"])
        if models:
            sources.append(
                {
                    "id": "bnci_neurocross",
                    "label": "BCI IV 2a · NeuroRun-MI · trained here",
                    "fs": 250,
                    "channels": 22,
                    "n_classes": 4,
                    "classes": CLASSES,
                    "subjects": [entry["subject"] for entry in models],
                    "models": models,
                }
            )
    path = FUSION_MODELS / "bnci_fusion_registry.json"
    if path.exists():
        registry = json.loads(path.read_text())
        models = sorted(
            [entry for entry in registry["bundles"] if entry["variant"] == "fusion"],
            key=lambda entry: entry["subject"],
        )
        if models:
            sources.append(
                {
                    "id": "bnci_fusion",
                    "label": "BCI IV 2a · NeuroWaveFusion · trained here",
                    "fs": 250,
                    "channels": 22,
                    "n_classes": 4,
                    "classes": CLASSES,
                    "subjects": [entry["subject"] for entry in models],
                    "models": models,
                }
            )
    path = DEEP_REPORTS / "bnci4_registry.json"
    if path.exists():
        registry = json.loads(path.read_text())
        sources.append(
            {
                "id": "bnci4",
                "label": "BCI IV 2a · ATCNet · 4 actions",
                "fs": 250,
                "channels": 22,
                "n_classes": 4,
                "classes": CLASSES,
                "subjects": [e["subject"] for e in registry["bundles"]],
                "models": registry["bundles"],
            }
        )
    for source, label in [
        ("bnci", "BCI Competition IV · 2a"),
        ("physionet", "PhysioNet · EEGMMIDB"),
    ]:
        path = REPORTS / f"{source}_registry.json"
        if not path.exists():
            continue
        registry = json.loads(path.read_text())
        sources.append(
            {
                "id": source,
                "label": label,
                "fs": 250 if source == "bnci" else 160,
                "channels": len(source_config(source)["data"]["channels"]),
                "n_classes": 2,
                "subjects": [e["subject"] for e in registry["bundles"]],
                "models": registry["bundles"],
            }
        )
    return {
        "sources": sources,
        "version": "3.0",
        "mode": "recorded EEG replay; no hardware required",
    }


@app.post("/api/configure")
def configure(body: Configure):
    try:
        if body.mode not in ("bci", "manual"):
            raise ValueError("Unknown mode")
        if body.mode == "manual":
            session = ManualSession()
            metadata = {
                "mode": "manual",
                "name": "Keyboard control",
                "threshold": None,
                "n_classes": 4,
            }
        else:
            if body.source == "bnci_neurocross":
                bundle = NeuroCrossBundle(body.subject)
                recording, cfg = read_neurocross(body.subject, body.run, body.session)
            elif body.source == "bnci_fusion":
                bundle = FusionBundle(body.subject)
                recording, cfg = read_fusion(body.subject, body.run, body.session)
            elif body.source == "bnci4":
                bundle = PretrainedBundle(body.subject)
                recording, cfg = read_four(body.subject, body.run, body.session)
            else:
                bundle = SpatialBundle(body.source, body.subject)
                recording, cfg = read_source(body.source, body.subject, body.run, body.session)
            session = ReplaySession(recording, bundle, cfg)
            metadata = {
                "mode": "bci",
                "name": bundle.name,
                "candidate": bundle.metadata["candidate"],
                "threshold": bundle.threshold,
                "fs": recording.fs,
                "channels": cfg["data"]["channels"],
                "validation_ba": bundle.metadata.get("validation", {}).get("balanced_accuracy"),
                "n_classes": getattr(bundle, "n_classes", 2),
                "evaluation_status": bundle.metadata.get("evaluation_status"),
                "source": body.source,
                "subject": body.subject,
                "run": body.run,
                "session": body.session,
            }
        with manager_lock:
            old = workers.pop(body.client, None)
            if old:
                old.close()
            # Closed/expired tabs never accumulate indefinitely.
            for key in [k for k, w in workers.items() if w.closed.is_set()]:
                workers.pop(key)
            if len(workers) >= 8:
                raise HTTPException(429, "Eight active tabs already open")
            workers[body.client] = ReplayWorker(session)
        return metadata
    except (ValueError, KeyError, StopIteration, FileNotFoundError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/command")
def command(body: Command):
    worker = get_worker(body.client)
    try:
        if body.action in ("left", "right", "jump", "duck"):
            with worker.lock:
                if not isinstance(worker.session, ManualSession):
                    raise ValueError("Keyboard control is available only in manual mode")
                row = {
                    "trial_id": uuid.uuid4().hex,
                    "status": "accepted",
                    "action": body.action,
                    "target_lane": (0 if body.action == "left" else 1)
                    if body.action in ("left", "right")
                    else None,
                }
                applied = worker.session.game.apply_command(row)
                worker.session.trace.append({**row, "command_applied": applied})
        else:
            worker.command(body.action, body.speed)
        return {"ok": True}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/state")
def state(client: str):
    worker = get_worker(client)
    if worker.error:
        raise HTTPException(500, worker.error)
    snapshot = worker.snapshot()
    cfg = worker.session.cfg
    channels = cfg["data"]["channels"]
    indices = [
        channels.index(name)
        for name in ("C3", "Cz", "C4")
        if name in channels and channels.index(name) < snapshot["signal"].shape[0]
    ]
    stride = max(1, round(cfg["data"]["expected_fs_hz"] / 60))
    snapshot["signal"] = (snapshot["signal"][indices, ::stride] * 1e6).tolist()
    snapshot["raw"] = []
    snapshot["trace"] = snapshot["trace"][-12:]
    snapshot["events"] = snapshot["events"][-4:]
    snapshot["speed"] = worker.speed
    snapshot["game_speed"] = 1.0
    snapshot["server_time"] = time.monotonic()
    snapshot["obstacle_travel_seconds"] = cfg["game"]["obstacle_travel_seconds_initial"]
    snapshot["signal_channels"] = [channels[i] for i in indices]
    return snapshot


@app.get("/api/evaluation")
def evaluation():
    results = []
    path = ROOT / "reports/neurocross_mi/app_evaluation.json"
    if path.exists():
        results.append(json.loads(path.read_text()))
    path = FUSION_MODELS / "bnci_fusion_evaluation.json"
    if path.exists():
        report = json.loads(path.read_text())
        results.append({k: v for k, v in report.items() if k != "predictions"})
    path = DEEP_REPORTS / "bnci4_evaluation.json"
    if path.exists():
        report = json.loads(path.read_text())
        results.append({k: v for k, v in report.items() if k != "predictions"})
    for source in ("bnci", "physionet"):
        path = REPORTS / f"{source}_evaluation.json"
        if path.exists():
            report = json.loads(path.read_text())
            results.append({k: v for k, v in report.items() if k != "predictions"})
    return {"results": results}


@app.get("/api/lab")
def lab(client: str):
    worker = get_worker(client)
    with worker.lock:
        session = worker.session
        if isinstance(session, ManualSession) or not session.main_buffer:
            return {"ready": False}
        cfg = session.cfg
        channels = cfg["data"]["channels"]
        indices = [channels.index(name) for name in ("C3", "Cz", "C4")]
        main = np.asarray(session.main_buffer).T[indices]
        raw = np.asarray(session.raw_buffer).T[indices]
        bank = np.moveaxis(np.asarray(session.bank_buffer), 0, -1)[:, indices]
    fs = cfg["data"]["expected_fs_hz"]
    freq, psd = welch(main, fs=fs, nperseg=min(256, main.shape[-1]), axis=-1)
    details = wavelet_analysis(main[:1], cfg)
    return {
        "ready": True,
        "fs": fs,
        "channels": ["C3", "Cz", "C4"],
        "time": (np.arange(main.shape[-1]) / fs).tolist(),
        "raw": (raw * 1e6).tolist(),
        "filtered": (main * 1e6).tolist(),
        "frequencies": freq.tolist(),
        "psd": (10 * np.log10(psd * 1e12 + 1e-20)).tolist(),
        "bank_energy": np.var(bank, axis=-1).mean(axis=-1).tolist(),
        "bands": cfg["signal"]["filter_bank_hz"],
        "wavelet": {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in details.items()
            if k not in ("coefficients", "reconstructed")
        },
    }


@app.get("/api/export")
def export(client: str):
    worker = get_worker(client)
    with worker.lock:
        path = worker.session.export()
    return FileResponse(path, filename=f"neurorun-session-{path.stem}.json")


@app.get("/")
def index():
    return FileResponse(ROOT / "app/web/index.html")


app.mount("/assets", StaticFiles(directory=ROOT / "app/web"), name="assets")


def main():
    import uvicorn

    print("NeuroRun 3.0 - open http://127.0.0.1:8501", flush=True)
    uvicorn.run("neurorun.web:app", host="127.0.0.1", port=8501, log_level="warning")


if __name__ == "__main__":
    main()
