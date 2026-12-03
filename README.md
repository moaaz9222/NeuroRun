<div align="center">

![NeuroRun Hero Banner](docs/images/hero_banner.svg)

[![CI](https://github.com/moaaz9222/NeuroRun/actions/workflows/ci.yml/badge.svg)](https://github.com/moaaz9222/NeuroRun/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11_--_3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Pytest-10_Scientific_Suites-10B981?logo=pytest&logoColor=white)](tests/)
[![Datasets](https://img.shields.io/badge/Datasets-BNCI_2014--001_%2B_PhysioNet-8B5CF6)](configs/v2_protocol.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

> **NeuroRun** is a local motor-imagery EEG brain–computer interface (BCI) laboratory and real-time 2D runner game. It integrates causal signal processing, wavelet filter-bank CSP, from-scratch temporal/wavelet neural fusion (**NeuroWaveFusion**), and an official **ATCNet** 4-action reproduction inside a live **Signal Studio & Canvas Playground** (`FastAPI` + `Canvas` at `60 FPS`).

![NeuroRun Playground](reports/v2/screenshots/playground-running.png)

---

## Benchmark Summary

| Track / Model | Dataset & Scope | Metric | Measured Result | Artifact |
| :--- | :--- | :--- | :---: | :--- |
| **ATCNet (4-Class Reproduction)** | BNCI 2014-001 Session E (9 subjects, 2,592 trials) | Mean Balanced Accuracy | **81.10%** | [`reports/v3/bnci4_evaluation.json`](reports/v3/bnci4_evaluation.json) |
| **Spatial / Wavelet CSP (Binary)** | BNCI 2014-001 Session E (9 subjects, 1,296 L/R trials) | Mean Balanced Accuracy | **80.86%** | [`reports/v2/bnci_evaluation.json`](reports/v2/bnci_evaluation.json) |
| **Spatial / Wavelet CSP (Binary)** | PhysioNet EEGMMIDB (106-subject cohort) | Mean Balanced Accuracy | **62.09%** *(62.95% on 10-subj core)* | [`reports/v2/physionet_evaluation.json`](reports/v2/physionet_evaluation.json) |
| **NeuroWaveFusion (From-Scratch)** | BNCI 2014-001 Session E (9 subjects, 2,592 trials, 15,812 params) | Mean Balanced Accuracy | **56.52%** | [`artifacts/models/fusion_v2/bnci_fusion_evaluation.json`](artifacts/models/fusion_v2/bnci_fusion_evaluation.json) |

> *Scientific Integrity:* Session-E evaluation splits are strictly held out. All preprocessing (causal 4th-order Butterworth SOS filter bank `4–40 Hz`, `db4` level-4 DWT, CSP/FBCSP, `StandardScaler`) is fitted strictly inside training/development folds with frozen protocol hashes archived under [`configs/v2_protocol.json`](configs/v2_protocol.json).

---

## Visual Diagnostics & Confusion Analysis

| 4-Class ATCNet Confusion Matrix | Wavelet Filter-Bank Analysis |
| :---: | :---: |
| ![Confusion Matrix](reports/v3/confusion_matrix.png) | ![Wavelet Analysis](reports/figures/wavelet_analysis.png) |

---

## System Architecture

```mermaid
flowchart LR
    EEG["Recorded EEG Streams<br/>(BNCI 22ch 250Hz / PhysioNet 21ch 160Hz)"] --> SIG["Causal Signal Studio<br/>Butterworth SOS 4–40Hz + 9×4Hz Bands + db4 DWT"]
    SIG --> FEAT["Feature & Spatial Pipeline<br/>CSP / FBCSP / Wavelet-CSP / Riemannian Tangent"]
    EEG --> FUS["Deep Models<br/>NeuroWaveFusion (Temporal+Wavelet) & ATCNet"]
    FEAT & FUS --> CTRL["Control & Confidence Gate<br/>Cue-Gated Replay + Uncertainty Hold"]
    CTRL --> WEB["FastAPI + 60 FPS Canvas Playground<br/>Left / Right / Jump / Duck"]
```

---

## Quick Start

### 1. Install Environment

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e ".[dev]"
```

### 2. Run the 10-Suite Scientific Integrity Harness

```bash
pytest -q
```

### 3. Launch the Real-Time Playground & Signal Studio

```bash
python -m neurorun.web
# Open http://127.0.0.1:8501
```

*(Note: Raw EEG datasets `.mat`/`.edf` and large model binary checkpoints are excluded from Git via `.gitignore`; evaluation manifests, protocol locks, and scientific test suites are included in full.)*

---

## Project Structure

```text
NeuroRun/
├── src/neurorun/
│   ├── signal/        # Causal SOS Butterworth filter bank & db4 wavelet transforms
│   ├── features/      # CSP, FBCSP, wavelet-CSP & tangent-space feature extraction
│   ├── models/        # Spatial models, NeuroWaveFusion, MSAT, NeuroCross & ATCNet
│   ├── control/       # Cue-gated replay worker & confidence/quality gating policy
│   ├── game/          # 2D runner physics engine & frame renderer
│   └── web.py         # FastAPI WebSocket/REST server for Signal Studio & Playground
├── app/web/           # Browser Canvas UI, Signal Studio & Plotly diagnostics
├── tests/             # 10-suite pytest scientific integrity & leak-prevention harness
├── configs/           # Frozen v2 & NeuroCross-MI experimental protocols
├── reports/           # Verified evaluation JSONs, figures & browser screenshots
└── scripts/           # Reproducible training, evaluation & verification pipelines
```

---

## Attribution & License

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream dataset and ATCNet Apache-2.0 attributions.
Distributed under the **MIT License**. See [LICENSE](LICENSE).
