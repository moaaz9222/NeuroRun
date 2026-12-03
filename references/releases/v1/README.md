# NeuroRun

An implemented local EEG lab and 2D runner using **real prerecorded EEG**, causal
DSP, DWT and explicit filter-bank features. No headset or GPU is required.

P0 is complete and verified. Scientific results are limited: **53.13% mean personal
test balanced accuracy** across ten fixed subjects; **56.17% equal-subject BA** across
17 eligible unseen test subjects. This is an educational research system, not reliable
brain control. Game score counts obstacles avoided and is separate from accuracy.

![Application](reports/screenshots/overview.png)

## Start the prepared project

Double-click **run.cmd**, or use PowerShell from this directory:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

Open http://127.0.0.1:8501. Data and eleven trained bundles already exist in this
workspace; normal operation needs no internet. `run.ps1` is also available.

Pages: Overview, Signal Lab, Model Evaluation, BCI Game, Manual Game, Experiments.
In BCI Game select a model and a matching recorded subject, then Start. Pause
preserves buffers; Stop requires Reset before restarting. Uncertain/Invalid
keeps the current lane. Optional Game Over ends the round on collision.
Exploration settings change lab plots only; inference always uses its frozen bundle.

Desktop alternatives:

```powershell
.\.venv\Scripts\python.exe -m neurorun replay --subject 1 --run 12 --bundle personal_001
.\.venv\Scripts\python.exe -m neurorun manual
```

Space pauses/resumes, R resets, S stops, Esc exits. Manual uses arrow keys and
is explicitly separate from EEG control.

## Delivered artifacts

- [Arabic academic PDF, 8 pages](reports/ACADEMIC_REPORT_AR.pdf)
- [Editable report](reports/ACADEMIC_REPORT_AR.md), [printable HTML](reports/ACADEMIC_REPORT_AR.html)
- [85.55-second silent demo](reports/demo.mp4), [selection policy](reports/demo_manifest.json)
- [Model card](reports/MODEL_CARD.md), [final results](reports/final_evaluation.json)
- [Every test prediction and mistake](reports/test_predictions_evaluation_only.csv)
- [Validation experiments](reports/validation_experiments.csv), [test ablations](reports/test_ablations.csv)
- [Dataset/split/QC manifest](reports/dataset_manifest.json), [download manifest](reports/download_manifest.json)
- [Acceptance and verification](docs/DELIVERY_STATUS.md), [Arabic defense script](docs/DEFENSE_AR.md)

## Fresh installation

Reference environment: Windows 11, Python **3.12.14**, CPU. A separate fresh virtual
environment installed all **66 locked distributions** and passed the tests, imports
and headless rendering. Other operating systems were not tested.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m pip check
```

Use an installed Python 3.12 executable directly if `py` is unavailable. Do not
replace the existing prepared environment merely to launch the app.

## Reproduce fitting in a clean source checkout

Raw EDFs and model binaries are excluded from Git. A source-only checkout needs
these commands. Use a new checkout **without generated reports** and preserve this
release's final results: this release refuses retraining after test has been opened.

```powershell
.\.venv\Scripts\python.exe -m neurorun download --workers 8
.\.venv\Scripts\python.exe -m neurorun build
.\.venv\Scripts\python.exe -m neurorun train
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/freeze_release.py
.\.venv\Scripts\python.exe -m neurorun evaluate --final
.\.venv\Scripts\python.exe -m neurorun report
```

Default config is `configs/full.yaml`. An explicit config precedes the command:
`python -m neurorun --config configs/full.yaml build`. `configs/mvp.yaml` is the
historical pilot, not the delivered release. Download supports `--subjects 1 2 3`.

The resumable downloader verifies each file against the canonical source SHA-256
list and uses the official public S3 mirror with fallback. **327 EDF recordings,
833,940,288 bytes, 109 subjects**, all verified. The dataset contains **4,767 eligible
trials, 318 valid runs, 106 usable subjects**. Subjects 88/92/100 were excluded because
their EDFs are 128 Hz; one short S104R08 task was excluded. No accuracy-based exclusions.

## Scientific protocol

- PhysioNet EEG Motor Movement/Imagery v1.0.0; only imagery runs **4/8/12**.
- T1 imagined left hand =0, T2 imagined right hand =1; rest T0 excluded.
- C3/Cz/C4 by normalized channel name; original reference; volts internally, µV displayed.
- Causal Butterworth SOS 8–30 Hz, order parameter4, state reset per run, 2-second warmup.
- Window `[cue+0.5, cue+3.5)` =3 seconds/480 samples, no future filtering.
- DWT db4/level4/symmetric:60 log-energy, relative-energy, std and entropy features.
- Explicit bank 8–12/12–16/16–20/20–24/24–30 Hz:15 log-variance features.
- E0 prior Dummy; E1 Mu/Beta+LR; E2 DWT+LR; E3 bank+LR; E4 DWT+calibrated RBF SVM.
- Personal subjects1–10: runs4/8 development, grouped validation, run12 final test.
- Population train1–18 and31–85; validation19–24 and86–97; test25–30 and98–109.
- After fixed QC:73/16/17 usable subjects,3,285/720/762 trials before learned QC.
- Scaler, calibration and QC fit training only; C and decision threshold use validation.
- Source/config/registry frozen before final test; no selection changed after its scores.

Per-subject metrics, confusion matrices, coverage, accepted accuracy and descriptive
subject-bootstrap intervals are published. E0–E4 use identical test windows/QC.
DWT did not consistently improve the baseline. More training data did not guarantee
good generalization. Further model tuning requires a new independent test protocol.

## Verification and timing

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src app scripts tests
.\.venv\Scripts\python.exe scripts/check_ui.py
.\.venv\Scripts\python.exe -m neurorun replay --headless
.\.venv\Scripts\python.exe scripts/soak_replay.py --seconds 600
```

13 scientific/control tests passed before test freeze and in the fresh environment.
All eleven real-model replays were also verified in the fresh environment against
the frozen offline test probabilities and decisions, within1e-10 probability tolerance.
All six UI pages and playback controls passed AppTest and actual Edge interaction.
The **600-second real-time soak** completed four development S001R08 runs and72
decisions without a crash or repeated command. Mailbox capacity1; signal buffer480.
Feature→inference→command **p95=10.59 ms**. The signal itself takes **3 seconds** to
collect; cue→decision is **3.5 seconds plus execution**. Classifier-only latency in
final_evaluation is a separate measurement. Fixed game step60 Hz is independent of
Streamlit redraw and recorded playback speed; display FPS depends on the machine.
Streamlit redraw is nominally10Hz; the desktop Pygame renderer targets60FPS.
The browser30–60FPS display target is not achieved in this release.
An independent full causal-filter→features→model→controller/game benchmark measured
decision-tick p95=6.26ms on development S001R08; details in pipeline_benchmark.json.

The boolean stage/frozen fields in the original config describe initial planning.
Runtime availability, learned thresholds and frozen status come from registered
bundle metadata and reports; these actual artifacts are the authoritative release state.

The demo includes full S001R12 at2×, 7 correct/8 wrong predictions, a declared
S003R12 excerpt with2 uncertain decisions, and5 labeled Manual seconds. Its
evaluation-only truth overlay never reaches the controller. It is a silent rendered
demonstration of recordings, not a headset capture or a showcase of the best person.

## Layout and optional exports

```text
configs/           Fixed release and historical pilot
src/neurorun/      Data, DSP, features, models, replay/control, game, reporting
app/main.py        Streamlit application
scripts/           Check, freeze, soak, demo and export tools
tests/             Scientific, integrity and control verification
data/raw/          Verified EDFs, excluded from Git
data/cache/        Integrity-checked feature cache, excluded from Git
artifacts/models/  Local model/metadata bundles, excluded from Git
reports/           Results, logs, figures, PDF, demo and evidence
references/        Pinned upstream reference inventory
docs/              Decisions, acceptance, defense and planning history
```

`python scripts/make_demo.py` regenerates the video. Optional PDF/browser authoring
uses Node.js, Playwright and installed Edge: `npm install --no-save playwright`,
then `node scripts/export_report.mjs`. These tools are not required to run the app.

## Sources and limits

PhysioNet [dataset and citations](https://physionet.org/content/eegmmidb/1.0.0/),
DOI [10.13026/C28G6P](https://doi.org/10.13026/C28G6P). MNE, SciPy, PyWavelets,
scikit-learn, Pygame, Streamlit and Plotly supply reusable implementations.
Pinned GitHub projects were reviewed as references; integrated code/artwork were
written for this protocol. No external pretrained weights were used, since the
ones found overlap test subjects or require incompatible inputs.
[Third-party notices](THIRD_PARTY_NOTICES.md) document attribution.

This app does not sense the current user, diagnose conditions, detect rest, or
read arbitrary thoughts. Personal bundles require their own recorded subject.
Two lanes have no middle lane, so Reset uses lane0 (documented decision).
Optional P1 CNN/WPT/CSP/Docker/additional-lane work remains future scope.
