# NeuroRun-MI reproduction and verification

This document describes the `run_v1` retrospective four-class experiment. The immutable experiment provenance, rather than a later package install, defines the runtime and protocol used for the measured results. Final E evaluation and replay latency are pending as of 2026-10-13.

## Data and preprocessing contract

Place the original `A01T.mat` through `A09T.mat` and `A01E.mat` through `A09E.mat` in `data/raw/bnci2014_001`. The files contain nine participants, six imagery runs per session, 48 trials per run, and 12 trials per class per run. Original T hashes are recorded in `artifacts/experiments/neurocross_mi/run_v1/provenance.json`; evaluation records retain original E hashes.

Use the first 22 EEG channels in the original channel order at 250 Hz. MATLAB trial indices mark one-based fixation onset. Convert to zero-based indices and advance 500 samples to the imagery cue, then take exactly 1,000 samples: `[cue, cue + 4 s)`. The model receives microvolts; the application receives volts and converts once by multiplying by `1e6`.

Fit channel means and standard deviations using training records only. Pooled development fits exclude the held-out run from every participant. Participant adaptation inherits the shared normalization. Final shared refit uses all 2,592 T trials; its participant adaptations use all 288 T trials from the relevant participant. Retain all E trials, including expert artifact flags, in final metrics.

The selected temporal model consumes normalized temporal EEG. The existing adapter also computes the five-band transform used by the experimental spectral models, although that transform is not an input to the selected temporal network. Measure the current adapter's full computation cost; do not omit that work from a reported end-to-end replay latency. Filtering is fourth-order zero-phase SOS within a completed window, with odd reflection and `padlen=27`. This is offline completed-window inference, not a demonstrated continuously causal decoder.

## Actual runtime

- GPU training: WSL Ubuntu, TensorFlow 2.17.1, Keras 3.15.1, CUDA 12.3/cuDNN 8, NVIDIA Quadro P3200, compute capability 6.1.
- GPU environment path is recorded in `reports/fusion/gpu_runtime_path.txt`; `scripts/gpu_environment.sh` supplies its library paths.
- Windows application and audit runtime: project `.venv`. Windows TensorFlow compatibility and replay must be verified on the published release before declaring integration complete.
- The generic optional dependency versions in `pyproject.toml` do not replace the frozen experiment's actual runtime record.

## Continue the existing campaign

First inspect `job_status.json`, the current job's `progress.json`, the actual WSL process, and the user's pause marker. A stale status JSON alone does not establish that a worker is alive. Respect an explicit laptop-break request.

```powershell
.\.venv\Scripts\python.exe scripts/neurocross_status.py
wsl -d Ubuntu -- bash -lc 'ps -eo pid,ppid,etime,args | grep -E "[t]rain_neurocross|[e]valuate_neurocross|[r]un_neurocross_campaign"'
```

When no campaign worker is active, validate an interrupted checkpoint before resuming:

```powershell
wsl -d Ubuntu -- bash scripts/neurocross_gpu.sh scripts/check_neurocross_checkpoint.py
```

Launch the authorized continuation with:

```powershell
.\scripts\start_neurocross_campaign.ps1
```

The Linux launcher owns a `flock`, prevents duplicate workers, and runs training, separate frozen evaluation, publication, and reporting sequentially. Restore the optimizer checkpoint and committed epoch instead of restarting a completed fit. Do not change the frozen model, training, runner, protocol, or T sources. Do not alter recorded hashes to force a resume. If a scientific change is needed, preserve `run_v1` and create a separately named experiment with new provenance.

The optional hidden `keep_neurocross_awake.ps1` guard takes the Windows launcher PID. It holds a temporary system-awake request while that launcher is alive and permits the display to switch off. Manual sleep or a power interruption can still stop computation. Random seeds and epoch-based order are recorded; exact dropout continuation across TensorFlow/device versions is not guaranteed.

## Reproduce independently

Use a separate experiment directory to preserve the existing results. From WSL with the verified GPU environment:

```bash
bash scripts/neurocross_gpu.sh scripts/train_neurocross.py \
  --require-gpu --stage campaign \
  --output artifacts/experiments/neurocross_mi/reproduction_v1
```

Run this only after the existing worker is stopped, because this direct command does not acquire the campaign launcher's lock. Record the new runtime and use the unchanged protocol. The campaign selects from T runs 4, 5, and 6, confirms with seeds 42, 2026, and 2027, and fixes deployment seed 42. Final refit durations are rounded medians of T-selected best epochs. The selected `run_v1` recipe uses 97 shared epochs and adaptation epochs 34, 17, 31, 16, 26, 24, 30, 27, and 32 for A01-A09.

After all 27 participant bundles have been frozen:

```bash
bash scripts/neurocross_gpu.sh scripts/evaluate_neurocross.py \
  --release artifacts/experiments/neurocross_mi/reproduction_v1/release
bash scripts/neurocross_gpu.sh scripts/report_neurocross.py \
  --experiment artifacts/experiments/neurocross_mi/reproduction_v1
```

Omit `--publish` for an independent reproduction so it does not replace the application's active registry. Do not rank models using E or substitute the best E seed for the predefined three-seed mean.

## Audit and artifacts

Development audit, without reading E:

```powershell
.\.venv\Scripts\python.exe scripts/audit_neurocross_development.py
```

After complete-cohort freeze and evaluation, independently check original E labels, complete trial coverage, artifact flags, probabilities, confusion-derived metrics, calibration, fixed refit durations, frozen hashes, and participant bootstrap intervals:

```powershell
.\.venv\Scripts\python.exe scripts/audit_neurocross_evaluation.py
```

For a separate reproduction, pass its directory with `--experiment`. The audit validates model artifacts before reading E records. It does not train, tune thresholds, or select models.

After publication, verify the Windows CPU adapter and the WSL GPU adapter against all 2,592 default-seed E predictions and 432 sequential replay windows per runtime:

```powershell
.\.venv\Scripts\python.exe scripts/verify_neurocross_replay.py --device CPU
wsl -d Ubuntu -- bash scripts/neurocross_gpu.sh scripts/verify_neurocross_replay.py --device GPU
.\.venv\Scripts\python.exe scripts/report_neurocross_details.py
```

The verifier checks original-window parity, annotation-label independence, all four action mappings, invalid raw input rejection, and consumed-sample boundaries. It measures full decision-tick computation and feature/inference/command computation separately from the four-second acquisition delay. Publication is required for this application-path check; an unpublished independent reproduction should not replace the active registry merely to run it.

The primary result is mean participant balanced accuracy averaged over the three predefined seeds, with participant bootstrap intervals computed from nine seed-averaged participant scores. Report mean participant macro F1 separately from macro F1 of pooled predictions. Each seed contains 2,592 distinct E trials; the 7,776 prediction rows across three seeds are repeated predictions of the same trials.

Final experiment files are `release/freeze.json`, `evaluation.json`, and `completion.json`. Reports are under `reports/neurocross_mi/run_v1`. The application publishes only seed 42 to `artifacts/models/neurocross_mi/run_v1`, with catalog `reports/neurocross_mi/registry.json`. Its mapping is left hand -> left, right hand -> right, feet -> jump, tongue -> duck.

## Limits of interpretation

Earlier project work already observed session E. Results are retrospective, with T-only selection in this campaign. Participants contribute T records to training and their E records to evaluation; this is within-participant cross-session decoding with pooled training, not a held-out-person study. Older NeuroWaveFusion and published ATCNet checkpoint results used their original preprocessing and epoch contracts, so they are historical references rather than fully controlled new-protocol architectural baselines.

Application acceptance thresholds and action smoothing do not modify all-trial scientific accuracy. Four seconds of signal acquisition must be reported separately from normalization, model inference, action scheduling, and any additional smoothing delay. No live EEG hardware, online human study, physiological explanation of attention weights, clinical utility, or deployment reliability is established by this benchmark.
