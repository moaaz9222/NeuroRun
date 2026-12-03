# NeuroRun-MI implementation and operations

Updated: 2026-10-13. The campaign and release verification are complete. Mean participant balanced accuracy across all three predefined seeds is 71.91% on every original E trial. The primary 70% target is met; the 80% stretch target is not. The model is published in the local application, and the revised scientific paper is rendered and visually verified.

The working model name follows the edited plan: **NeuroRun-MI**. Existing `neurocross` filenames identify this implementation internally.

## Implemented and verified

- Six random-initialized candidates: CNN/TCN, temporal self-attention, spectral-only, simple fusion, cross-attention, and gated cross-attention.
- Correct MATLAB fixation-to-cue conversion and four-second, 22-channel input windows.
- Training-only normalization and within-epoch spectral filtering.
- Pooled pretraining with the held-out run excluded for every participant, followed by participant adaptation.
- Auxiliary classification, supervised contrastive learning, consistency training, mild augmentation, and five-crop input support.
- Trial-aware batch sampling and trial-level averaging of crop probabilities.
- Warm-up/cosine optimization, finite-gradient checks, early stopping, resumable optimizer checkpoints, and immutable experiment manifests.
- Automated pilot, cohort screening, recipe comparisons, three-seed confirmation, all-T refit, and cohort freeze.
- A separate evaluator that verifies every participant/seed bundle before reading E.
- Per-trial predictions, complete classification metrics, result tables, and scientific plots.
- Replay adapter, catalog registration, and four-action controls for a completed release. The new model is hidden until actual trained bundles are published.

GPU integration checks passed on TensorFlow 2.17.1 and the Quadro P3200. All six models passed finite-gradient and save/reload equivalence checks. Optimizer resume, two-second input shapes, and the additional loss functions passed. A synthetic tiny-set overfit check reached 100%; that is a code sanity check, not a generalization result.

| Candidate | Parameters |
| --- | ---: |
| CNN/TCN | 50,376 |
| Temporal self-attention | 59,880 |
| Spectral-only | 3,296 |
| Simple fusion | 65,540 |
| Cross-attention | 70,484 |
| Gated cross-attention | 75,140 |

The GPU integration suite used approximately 642 MiB at its measured peak. Full training with batch size 32 is a different workload; monitor actual memory and epoch timing.

## Run or resume

The completed campaign must not be restarted simply because no training worker is alive. All 252 fits are complete: 222 development fits and 30 final fits. Final E evaluation completed at 20:04 Dubai on 2026-10-13. The training launcher and temporary awake guard have exited. Launch the published application with `scripts/start_neurocross_web.ps1`; use a separate experiment directory for future scientific changes. The pause/resume records below are historical recovery evidence.

The latest requested break began at approximately 06:34 Dubai on 2026-10-13. Training stopped via SIGINT, the hourly follow-up was paused, and the temporary awake guard exited. All 213 completed development jobs were preserved. The interrupted confirmation job was `jobs/temporal/personal/seed2027/run6/A01`, committed at epoch 28 / optimizer iteration 224 in `resume/ckpt-28`; its checkpoint hashes were recorded in `reports/neurocross_mi/pause.json`.

The user explicitly requested resumption at approximately 17:32 Dubai on 2026-10-13. All recorded checkpoint hashes and frozen training-source hashes matched before restarting. The new Windows launcher is PID 21668, WSL worker PID 411, and temporary awake guard PID 9492. Resume was confirmed when the job advanced to epoch 72 / optimizer iteration 576. The pause marker is inactive and the hourly follow-up is ACTIVE again. Future user-requested pauses still require explicit user resumption.

At this resumption checkpoint, the pooled temporal recipe had completed all 81 participant confirmation jobs: all nine participants, all three held-out T runs, and all three seeds. Its mean participant balanced accuracy was 79.42%, and mean participant macro F1 was 79.21%. The individual seed means were 78.55%, 79.17%, and 80.56% balanced accuracy. These are complete T-validation results for that recipe, not E scores. Nine participant-only confirmation jobs remained at startup before the full comparison and final refit. Details are in `reports/neurocross_mi/pooled_confirmation_results.md`.

The user previously requested a break at approximately 07:24 Dubai on 2026-10-12. Training stopped via SIGINT, the hourly automation was paused, and the temporary awake guard released its request. A pause record was saved at that time; the current `reports/neurocross_mi/pause.json` covers the latest user-requested break. The historical `KeyboardInterrupt` log records the intentional stop rather than a training failure.

At the break there were 99 completed development jobs. The interrupted participant-adaptation job was `jobs/temporal/pooled/seed42/run6/A01`, with epoch 25 and optimizer iteration 200 committed in `resume/ckpt-25`. All three recorded checkpoint/weight checksums and the frozen model/training/runner source hashes were verified before resumption.

The user requested resumption at approximately 18:55 Dubai on 2026-10-12. The same campaign restarted with Windows launcher PID 10020, WSL training PID 421, and temporary awake-guard PID 24944. The hourly follow-up is ACTIVE again. Resume was confirmed when A01 advanced from epoch 25 / optimizer iteration 200 to epoch 37 / iteration 296, preserving the completed jobs. Dropout continuation remains subject to the documented framework limitation.

For a future user-requested pause, do not restart or reactivate the follow-up until the user explicitly requests resumption. On an authorized resume, verify the latest recorded checkpoint hashes, mark the pause record inactive, restore the hourly automation, and attach a fresh temporary awake guard to the new launcher.

From PowerShell in `E:\projects\BCI`:

```powershell
& .\scripts\start_neurocross_campaign.ps1
```

The hidden WSL worker continues through training, frozen evaluation, publication of the predefined seed-42 bundles, and report generation. Linux `flock` prevents two campaign workers from writing concurrently. The machine must stay on and awake for GPU computation.

Do not launch a second process to speed up the same campaign. The existing worker owns the GPU and checkpoint files.

For a foreground pilot-only run:

```powershell
wsl -d Ubuntu -- bash scripts/train_neurocross_wsl.sh --stage pilot
```

To refresh the human-readable status snapshot without loading TensorFlow:

```powershell
.\.venv\Scripts\python.exe scripts/neurocross_status.py
```

## Artifacts

| Path | Purpose |
| --- | --- |
| `configs/neurocross_mi/protocol.json` | Predeclared splits, seeds, objectives, and optimization defaults |
| `artifacts/experiments/neurocross_mi/run_v1/provenance.json` | Immutable protocol, training-source hashes, and environment |
| `artifacts/experiments/neurocross_mi/run_v1/job_status.json` | Current campaign stage and job |
| `artifacts/experiments/neurocross_mi/run_v1/jobs/.../progress.json` | Epoch history and committed optimizer checkpoint |
| `artifacts/experiments/neurocross_mi/run_v1/*_summary.json` | Completed development rounds and rankings |
| `artifacts/experiments/neurocross_mi/run_v1/release/freeze.json` | Complete final cohort manifest; created after refit |
| `artifacts/experiments/neurocross_mi/run_v1/evaluation.json` | Actual E predictions and all three seed results, when available |
| `reports/neurocross_mi/gpu_verification.json` | Passed GPU integration checks |
| `reports/neurocross_mi/training.log` | Background worker log |
| `reports/neurocross_mi/STATUS.md` | Refreshable status snapshot |
| `reports/neurocross_mi/run_v1/` | Final metrics CSV, report, and figures, when available |
| `reports/neurocross_mi/registry.json` | Published default-seed application catalog, when available |
| `reports/neurocross_mi/evaluation_audit.json` | Independent complete-cohort and E metric audit, after final evaluation |
| `docs/NEUROCROSS_REPRODUCIBILITY.md` | Runtime, data contract, recovery, reproduction, and final audit commands |

The experiment does not load external weights. The existing ATCNet reproduction and NeuroWaveFusion outputs remain separate.

## Progress interpretation

- Each pilot score concerns one held-out T run for a participant. It is not the final nine-participant E score.
- Candidate selection averages scores within participants before averaging across participants.
- The campaign confirms two shortlisted recipes with seeds 42, 2026, and 2027.
- All 27 participant/seed bundles must exist and pass checksum verification before E evaluation.
- The deployment seed is fixed at 42. The research report includes every predefined seed.
- E was already observed in earlier project work, so the new result remains retrospective.

An hourly follow-up in this chat checks for meaningful stage completion, failures, and overall completion. It should remain quiet during ordinary unchanged progress.

## Completed development checkpoints

The architecture pilot completed all 18 jobs on 2026-10-12: six candidates, participants A01-A03, held-out T run 6, seed 42. Temporal self-attention ranked first at 70.83% mean participant balanced accuracy; ungated cross-attention ranked second at 69.44%. These two candidates advanced to the predefined nine-participant, three-run screening round. Full pilot results are in `reports/neurocross_mi/pilot_results.md` and the immutable `pilot_summary.json`.

At the 02:46 Dubai monitoring snapshot, cohort screening was in progress and 32 development jobs had completed overall. All nine temporal models for held-out run 4 had completed, with 76.62% mean participant balanced accuracy for that single fold. This is T-validation evidence from one fold; complete screening, training-recipe comparisons, confirmation, refit, and E evaluation remain pending.

The hidden Windows guard in `scripts/keep_neurocross_awake.ps1` holds a temporary system-awake request while the current campaign launcher is alive. The display can switch off normally. The guard releases the request when that launcher exits.

At the 05:48 Dubai checkpoint, architecture screening and the temporal training-recipe pilot had both completed. Screening covered all nine participants and held-out T runs 4, 5, and 6: temporal self-attention averaged 75.62% balanced accuracy and 75.52% macro F1; ungated cross-attention averaged 73.07% balanced accuracy and 72.68% macro F1. Both comparisons used seed 42 and equal participant weighting.

The temporal recipe pilot compared ordinary cross-entropy, mild augmentation, supervised contrastive learning with augmentation, two-view consistency with augmentation, and five-crop prediction on A01-A03/run 6. Ordinary cross-entropy remained first at 70.83% mean balanced accuracy. Auxiliary branch supervision was not selected for this temporal-only candidate; its GPU implementation check is separate from a real-data efficacy comparison.

The campaign advanced to pooled temporal training and participant adaptation, with 78 distinct development jobs completed at that snapshot. Confirmation across three seeds, all-T refit, complete-cohort freeze, and E evaluation remain pending. Full development tables are in `reports/neurocross_mi/screening_results.md`. The reporting-only `scripts/audit_neurocross_development.py` independently checks completed round labels, splits, predictions, metrics, artifact hashes, and rankings from T records.

The development audit passed for all 78 distinct completed jobs across the pilot, screening, and recipe-pilot rounds. The audit verified recorded labels against the nine original T files and independently recomputed accuracy, balanced accuracy, and macro F1. Its evidence is saved in `reports/neurocross_mi/development_audit.json`.

At the 20:00 Dubai checkpoint on 2026-10-12, pooled-adaptation comparison had completed all nine participants and all three held-out T runs. Pooled temporal training followed by participant adaptation averaged 78.55% balanced accuracy and 78.40% macro F1, compared with 75.62% and 75.52% for temporal participant-only training. The observed development improvement was 2.93 percentage points; six participants improved and three declined. Cross-attention participant-only training remained at 73.07% balanced accuracy.

The predefined finalists are temporal pooled adaptation and temporal participant-only training. Confirmation is running with seeds 42, 2026, and 2027, reusing completed seed-42 jobs. There were 108 distinct completed development jobs at this checkpoint, including three shared source fits. `reports/neurocross_mi/adaptation_results.md` records the full comparison. The development audit now also checks every shared source's all-participant fold exclusions and the adapted models' source-weight and normalization contracts.

The extended development audit passed all 108 distinct completed jobs across four completed rounds, including the three shared source fits. The protocol and frozen source hashes matched, held-out runs were excluded from pooled training for every participant, and each adaptation retained its source normalization. E was not read by this audit.

## Recovery and maintenance

At the 18:39 Dubai heartbeat on 2026-10-13, the worker and launcher had unexpectedly exited during `release/seed42/A09`, with no Python error recorded. The pause marker remained false. The committed epoch-2 checkpoint passed all 178 tensor reads, HDF5 and normalization checks, and optimizer iteration 18 matched. All frozen training source hashes remained unchanged. The launcher restarted at 18:45 Dubai with PID 24200, WSL worker PID 407, and awake-guard PID 14132. Recovery was confirmed when A09 completed all 32 fixed epochs with optimizer iteration 288 and the campaign advanced to seed 2026's shared refit. Ten of 30 final fits had completed, covering all nine seed-42 participant models and its shared source. `reports/neurocross_mi/recovery_20261013T1445Z.json` records this recovery separately from the older shutdown evidence. E remains unread by the new experiment.

The independent post-evaluation checker `scripts/audit_neurocross_evaluation.py` is prepared and its eight targeted corruption/coverage tests passed. Run it only after complete-cohort freeze and evaluation. It verifies all 27 model artifacts, fixed final epochs, all 2,592 original E trials per seed, original labels and artifact flags, probabilities, per-class and aggregate metrics, participant weighting, and the bootstrap interval. It does not train or select models. Until it runs on the completed release, this is verification tooling rather than a passed final audit.

```powershell
.\.venv\Scripts\python.exe scripts/audit_neurocross_evaluation.py
```

At the 18:31 Dubai checkpoint on 2026-10-13, all 222 development jobs were complete, including both finalists' 81 participant confirmation fits and the nine pooled source fits. Pooled temporal training/adaptation was selected at 79.42% mean participant balanced accuracy and 79.21% mean participant macro F1. Participant-only temporal training scored 75.95% and 75.82%, respectively. The complete paired improvement was 3.47 percentage points in balanced accuracy. These are T-validation results from selected checkpoints; E is still unread by the new experiment.

`release/selection.json` fixes shared refit duration at 97 epochs and participant adaptation durations at 34, 17, 31, 16, 26, 24, 30, 27, and 32 epochs for A01-A09. The recipe uses all 2,592 T trials for each seed's shared fit, then each participant's 288 T trials for adaptation. There are 30 final fits: three shared fits and 27 participant/seed bundles. At that snapshot four final fits had completed and seed 42/A04 was in progress. Every final participant bundle must be frozen before E scoring. Full confirmation results are in `reports/neurocross_mi/confirmation_results.md`.

The complete development audit passed all 222 distinct jobs across all five completed rounds, including the nine shared fits. Original T labels, complete round coverage, trial separation, probabilities, independently recomputed metrics, checkpoint hashes, shared initialization provenance, fixed source normalization, and frozen code/protocol hashes passed. No E records were read during this audit. `reports/neurocross_mi/development_audit.json` stores the latest evidence.

After a user-reported unexpected laptop shutdown on 2026-10-12, all 108 completed development jobs passed the extended audit. The interrupted shared fit was `jobs/temporal/pooled/seed2026/run4/shared`, committed at epoch 116 / optimizer iteration 7,888. `scripts/check_neurocross_checkpoint.py` read all 178 checkpoint tensors, selected HDF5 weights, and normalization tensors successfully. Evidence is saved in `reports/neurocross_mi/checkpoint_verification.json`.

The campaign restarted at approximately 23:05 Dubai with Windows launcher PID 22160, WSL worker PID 409, and awake-guard PID 18448. Recovery was confirmed when the shared fit reached epoch 121 / optimizer iteration 8,228. The frozen training sources and protocol remained unchanged; the hourly automation remained ACTIVE. `reports/neurocross_mi/recovery.json` records the recovery. The checkpoint-reader diagnostic uses the normal WSL GPU visibility because forcing `CUDA_VISIBLE_DEVICES=-1` caused native device enumeration to abort in this environment; the diagnostic itself reads checkpoint tensors into host arrays.

When no campaign worker is active, inspect a committed checkpoint with:

```powershell
wsl -d Ubuntu -- bash scripts/neurocross_gpu.sh scripts/check_neurocross_checkpoint.py
```

Keep `neurocross.py`, `neurocross_training.py`, and `train_neurocross.py` unchanged while this campaign runs. Their hashes are part of immutable provenance. Do not edit Python source during a TensorFlow run: AutoGraph can inspect source while tracing functions.

If the process is interrupted, inspect the last error and restart with the same command. Resume restores optimizer state and deterministic epoch-based data order. Exact dropout continuation across TensorFlow/device versions is not claimed.

If a scientific change is necessary, stop the specific worker cleanly, preserve the existing experiment, and start a separately named experiment with new provenance. Never rewrite a stored hash to bypass the resume guard.

Completed reports and checkpoints should be backed up before cleaning temporary integration-test artifacts. Existing application and paper results must remain intact.

## Verified final release

| Result | Measured value |
| --- | ---: |
| Mean participant E balanced accuracy, three seeds | 71.91% |
| Mean participant macro F1, three seeds | 71.05% |
| Participant bootstrap 95% interval for seed-averaged BA | 62.69%-80.53% |
| Seed 42 / 2026 / 2027 E balanced accuracy | 70.83% / 71.72% / 73.19% |
| Deployment seed-42 pooled precision / recall / F1 | 71.36% / 70.83% / 70.94% |
| CPU decision-tick p50 / p95 | 75.60 / 100.77 ms |
| GPU decision-tick p50 / p95 | 73.98 / 105.70 ms |
| Signal acquisition before inference | 4.0 seconds |

The independent final audit passed all 27 participant/seed models, three shared source refits, 7,776 prediction rows (2,592 original E trials per seed), original labels/artifact flags, source and artifact hashes, fixed epoch/optimizer counts, all per-class/scalar metrics and participant bootstrap aggregation. CPU and GPU checks each reproduced all 2,592 default-seed predictions and 432 sequential replay windows. Annotation-label independence, four action mappings, invalid-window rejection and participant/model binding passed. Windows uses TensorFlow 2.20.0; WSL uses 2.17.1. MNE 1.11.0 was added to the WSL replay environment after training with the numerical/training packages pinned; the original frozen model/training/runner hashes remain unchanged.

The real HTTP service passed catalog, complete deployment-cohort, seed-42 accuracy and first-prediction parity checks. Browser verification showed the new model, all four actions, actual EEG decisions and 60 FPS. The results page displays the deployment score rather than substituting the three-seed research mean. Its threshold note now reads the actual catalog thresholds, correcting an inherited 40% display for the new 25% policy. A matching participant guard was added to the replay adapter after campaign completion; scientific weights and selection were not changed.

All 55 repository tests passed, targeted Python checks and JavaScript syntax passed. The campaign records 17,303 committed epochs with 15.90 hours of recorded epoch timers; this excludes pauses, preparation and uncommitted lost work. The separate six-architecture integration check measured 642 MiB peak GPU allocation; a continuous full-campaign peak was not recorded.

Deliverables:

- `reports/neurocross_mi/run_v1/RESULTS.md`, `MODEL_CARD.md`, `ABLATIONS.md`, metrics CSV and scientific PNG/SVG figures.
- `reports/neurocross_mi/evaluation_audit.json`, CPU/GPU replay verification, `web_verification.json` and `training_costs.json`.
- `docs/NEUROCROSS_REPRODUCIBILITY.md` with the exact contracts and verification commands.
- `output/pdf/NeuroRun_MI_Research_Paper.pdf`: 23 pages, 40 scientific figures, 28 tables, 9 equations and 39 cited references; no frontend screenshots. All rendered pages passed visual review. Authors and affiliation match the requested original paper; Nadia's surname remains unspecified as requested.
- `output/NeuroRun_MI_Paper_Source.zip`: manuscript, figures, references, scientific code, metrics and reproduction evidence.

The previous paper, historical models/results and frozen provenance remain preserved. The new result is a retrospective within-participant cross-session benchmark with T-only selection; no unseen-person or live-hardware result is claimed.

## Remaining research directions

- Additional published-architecture retraining, wavelet alternatives, bidirectional attention, external pretraining, and ensembles remain separate follow-on experiments rather than completed claims.
