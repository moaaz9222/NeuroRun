# NeuroRun: Architecture and Experimental Plan

**Project:** NeuroRun  
**Date:** 2026-10-11  
**Status:** Completed: training, complete-cohort freeze, audited E evaluation, CPU/GPU replay integration, model card and revised scientific paper (2026-10-13). Mean participant E balanced accuracy is 71.91%; the primary 70% target is met and the 80% stretch target is not.
**Working model name:** NeuroRun. 
**Document scope:** Plan the new four-class EEG model. Creating this document does not start training or change the application.

## 1. Objective and success criteria

Develop a new motor-imagery decoder for left hand, right hand, both feet, and tongue. The design may replace NeuroWaveFusion completely; its architecture is not a constraint.

- **Primary target:** At least 70% mean participant balanced accuracy on all nine BCI Competition IV 2a session-E recordings.
- **Stretch target:** 80% under the same evaluation protocol.
- **Primary deliverable:** A model trained by this project, with reproducible code, configuration, checkpoints, and per-trial predictions.
- **Secondary goals:** Strong macro F1, consistent improvements across participants, manageable GPU memory use, and measured inference latency.
- **Reporting rule:** These percentages are objectives, not forecasts or existing results. Report the actual outcome even if the target is missed.

The headline result must include all 2,592 E trials. Do not substitute the best participant, a favorable seed, selected classes, or only high-confidence predictions. Single-model and ensemble results must have separate labels.

Session E has already been evaluated during earlier project work. This is a **retrospective benchmark study with T-only model selection**, not a new blind evaluation or proof of generalization to unseen people.

## 2. Starting point and preserved evidence

Existing four-class results are historical reference points:

| Model | Weight origin | Mean participant balanced accuracy |
| --- | --- | ---: |
| NeuroWaveFusion-v2 | Trained locally from random initialization | 56.52% |
| Previous temporal-only variant | Trained locally from random initialization | 57.25% |
| Previous wavelet-only variant | Trained locally from random initialization | 52.43% |
| Official ATCNet checkpoint reproduction | Published pretrained checkpoints | 81.10% |

Sources: `artifacts/models/fusion_v2/bnci_fusion_evaluation.json`, `reports/v3/bnci4_evaluation.json`, and `output/paper/metrics/summary_metrics.csv`.

The ATCNet reproduction demonstrates an existing result on these recordings. It is not a freshly trained, independently selected baseline under the new protocol. For a controlled architectural comparison, retrain a reference architecture using the new splits and training budget.

Preserve existing models, reports, paper outputs, and the scientific implementation in `src/neurorun/models/fusion.py`. Write new experiments to separate directories.

The repository already contains preliminary, unvalidated NeuroMSAT drafts in `src/neurorun/models/msat.py`, `scripts/train_msat.py`, `scripts/train_msat_wsl.sh`, and `tests/test_msat.py`. Audit these as possible scaffolding. They are not an implementation or a validated result of the full design below.

## 3. Data and task definition

### Primary dataset: BCI Competition IV 2a / BNCI2014-001

| Property | Planned use |
| --- | --- |
| Participants | All nine, A01-A09 |
| Input channels | 22 EEG channels; exclude the three EOG channels |
| Sampling rate | Native 250 Hz |
| Classes | Left hand, right hand, both feet, tongue |
| Session T | 288 trials per participant, six runs of 48 trials |
| Session E | 288 trials per participant, six runs of 48 trials |
| Total T trials | 2,592 before validation splits |
| Total E trials | 2,592 for final retrospective evaluation |

Use a documented label map and stable identifiers containing participant, session, run, and trial. Save source hashes and split manifests before training.

### Epochs and preprocessing

1. Verify the loader's event convention: fixation onset and imagery cue onset are different events.
2. Start with the imagery interval `[cue + 0.0 s, cue + 4.0 s)`, giving 1,000 samples. This is a proposed change from the previous 1,125-sample input and must be documented.
3. Use the same epoch definition for newly trained comparison models. Existing checkpoint reproduction keeps its original input contract.
4. Fit per-channel normalization on training data only. Preserve amplitude variation within each trial; avoid automatically standardizing every short crop to unit variance.
5. Start the temporal branch with minimally processed EEG. Specify the filter bank independently for the spectral branch.
6. Record filter order, frequency response, padding, reference, physical units, and boundary handling. Do not allow validation samples to influence training transforms.
7. Retain artifact flags for stratified reporting; do not feed them to the classifier or exclude difficult E trials from headline scores.

Completed-window offline processing and continuous causal replay are different settings. Any noncausal filter must be identified as such. A later replay integration must use a defined signal-processing contract and report acquisition-window delay separately from computation time.

### Secondary dataset: PhysioNet

Keep the existing PhysioNet binary benchmark separate. Its current label set and acquisition setup do not match the four-class task directly.

Optional later work may use compatible motor-imagery records for self-supervised pretraining or an explicitly defined shared-label task. This requires channel mapping, resampling, preprocessing checks, and exclusion of downstream evaluation records from pretraining. Do not concatenate its binary labels into the four-class training set.

## 4. Proposed architecture

Build two main candidates with a shared temporal backbone. Start the main research track from random initialization; record any later external checkpoint use as a separate experiment.

### Candidate A: NeuroCross-MI Temporal

```text
22-channel EEG epoch
  -> Parallel temporal convolutions at several kernel sizes
  -> Learned spatial filtering across EEG channels
  -> Compact sequence of temporal tokens
  -> Positional information + lightweight self-attention
  -> Residual dilated TCN
  -> Temporal pooling
  -> Four-class classifier
```

This is the strong temporal reference for the new design. It combines established ideas and does not depend on the previous wavelet-fusion architecture.

### Candidate B: NeuroCross-MI Fusion

```text
                           Same EEG epoch
                           /            \
          Temporal convolution branch   Spectral filter-bank branch
          + spatial feature learning    + spatial feature learning
          + temporal tokens             + local log-power tokens
          + self-attention              + time/band identifiers
                           \            /
                       Cross-attention update
                      + learned residual gate
                               |
                          Dilated TCN
                               |
                        Temporal pooling
                               |
                       Four-class classifier
```

The two branches are complementary representations of the **same EEG signal**, not independent sensing modalities.

### 4.1 Temporal branch

- Begin with parallel temporal kernels of 16, 32, and 64 samples, subject to T-only validation.
- Learn spatial combinations of the 22 EEG channels using depthwise spatial convolutions.
- Use normalization, nonlinearities, and moderate downsampling to obtain a short sequence of feature vectors.
- Start with a feature width of 48 or 64 and approximately 16-32 temporal tokens for a four-second epoch.
- Use one compact self-attention block initially, with two or four heads, residual connections, and layer normalization.
- Encode token position explicitly. Kernel length alone does not enforce a precise frequency passband.

### 4.2 Spectral branch

- Initial filter-bank proposal: 4-8, 8-13, 13-20, 20-30, and 30-40 Hz. These bands are starting hypotheses rather than selected optima.
- Learn spatial filters within each band before extracting local log-variance or log-power features.
- Compute power over sufficiently long local windows, initially approximately 0.5-1.0 seconds, rather than treating every raw sample as a reliable power estimate.
- Preserve multiple time windows and band identities. Project these features to the same embedding width as the temporal branch.
- Save the center time and support of each token so that cross-attention receives meaningful temporal information. The two sequences do not need identical token counts.
- Compare against a wavelet time-frequency representation as a bounded alternative after the filter-bank implementation works. Keep rich time-frequency structure until fusion.

This branch draws on filter-bank spatial learning and variance-based features exemplified by FBCNet [3].

### 4.3 Cross-attention and gated fusion

For the first implementation, temporal tokens provide queries and spectral tokens provide keys and values:

```text
U = CrossAttention(Q = temporal_tokens,
                   K = spectral_tokens,
                   V = spectral_tokens)
G = sigmoid(Linear(concat(temporal_tokens, U)))
F = temporal_tokens + G * U
```

Apply appropriate normalization and an output projection so tensor dimensions agree. The residual path preserves the temporal representation while the learned gate controls the spectral update.

Start with one cross-attention block. Bidirectional exchange is a later ablation, not an initial requirement. A single pooled key/value token would remove meaningful attention selection, so neither branch should be collapsed to one vector before fusion.

Attention and gate values describe model computations; they do not establish mental concentration, artifact removal, or anatomical source localization.

### 4.4 Temporal head and classifiers

- Use a small residual TCN with candidate dilation factors 1, 2, and 4.
- Calculate its receptive field on the downsampled token sequence before choosing depth.
- Start with mean pooling; compare mean-plus-log-variance pooling in a controlled ablation if justified.
- Output four logits and use softmax probabilities for reporting.
- Add lightweight auxiliary classifiers to the two branches during training. Remove these auxiliary heads from the deployed inference path.

Adding blocks increases parameter count. Dilation extends receptive field without increasing the kernel's number of coefficients, but it does not make an entire added TCN free.

### 4.5 Resource budget

Target a compact model, initially approximately 50,000-300,000 trainable parameters. This is a design budget, not a measured model size.

Use batch size 16 or 32 initially on the Quadro P3200 with 6 GB VRAM. Measure peak memory before scaling. Prefer short feature-token sequences over attention on all raw samples. Begin with float32; benchmark mixed precision separately because this GPU may not benefit.

## 5. Training strategy

### 5.1 Establish a controlled baseline

Train Candidate A first with ordinary cross-entropy. Reproduce one published architecture, preferably ATCNet or TCFormer, under the same new data protocol when feasible. Keep published-weight reproduction clearly separate from training performed here.

### 5.2 Pooled training followed by participant adaptation

Compare participant-only training with a shared initialization learned across participants:

1. For validation run `r`, exclude T run `r` from **every** participant before pooled training.
2. Train the shared model on the remaining 2,160 trials: 9 participants x 240 trials.
3. Copy the same shared checkpoint into nine participant models.
4. Fine-tune each copy using only that participant's 240 training trials.
5. Validate on the participant's 48 trials from held-out run `r`.

Balance participants and classes in pooled batches. Fit shared normalization on pooled training records only; keep that normalization fixed during adaptation in the initial implementation. Participant-specific normalization is a separate experiment.

Validation trials must be excluded from pretraining, augmentation statistics, fine-tuning, and contrastive pair construction. The shared checkpoint must never have seen a participant's held-out run.

Pooled learning can help or cause negative transfer. Keep the participant-only version as a comparison, and label this protocol as participant adaptation rather than leave-one-subject-out generalization.

### 5.3 Augmentation and overlapping windows

Initial candidates are small amplitude scaling, mild additive noise, limited channel dropout, and cue-valid temporal crops. Tune their strengths using T only.

- Split original trials before creating crops or other augmented views.
- Keep all views from a trial within its original split.
- Compare full-epoch training with five overlapping two-second crops starting at 0, 0.5, 1.0, 1.5, and 2.0 seconds after the cue.
- Verify that every crop lies inside the labeled imagery interval and that the architecture supports the chosen input length.
- Sample or weight by original trial so that correlated crops do not dominate training.
- For a crop-based system, define trial prediction as the mean crop probability vector, selected using T-only validation.

Five crops produce five training views, not five independent trials. Do not assume a fixed 10-15 percentage-point gain. Avoid left/right channel swaps or aggressive time transformations unless their label semantics are explicitly justified.

### 5.4 Auxiliary and representation losses

Introduce extra objectives separately so their effects can be measured:

```text
L = CE(main_prediction, label)
  + lambda_aux * [CE(temporal_head, label) + CE(spectral_head, label)]
  + lambda_contrast * supervised_contrastive_loss
  + lambda_consistency * within_trial_prediction_consistency
```

Start with `lambda_aux = lambda_contrast = lambda_consistency = 0`. Enable auxiliary supervision first for the fusion candidate. Evaluate contrastive learning and crop consistency in separate experiments before combining them.

Contrastive batches should include positive examples from different original trials where possible, not only two crops of one trial. Use a training-only projection head and class-balanced batches. Cross-participant positives are an explicit hypothesis to test. MVCNet provides a relevant precedent for supervised contrastive EEG learning [4].

### 5.5 Initial optimization defaults

| Setting | Initial proposal |
| --- | --- |
| Optimizer | AdamW |
| Learning rate | 1e-3 for initial training; 1e-4 for adaptation |
| Weight decay | 1e-4; avoid unintentionally duplicating equivalent regularization |
| Maximum epochs | 200 initial / shared-training epochs; 100 adaptation epochs |
| Early stopping | Patience 30 initial / shared training; 20 adaptation |
| Checkpoint criterion | Validation balanced accuracy; validation cross-entropy breaks ties |
| Learning-rate schedule | Short warm-up followed by a documented cosine schedule |
| Dropout | Start around 0.3; test stronger dropout only if supported by learning curves |
| Gradient clipping | Global norm 1.0 |
| Screening seed | 42 |
| Confirmation seeds | 42, 2026, 2027 |

These are initial configurations, to be recorded before each bounded experiment. Use the same budget and selection rule for paired model comparisons. Validation-driven choices are development decisions, not independent performance estimates.

## 6. Bounded experiment sequence

| Stage | Work | Decision or deliverable |
| --- | --- | --- |
| 0. Audit | Check labels, units, event timing, shapes, normalization, draft code, and GPU execution | Versioned protocol and split manifests |
| 1. Smoke tests | Forward/backward pass, tiny-subset overfit, save/reload, interruption/resume, memory and speed measurement | Working training infrastructure; no performance claim |
| 2. Architecture pilot | A01-A03, held-out T run 6, seed 42; maximum six predeclared candidates | Shortlist at most two candidates |
| 3. Cohort screening | Both shortlisted candidates; all nine participants; held-out T runs 4, 5, and 6; seed 42 | All-participant comparison and failure analysis |
| 4. Confirmation | Repeat shortlisted configurations with seeds 2026 and 2027; compare participant-only and pooled adaptation in bounded rounds | Final architecture and training recipe selected using T only |
| 5. Final refit and freeze | Train the selected recipe on all eligible T data using the fixed refit procedure | Frozen models, normalizers, manifests, and hashes |
| 6. E evaluation | Run the frozen models on all nine E sessions | Per-trial predictions, metrics, uncertainty, figures, and model card |
| 7. Product integration | Add the selected model to the existing replay system and verify four-action mapping | Application integration with measured latency |

The pilot cohort is fixed by participant ID, not chosen for favorable historical E performance. Confirmation must include all nine participants.

Suggested pilot candidates: temporal backbone without attention, Candidate A, spectral-only branch, simple two-branch fusion, ungated cross-attention fusion, and Candidate B. Use cross-entropy for this first architecture comparison; later loss experiments form separately identified rounds.

One complete candidate/configuration at nine participants x three validation runs x three seeds requires **81 participant training or adaptation jobs**. Pooled adaptation additionally requires one shared fit per fold and seed, which can initialize all nine adaptations. Reuse a shared fit only when its architecture, training data, configuration, and seed are identical.

Measure seconds per epoch, actual epochs, memory, and checkpoint overhead in Stage 1. Estimate wall-clock cost from these measurements before expanding the matrix. Do not promise a training duration based only on GPU model or parameter count.

### Selection and final refit rules

1. Rank configurations by the mean participant balanced accuracy, first averaging folds and seeds within each participant.
2. Use mean participant macro F1 as the first tie-breaker and lower model complexity as the second.
3. Save the complete experiment ledger, including failed or underperforming candidates.
4. Before reading E for the new experiment, fix the architecture, normalization, crop policy, loss weights, optimizer schedules, seed list, and refit epoch counts.
5. Derive fixed refit lengths from T validation checkpoints: use the rounded median selected epoch per participant/stage across development folds and seeds. For the shared stage, use a global median across its development fits. Record the exact rule and values.
6. Refit shared training on all 2,592 T trials, then adapt on each participant's 288 T trials if pooled adaptation was selected. Refit participant-only models on their 288 T trials if that recipe was selected.
7. Use deterministic refit schedules with fixed durations; do not select final checkpoints using E. Freeze all nine participant models for every predeclared confirmation seed before scoring any of them.
8. Report all predefined seed results and their mean/spread. Treat seed 42 as the default deployable instance unless a different T-only choice was fixed in advance. Do not choose the best E seed.

Any architectural revision after seeing the new E results creates another retrospective development cycle and must be labeled accordingly.

## 7. Ablations and research contribution

Prioritize experiments that answer a specific question:

| Comparison | Question |
| --- | --- |
| Single-scale vs multi-scale temporal convolutions | Does temporal scale diversity help? |
| Temporal backbone with vs without self-attention | Does global token interaction help? |
| Temporal-only vs spectral-only vs simple fusion | Do the representations provide complementary information? |
| Simple fusion vs cross-attention | Is feature interaction better than ordinary fusion? |
| Ungated vs gated cross-attention | Does controlling the spectral update improve performance or stability? |
| Candidate B with vs without TCN | Does sequential modeling add value after attention? |
| Participant-only vs pooled training + adaptation | Does shared training help participants overall? |
| Cross-entropy vs auxiliary / contrastive / consistency objectives | Which training objectives contribute? |
| Full epochs vs overlapping crops | Does crop-based training improve trial-level generalization? |
| Filter-bank vs wavelet spectral representation | Which representation is useful at comparable complexity? |

Keep common components, splits, seed sets, and optimization budgets fixed for each paired ablation. Do not run the entire Cartesian product of all ideas.

The potential contribution is an experimentally supported design for temporal-spectral interaction and participant adaptation. Attention, TCNs, filter banks, and contrastive losses are established methods. A claim of research novelty requires a focused literature review and evidence beyond a new model name.

## 8. Evaluation and reporting

Calculate metrics from saved trial-level labels and probabilities, using a shared evaluator:

- Accuracy and balanced accuracy for every participant and their participant mean.
- Per-class precision, recall, F1, specificity, and support; macro and weighted averages.
- Macro F1 as both mean participant F1 and pooled-trial F1, labeled separately.
- Confusion matrices, Cohen's kappa, and Matthews correlation coefficient.
- One-vs-rest ROC AUC and average precision when defined, with the aggregation convention stated.
- Log loss, multiclass Brier score, and calibration error with a fixed bin definition.
- Seed variability, participant variability, and participant-level paired bootstrap intervals for model differences.
- Parameter count, measured peak GPU memory, training duration, and CPU/GPU inference latency.

For uncertainty estimates, preserve participant grouping; overlapping crops are never independent statistical observations. With only nine participants, interval estimates and generalization claims need appropriately limited interpretation.

Keep command acceptance, confidence thresholds, and game score separate from classifier accuracy. If a confidence gate is deployed, choose it using T validation and report both coverage and accuracy among accepted predictions alongside all-trial metrics.

Scientific figures should include the architecture, split protocol, training curves, confusion matrices, per-participant comparison, ablations, and calibration. Attention maps may be exploratory visualizations, not evidence of identified neural sources.

## 9. Implementation layout and reproducibility

The following are proposed new paths, not existing completed deliverables:

```text
configs/neurocross_mi/protocol.json
configs/neurocross_mi/experiments/*.json
src/neurorun/models/neurocross.py
src/neurorun/models/neurocross_training.py
scripts/train_neurocross.py
scripts/train_neurocross_wsl.sh
scripts/evaluate_neurocross.py
scripts/report_neurocross.py
tests/test_neurocross.py
tests/test_neurocross_integrity.py
artifacts/experiments/neurocross_mi/<experiment_id>/
artifacts/models/neurocross_mi/<release_id>/
reports/neurocross_mi/<experiment_id>/
```

Use the existing WSL GPU environment identified by `reports/fusion/gpu_runtime_path.txt` and its helper `scripts/gpu_environment.sh` where compatible. Record actual TensorFlow, CUDA, cuDNN, driver, and package versions. Keep the application environment separate from experimental GPU dependency changes.

Every experiment should save:

- Source-data, code, configuration, and checkpoint hashes.
- Original-trial split manifests and augmentation/crop parent IDs.
- Architecture summary, parameter count, normalization state, and filter settings.
- Seeds, optimizer state, scheduler state, and resumable checkpoints; preserve random-generator and data-order state where supported, and disclose limits to exact replay.
- Per-epoch training/validation histories and checkpoint-selection reasons.
- Validation probabilities, trial-level E probabilities after freeze, and metrics derived from those saved predictions.
- Job status, logs, elapsed time, peak memory, and any failed runs.

Required verification should cover leakage prevention, cue alignment, class mapping, finite gradients, temporal/spectral tensor compatibility, save/reload prediction equivalence, valid resume behavior, and trial-level metric calculation. A label-shuffling diagnostic may be used to investigate suspiciously high validation performance.

## 10. Optional extensions after the core comparison

1. **Bidirectional cross-attention:** Test whether spectral queries attending to temporal tokens add value beyond the simpler directional update.
2. **Self-supervised external pretraining:** Use compatible EEG data with documented channel mapping and downstream evaluation exclusions. This is a separate track with its own provenance.
3. **Small ensemble:** Average probabilities from complementary models or predefined seeds only if T validation supports it. Report it separately from the single-model result and measure additional latency.
4. **Distillation:** If an ensemble is useful, investigate a smaller student trained from training-set teacher outputs. Disclose whether any teacher uses external pretrained weights.
5. **Fresh external validation:** Acquire or identify an untouched compatible dataset to test transfer; use a separate protocol rather than treating the already-observed E set as fresh evidence.

These extensions should not delay a sound single-model baseline and the core gated-fusion experiment.

## 11. Completion checklist

- [x] Freeze the first development protocol and data manifests.
- [x] Audit the existing scaffolding and verify the GPU runtime.
- [x] Implement and verify the temporal reference.
- [x] Implement spectral tokens, cross-attention, and gated fusion.
- [x] Complete bounded architecture screening.
- [x] Compare participant-only and pooled-adaptation training.
- [x] Test useful augmentation and additional temporal objectives individually; branch auxiliary supervision is not applicable to the temporal finalists.
- [x] Confirm finalists across all participants and predefined seeds.
- [x] Refit using T only and freeze all final artifacts.
- [x] Evaluate all E trials and publish complete metrics.
- [x] Produce the model card, ablation report, and reproducibility instructions.
- [x] Integrate the selected model and verify replay behavior and latency.
- [x] Update the scientific paper only with measured new results.

## 12. Primary technical references

These works motivate components and comparisons; their reported scores are not promises for this implementation or automatically comparable across protocols.

1. **TCFormer:** Multi-kernel convolution, Transformer encoding, and temporal convolutional decoding. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12475102/) · [Official code](https://github.com/Altaheri/TCFormer).
2. **MSVTNet:** Multi-scale spatiotemporal features, self-attention, and auxiliary branch supervision. [Official code and paper citation](https://github.com/SheepTAO/MSVTNet).
3. **FBCNet:** Filter-bank representations, learned spatial filtering, and variance features. [Official code](https://github.com/ravikiran-mane/FBCNet) · [Paper](https://arxiv.org/abs/2104.01233).
4. **MVCNet:** Multi-view EEG learning and supervised contrastive objectives. [Official code](https://github.com/wzwvv/MVCNet).
5. **ATCNet:** Attention and temporal convolutions for motor-imagery decoding. [Official code](https://github.com/Altaheri/EEG-ATCNet). Inspect the upstream train/validation/test workflow before adapting it.
6. **EEGNeX:** Convolutional EEG decoding and an alternative comparison model. [Official code](https://github.com/chenxiachan/EEGNeX).
7. **Attention Is All You Need:** The multi-head attention formulation. [Paper](https://arxiv.org/abs/1706.03762).
8. **An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling:** Temporal convolutional network foundations. [Paper](https://arxiv.org/abs/1803.01271).
9. **Cropped Training:** EEG training using overlapping signal crops and trial-level interpretation. [Author's technical discussion](https://robintibor.github.io/eeg-deep-learning-phd-thesis/CroppedTraining.html).

When reusing source code, record its repository, commit, license, and modifications in the project's third-party notices. When using a checkpoint, record its origin and training provenance separately from the architecture source.
