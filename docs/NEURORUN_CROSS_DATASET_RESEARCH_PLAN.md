# NeuroRun-MI: Cross-Dataset Research and Implementation Plan

**Prepared:** 18 October 2026  
**Reviewed and revised:** 19 October 2026  
**Status:** Detailed research plan; new experiments have not started.  
**Working version:** NeuroRun-MI v2; implementation namespace `neurotransfer_mi`.  
**Purpose:** Develop a defensible contribution in efficient motor-imagery EEG decoding and assemble evidence suitable for a strong journal submission. Q1 is a publication ambition, not a promised outcome or an accuracy threshold.

## 1. Decisions at a glance

| Decision | Initial commitment |
| --- | --- |
| Main research question | Can a small decoder transfer knowledge across EEG datasets more effectively when distillation accounts jointly for observed electrodes and elapsed imagery duration? |
| Proposed contribution | A student conditioned on sensor/time budgets, trained with a dense teacher observing the same temporal prefix; distillation strength is determined by teacher benefit measured on held-out source participants at each budget. |
| Main operating point | Eight genuinely measured electrodes, two seconds of imagery, six labeled calibration trials per class. |
| Primary endpoint | Participant-mean balanced-accuracy difference against the strongest development-selected, matched-budget distillation baseline on the reserved Yang2025 two-class cohort. |
| Main source datasets | BCI IV-2a training session T, OpenBMI MI, and Cho2017 MI. |
| Optional source | PhysioNet imagery runs, admitted through a predefined incremental-value experiment. |
| Reserved external data | Yang2025 two-class cohort for the primary early-decision study. Ma2022 is an offline replication candidate; a second raw cohort for causal replication must pass the admission gate before any external outcomes are examined. |
| Four-class evidence | All nine BCI IV-2a participants, with T-only development and full E evaluation; explicitly retrospective. |
| Student | Lightweight coordinate-aware spatial aggregation, temporal convolutions, and a small TCN; a single model supports multiple budgets. |
| Teacher | A stronger source-trained model first; CBraMod or MIRepNet checkpoints are additional candidates only after a pretraining-overlap audit. |
| Hardware | Existing Quadro P3200, 6 GB VRAM; separate environment and measured compute gates. |
| Development strategy | Establish data integrity and strong controls before expanding architecture complexity. |

The planned mechanism is a **candidate contribution**. A full nearest-prior-methods review and controlled experiments must establish its distinction and value. Simply combining datasets, adding attention, using a foundation model, reducing channels, or applying knowledge distillation is already established work.

## 2. Verified starting point and preservation

The completed NeuroRun-MI v1 experiment provides an audited reference:

| Item | Verified result |
| --- | --- |
| Dataset/task | BCI IV-2a, nine participants, four imagery classes |
| Mean participant balanced accuracy across three fixed seeds | 71.9136% |
| Mean participant macro F1 | 71.0521% |
| Participant-bootstrap 95% interval for balanced accuracy | 62.69–80.53% |
| Evaluation coverage | All 2,592 E trials per seed; 7,776 repeated prediction rows |
| Deployment seed and accuracy | Seed 42; 70.8333% |
| Training cost recorded | 252 fits; 17,303 committed epochs; 15.90 summed epoch-hours |
| Serialized model parameters | 59,880, including unused auxiliary/projection heads |
| CPU replay decision computation | Approximately 75.60 ms median / 100.77 ms p95 |
| Signal acquisition before that computation | Four seconds |

Evidence: `reports/neurocross_mi/release_verification.json`, `reports/neurocross_mi/run_v1/MODEL_CARD.md`, and `artifacts/experiments/neurocross_mi/run_v1/evaluation.json`.

The old ATCNet checkpoint reproduction scored 81.10% under its historical input contract. It is not a controlled new-protocol baseline. Retrain comparison models with matched data access and document their weight origins.

BCI session E was already observed. Neither retraining nor a new folder makes that cohort an untouched evaluation. The new external cohorts supply the stronger generalization evidence.

Preserve the completed model/trainer/evaluator, protocol, experiment tree, published bundles, application registry, old paper, and source archives. Build the new study in a separate namespace and environment. Some historical documentation contains stale operational wording; completion manifests and audits are the authority for v1 status.

## 3. Literature position and novelty boundary

### 3.1 Closest work to compare against

The review below was checked on 18 October 2026. An abstract establishes relevance, not a complete reproduction specification. Full methods, supplements, code versions, and data exposure must be recorded before implementation.

| Work | What is already established | Required consequence for this study |
| --- | --- | --- |
| ATCNet [R1] | Convolution, attention, and temporal convolution for MI | Architecture blocks alone are not our novelty; include a controlled reference. |
| Label Alignment [R2] | Transfer between datasets with different label sets | Heterogeneous tasks and few-shot transfer alone are established. |
| SK-KD [R3] | Transfer from dense to sparse EEG using knowledge distillation | Include a spatial-distillation comparator. |
| Cross-dataset GCN transfer [R4] | Cross-dataset transfer, few-channel distillation, and small-data adaptation | This is a close comparator to the broad initial proposal. |
| SDDA [R5] | Spatial distillation with distribution alignment across headsets | Adding alignment to channel distillation is insufficient as a new claim. |
| MIRepNet [R6] | MI-specific multi-dataset pretraining, montage handling, and low-data adaptation | Include an MI-specific pretrained reference when provenance allows. Its arXiv record links a June 2026 journal publication. |
| CKD [R7] | Cross-dataset teacher training with logit and contrastive feature distillation | This June 2026 IEEE TBME work is a priority nearest-prior comparator. |
| STEAM [R8] | Hierarchical EEG pretraining, task heads, and lightweight adaptation | Dataset/task heads and parameter-efficient tuning are supporting methods. August 2026 preprint; distinguish this status from peer review. |
| CBraMod / LaBraM [R9, R10] | General EEG pretraining and flexible representations | A foundation model is a candidate teacher/baseline, not evidence that it will outperform supervised MI models. |
| MI-BMInet [R11] | Efficient MI decoding and channel selection | Efficiency comparisons must include a compact specialist, not only large models. |
| RMKD [R12] | Long-to-short EEG knowledge transfer in SSVEP | Different paradigm, but relevant prior art for duration-reduction claims. |
| Adaptive acquisition duration [R13] | Earlier MI decisions through adaptive timing | A stopping policy is an optional extension, not automatically novel. |
| Entropy-based dual-teacher distillation [R23] | Ensemble/EMA teachers and entropy-dependent MI distillation | Adaptive or confidence-based teacher weighting is established; compare against it rather than claim it as new. |

The proposed distinction to investigate is the **interaction between sensor budget and elapsed temporal evidence in cross-dataset distillation**. For example, a dense teacher that is useful at four seconds may provide unreliable supervision at one second, and its advantage may differ between eight and sixteen electrodes. We will estimate that advantage on independent source participants and test whether using it improves a single compact student.

Before a novelty statement is finalized, create a literature matrix with: exact input channels, duration, causal assumptions, teacher/student observations, label handling, source/target access, calibration labels, datasets, adaptation procedure, and efficiency metrics. For each close paper, record what is verified and what remains unavailable. A missing detail in an abstract is not evidence that a method lacks that feature.

### 3.2 Proposed contribution statement

> We investigate a compact motor-imagery decoder trained across heterogeneous EEG datasets, in which spatial distillation is conditioned on the joint electrode and observation-time budget. The teacher and student share the same elapsed temporal evidence, while teacher benefit is estimated on held-out source participants. We evaluate whether this mechanism improves decoding with limited target calibration and reduced acquisition cost on reserved external cohorts.

Use this as a research objective until the evidence exists. Do not write “first,” “state of the art,” “robust to arbitrary devices,” or “clinically validated” without the corresponding comparison or experiment.

### 3.3 Claims and falsification criteria

| Hypothesis | Comparison that isolates it | Evidence required | What would weaken/reject it |
| --- | --- | --- | --- |
| H1: Joint-budget transfer improves accuracy | Proposed method versus strongest matched-budget KD baseline, same backbone/data/tuning access | Positive paired participant-level effect on the primary external cohort; independently replicated direction | No consistent effect, or advantage disappears under matched tuning/data |
| H2: Weighting reflects actual teacher benefit | Proposed weighting versus constant KD and marginal channel-only/time-only weighting | Ablation advantage plus held-out relationship between estimated benefit and realized transfer | Only confidence weighting or extra hyperparameter search explains the gain |
| H3: One student handles several budgets efficiently | One budget-conditioned student versus separately trained fixed-budget students | Accuracy/size/latency trade-off across the prespecified grid | A single model consistently loses substantial accuracy without a useful resource benefit |
| H4: Multiple sources improve transfer | Same student and training-step budget with one versus several source datasets | Improvement on source-held-domain development and external replication | Negative transfer or improvements attributable only to additional optimizer steps |
| H5: Deployment cost is reduced | Matched task/protocol comparison against compact and strong baselines | Acquisition time, batch-one p50/p95, memory and parameter counts measured independently | Only a theoretical FLOP reduction or omitted preprocessing gives the claimed speedup |

Practical targets, not forecasts:

- Primary effect target: at least **2 percentage points** in balanced accuracy at eight channels / two seconds / six shots per class, with a paired interval supporting improvement.
- Full-context four-class stretch target: **80% or higher** on the historical BCI E benchmark under the new frozen protocol. Missing this target does not invalidate an externally supported efficiency contribution.
- Efficiency target: a student below **300,000 deployed parameters**; investigate at least a **30% reduction in p95 computation** against the selected stronger reference at matched inputs. Report the result even if a smaller baseline is faster.
- Accuracy retention target for an efficiency claim: prespecify a **2-percentage-point noninferiority margin** versus the selected full-context reference. Demonstrate it with an interval; a nonsignificant difference is not proof of equivalence.
- No single target or p-value guarantees acceptance in a Q1 journal.

## 4. Dataset acquisition and roles

### 4.1 Source and evaluation inventory

| Dataset | Documented acquisition/task | Planned role | Contract to audit |
| --- | --- | --- | --- |
| BCI IV-2a / BNCI2014-001 [R14] | Nine participants; 22 EEG plus three EOG; 250 Hz; left hand, right hand, both feet, tongue; 288 trials per session | Use T for four-class development and source learning; E for retrospective four-class reporting | Six runs/session, fixation-to-imagery offset, original channel names, units, flags |
| OpenBMI / Lee2019 MI [R15] | 54 participants; 62 EEG; 1,000 Hz; two recording days; left/right grasp imagery | Main binary source and cross-day development task | Preserve day and offline/feedback block identity; 100 offline plus 100 feedback trials/day when complete |
| Cho2017 [R16] | 52 participants; 64 EEG; 512 Hz; left/right imagery; one recording visit | Additional source and held-source development domain | Three-second imagery interval; retain native block/run information; exclude movement-execution records |
| PhysioNet EEGMMIDB [R17] | 109 recorded IDs; 64 EEG; 160 Hz; imagery and execution tasks | Optional source; include only if a predefined development comparison supports it | Run-dependent event meanings; variable usable counts; native quality/format anomalies |
| Yang2025 / WBCIC-SHU [R18] | 51 two-class and 11 three-class participants; three days; left/right imagery, with foot-hooking in 3C | Entirely reserved. Primary external cohort is 2C. 3C is a separate secondary task | Paradigm in UID; imagery begins 1.5 s after nominal event; native reference/channel counts; raw release versus derivatives |
| Ma2022 [R19] | 25 participants, five recording days, left/right imagery; the described release is preprocessed | Reserved offline binary replication candidate; not admitted as causal early-decision evidence | Upstream filtering/baseline correction and removed trials; any availability of original continuous acquisition |

Published participant counts are inventory expectations. Publish actual loaded, structurally eligible, missing, and evaluated counts after the audit. Do not multiply a nominal participant count by a fixed trial count when the release varies.

Yang's 51/11 cohorts have different task definitions; do not describe all 62 people as doing one common task. Native IDs may restart for each paradigm. The common NEMAR representation exposes the 51-person binary cohort, not necessarily the entire original release. Determine cohort identity/overlap from original records before combining statistics.

Yang acquisition descriptions and derivatives differ between 59 EEG channels and 58 useful EEG after reference handling. Record the actual header and reference rather than silently imposing either count. OpenBMI does not provide every BCI electrode, such as FCz, in the same way.

Ma2022 explicitly describes removal of bad trials, baseline correction, and FIR filtering before public export, including its EDF files [R19]. An EDF extension does not establish raw acquisition. Its released population is conditional on those upstream exclusions. Until original continuous data and preprocessing causality are verified, use it only for an explicitly offline replication and do not claim an early decision from its truncated processed epochs.

### 4.2 Acquisition workflow

1. Inventory existing local files and their SHA-256 hashes before downloading anything.
2. Pin original release URLs, data versions, terms, citations, compression formats, and expected byte sizes.
3. Request only necessary MI files where the provider supports file-level access. OpenBMI's approximately 209 GB full release includes other paradigms; it is not the required MI download size.
4. Inspect archive listings and free disk space first. The original Yang archive is large, approximately 65.6 GB at the reviewed release; actual bytes and extraction overhead must be rechecked. Derivative mirrors can be larger.
5. Download resumably with checksums into a dedicated raw-data directory. Keep an acquisition log and avoid duplicate mirrors of the same participants.
6. Perform structural checks: readable records, required metadata, event counts, physical units, channel names, and chronology.
7. Keep raw EEG immutable. Derived caches include source and preprocessing hashes.
8. Register external data as locked. Metadata/format validation is allowed under fixed rules; external outcome analysis and model-driven exclusions are prohibited before freeze.

Expected disk requirement is calculated from actual selected downloads, extraction size, working caches, and checkpoints, with at least 25% working headroom. Do not state a total storage requirement before the manifest is complete.

### 4.3 Access, licensing, and attribution

Record data, code, and checkpoint licenses separately. PhysioNet lists Open Data Commons Attribution v1.0; GigaDB datasets generally use CC0 unless the deposit says otherwise; verify the individual OpenBMI and Cho deposits. Verify Yang's original CC BY 4.0 release/version. Archive the BCI research-use terms rather than assume an unspecified redistribution license.

The release should distribute retrieval scripts and checksums instead of bundling raw EEG by default. Open-source algorithms and pretrained weights retain their authorship, citations, and license notices. A missing license must be recorded as unresolved permission, not silently described as an open-source grant.

## 5. Canonical data contract and label compatibility

### 5.1 Trial manifest

Every original trial has a stable UID and at least these fields:

```text
dataset, release, paradigm, participant_uid, session_uid, run_uid, trial_uid
raw_path, raw_sha256, native_sample_rate, physical_unit, native_reference
eeg_channel_names, eeg_coordinates, coordinate_source, auxiliary_channels
native_event_sample, cue_sample, imagery_start_sample, imagery_end_sample
native_label, semantic_label, task_head, artifact_flags
source_role, split_id, parent_trial_uid, eligible_horizons, available_montages
structural_qc_status, exclusion_reason, preprocessing_hash
```

The UID contains dataset and paradigm as well as participant identity. Conversion copies, processed mirrors, and overlapping crops remain descendants of the same recording/person. No crop acquires a new independent split membership.

Structural exclusions are decided before training outcomes: missing required samples, unreadable files, irrecoverable units, or missing mandatory metadata. Retain artifact-marked and difficult trials. Any exclusions and invalid-prediction failures appear in the denominator ledger; headline accuracy cannot silently drop them.

### 5.2 Task heads

| Task head | Classes | Permitted source examples |
| --- | --- | --- |
| `lr` | Left-hand imagery; right-hand imagery | Verified compatible examples from OpenBMI, Cho, BCI, PhysioNet |
| `bcic4` | Left hand; right hand; both feet; tongue | BCI T, with participant exclusions defined by the experiment |
| `bilateral2` | Both hands; both feet | Verified PhysioNet imagery runs only, if this auxiliary task is admitted |
| `yang3` | Left hand; right hand; foot-hooking | External positive-calibration task only; head initialization is frozen before evaluation |

The initial `lr` mapping is a documented harmonization of closely related hand-imagery tasks, not a claim that grasping/fist instructions are identical. Compare per-dataset behavior to detect harmful pooling.

PhysioNet T1/T2 mean different actions in different runs. Imagery runs 4/8/12 encode left/right fists; imagery runs 6/10/14 encode both fists/both feet. Both hands never becomes tongue. Foot-hooking is not automatically equated with BCI's both-feet instruction.

Use a shared encoder and semantic task heads. A trial receives supervised loss only for a valid task. An optional shared `lr` auxiliary loss for BCI hand trials is explicitly weighted; it must not accidentally count those trials twice relative to other classes. Dataset-specific heads, if tested, are a supporting ablation rather than a novelty claim.

Binary data may improve the shared representation but do not supply new labeled tongue trials. All four-class results must retain their original four-class interpretation.

### 5.3 Sampling

Sample hierarchically: source dataset -> participant -> native class -> original trial. Initially give sources equal probability and classes equal probability within each task. Save the realized exposure counts. Bound oversampling of small sources and report unique trials separately from optimizer presentations.

For data-volume comparisons, include both a fixed-optimizer-step comparison and the final practical training recipe. This distinguishes additional information from additional computation.

## 6. Signal, electrode, and timing contract

### 6.1 Preprocessing

Initial student contract: float32 EEG in microvolts at **200 Hz**, with a **4–40 Hz** causal band-pass as the initial source-validation candidate. The rate matches common teacher interfaces; upsampling PhysioNet from 160 Hz does not create information. Freeze the final contract after source-only validation.

- Convert source units explicitly; exclude EOG, EMG, and ECG from classifier inputs.
- Specify causal anti-aliasing/resampling, SOS coefficients/order, filter state, reset points, and delay bookkeeping. A default offline resampling call is not assumed causal.
- Start filter state consistently from available recording history. State may continue through observed unlabeled samples only if that is the declared deployment contract.
- Fit normalization on permitted source training records. No full-test-session normalization or alignment.
- Compute common-average reference using **only the electrodes observed by that branch**. Dense-channel CAR followed by sparse selection leaks additional sensors into a sparse-input claim.
- A dense teacher may use its dense reference during training; this is declared spatial privilege. The deployed student uses only its real observed electrodes.
- Channel dropout occurs before operations that mix channels, with reference/statistics recomputed as appropriate.
- Teacher-specific preprocessing is versioned separately. For the mechanistic comparison, all student arms have identical preprocessing.

### 6.2 Montages

Start by auditing these candidate nested measured-channel sets:

```text
8-channel candidate:
  C3, Cz, C4, FC1, FC2, CP1, CP2, Pz

16-channel candidate:
  the eight above + Fz, FC3, FC4, C1, C2, CP3, CP4, POz

Dense condition:
  all verified EEG channels available in the selected source/target contract
```

The final names must be verified against all primary-cohort headers before freezing the protocol. If a mandatory channel is absent, resolve the montage during metadata-only preparation and document the revision. Do not silently substitute a nearby electrode, interpolate a missing sensor, or change subsets after seeing model scores.

The core grid is 8 / 16 / dense. A 22-channel condition is valid for BCI and for other datasets only where an exact measured subset is declared. “Dense” has a dataset-specific channel count and is reported as such.

Represent available electrodes with names, coordinates, and masks. Coordinates come from documented measured positions or a declared standard montage. The method must not claim anatomical source localization from electrode attention.

### 6.3 Prefixes and latency

Common horizons are **1, 2, and 3 seconds** after verified imagery onset. A four-second condition is additional and limited to datasets whose task interval supports it. Cho's three-second imagery period must not be padded with post-imagery activity to manufacture four seconds of MI.

For BCI, preserve the known fixation-to-imagery conversion. For Yang, initial documentation indicates imagery starts 1.5 seconds after its event marker. Validate both against source records and annotations.

At horizon `t`, no operation may depend on samples later than the physical decision cutoff. Filtering a complete trial and then cropping its prefix is prohibited for the early-decision experiment. Full-trial amplitude statistics are also future information.

Report:

```text
event-to-decision time = event-to-imagery offset
                      + imagery observation time
                      + additional algorithmic look-ahead/wait, if any
                      + synchronized processing/inference/scheduling time
```

Do not double-count a causal filter's response delay as an extra wait if it is already represented in the observation interval. Report effective signal support and delay compensation explicitly. If delay compensation uses later samples, extend the physical decision time accordingly.

A model may recompute on a fully observed prefix without being an incremental streaming model. Claim cached streaming inference only after stateful chunk-equivalence tests pass. This study is cue-locked recorded EEG; it does not establish spontaneous intent detection or a live closed-loop BCI.

## 7. Development splits and external access policy

### 7.1 Source participant partitions

Create deterministic source participant groups using a frozen hash ranking of `dataset/paradigm/participant_uid` with a recorded split seed. All sessions, runs, windows, and derived representations of a person stay in the same group.

For the initial development screen, use approximately 60% source-fit, 20% source-calibration, and 20% source-selection participants. Freeze exact lists after inventory; for intact expected cohorts use BCI 5/2/2, OpenBMI 32/11/11, and Cho 31/10/11. These are roles, not random trial splits.

- **Source-fit:** weight fitting, normalization, teacher/student training.
- **Source-calibration:** out-of-fit teacher/student comparisons for distillation weights, probability calibration, and fixed adaptation-rule calibration. These participants never fit the compared source models. Temperature fitting and gain estimation use separate participant sub-roles or participant cross-fitting, as specified in Section 8.4.
- **Source-selection:** architecture/recipe ranking and checkpoint selection under a fixed search budget.

The initial screen uses one partition. Confirmation uses three prespecified rotations of participant roles where cohort size permits. Every calibration prediction records the exact excluded-person model that produced it. Aggregate participant-level results; do not count repeated folds as new people.

For the primary final source release, preserve the selected fit/calibration roles and do not silently refit a teacher on its calibration people. This keeps probability calibration and benefit estimates tied to their actual checkpoint. Any later all-source refit requires a separate, completely specified cross-fitting/calibration procedure and a new release; it is not necessary for the minimum study.

### 7.2 Held-source development

Run a bounded binary leave-one-source-domain-out comparison among OpenBMI and Cho, adding PhysioNet only if admitted. Treat the held domain as a pseudo-target. Its fit/calibration/selection roles are restricted exactly as in the target protocol.

This evaluates transfer-rule choices before external testing. It is development evidence, not a fresh final result. Do not mix its scores with Yang/Ma external scores.

### 7.3 BCI four-class tracks

Maintain two separately labeled tracks:

1. **Within-participant cross-session:** shared source learning may use each participant's T data; all E trials are evaluated after freeze. This supports comparison with v1, subject to changed input/processing contracts.
2. **Held-participant adaptation:** for participant `p`, exclude all of `p` from representation learning, normalization, teacher training, source calibration, and model selection. Use only `p`'s specified T support examples for adaptation, then evaluate all E trials.

The second track remains retrospective because this dataset's E outcomes are historically known. A pooled checkpoint containing `p` cannot be reused for that participant's held-person claim.

Use nine separate outer exclusions for the second track. Any BCI-specific architecture selection, benefit estimation, probability calibration, or adaptation-rule tuning takes place within the remaining eight participants, with non-BCI sources permitted under the same source rules. The global BCI 5/2/2 development decisions cannot be reused as participant-independent selection. Share only recipes selected entirely without BCI, or repeat the required inner selection for each outer participant. This additional cost is forecast before that optional track is launched. The first track has its own split/model manifest and must not reuse primary-external calibration people for weight fitting without a separately specified calibration procedure.

### 7.4 External primary and replication

**Yang 2C:** all 51 documented participants are reserved. Use day 1 only for the predefined support set; evaluate every structurally eligible original trial on days 2 and 3. Average the two evaluation days within each participant before cohort statistics.

**Ma2022 offline replication:** reserve the complete released cohort. Use day 1 for support and average days 2–5 within participant. Define a full documented imagery window supported by the frozen models before scoring. Report this as performance on provider-preprocessed recordings with upstream trial exclusions; it cannot establish the proposed causal early-decision benefit. If original acquisition becomes available, it needs a separate raw-data admission audit before entering that claim.

**Second raw external cohort admission:** before the external freeze, identify a source with compatible imagery labels, at least eight genuinely observed suitable electrodes, original continuous samples, documented onset/processing, and sufficient repeated-session calibration/evaluation records. Audit teacher-pretraining and participant overlap. Freeze the cohort, counts, montage, timing, and support/evaluation manifests before any external scores. If no cohort passes within the preparation budget, the confirmatory causal claim is explicitly limited to Yang; Ma remains offline supporting evidence. Do not describe this as two independent causal replications.

**Yang 3C:** separate secondary positive-calibration experiment. A new head may be initialized/adapted using allowed support labels. Omit zero-shot 3C unless a source-trained compatible three-class head and its semantic mapping were frozen beforehand. This is not external four-class validation.

The source checkpoints, all hyperparameters, heads, preprocessing, task maps, support-selection rule, seeds, budgets, analysis script, comparator identities, and adaptation algorithm are frozen before external outcome access. Then create every target support-adapted bundle for all confirmatory E6/E7/E8 conditions without reading evaluation outcomes, freeze those bundles, and run the evaluator. Delayed reporting of a budget curve does not permit delayed result-informed selection or model fitting. An unfrozen later extension is exploratory. No result-driven changes between target participants, seeds, methods, or datasets.

### 7.5 Calibration budgets and label accounting

Use `K = 0, 6, 12, 24` labeled trials **per class**:

| Classes | K=0 | K=6 (primary) | K=12 | K=24 |
| --- | ---: | ---: | ---: | ---: |
| Binary | 0 | 12 | 24 | 48 |
| Three-class | 0 | 18 | 36 | 72 |
| Four-class | 0 | 24 | 48 | 96 |

Select the earliest K occurrences of each class from the permitted first-day/session stream, giving nested support sets identical across methods. Record the time of the last selected trial, all intervening trials, and labels encountered versus labels used for fitting. Class-balanced retrospective support selection is not evidence that a live user supplies exactly K×classes trials in that elapsed time.

The budget includes all labels used for adaptation, normalization choices, early stopping, temperature selection, or threshold selection. Use a fixed source-selected adaptation schedule; do not add a hidden target validation set. Primary adaptation uses only the student's observed montage and temporal prefix. Dense target calibration is a separate resource condition, not a free privilege.

For K=0, use source parameters and source normalization only. For K>0, the initial primary recipe updates the head and small budget/adaptation parameters; normalization remains source-fitted. Calibration-only normalization/alignment is a separately declared ablation. Whole target-session statistics would constitute a different transductive protocol.

## 8. Proposed architecture

### 8.1 Computation path

```text
Original EEG + physical electrode metadata + imagery onset
                         |
              permitted prefix and measured montage
                         |
            causal preprocessing / source normalization
                         |
              shared per-electrode temporal encoder
                         |
             coordinate-aware spatial aggregation
                         |
         budget-conditioned compact temporal decoder
                         |
               semantic task classifier head
                         |
         probabilities and one all-trial argmax decision

Training only:
  source dense EEG at the SAME elapsed prefix -> frozen teacher
                                                    |
  excluded-source-participant benefit estimates -> weighted distillation
                                                    |
                                               student training
```

### 8.2 Student implementation specification

| Stage | Initial specification | Reason / check |
| --- | --- | --- |
| Input | `[batch, observed_channels, prefix_samples]`, channel mask and 3D coordinates | Variable montage without invented measurements |
| Temporal stem | Shared depthwise/per-channel temporal convolutions with approximately 40/80/160 ms kernels; small feature width | Learn temporal features without a dense raw-sample transformer |
| Spatial metadata | Small coordinate MLP; combine with channel features | Preserve electrode identity independently of tensor order |
| Spatial aggregation | Four learned spatial queries, masked attention over observed channels at each downsampled time step | Fixed-size output from variable channel counts; test permutation equivalence |
| Token width | Initial width 48; width 64 is one bounded alternative | Control memory and parameter count |
| Temporal decoder | Two or three residual depthwise-separable TCN blocks, kernel 3, dilations 1/2/4 | Compact sequence modeling; compute physical receptive field |
| Budget conditioning | Small MLP of observed channel count and elapsed duration; FiLM-style scale/offset in the temporal blocks | One decoder can adjust to its observation budget |
| Pooling | Masked mean and optional log-variance over observed tokens | Compare to mean-only; no padded/future tokens included |
| Heads | `lr`, `bcic4`, and any admitted auxiliary task | Valid class semantics for each training example |
| Initial size target | 50k–300k deployed parameters | Measured after implementation, not assumed |

Use LayerNorm or other explicitly batch-independent inference normalization initially. Padding must be masked. Receptive field, sample support, trainable count, deployed count, and serialized size are emitted by a model-spec report.

The coordinate-aware model is the initial research scaffold. Compare it against the existing-style fixed-montage CNN/TCN at the primary montage. If its extra flexibility yields no benefit, simplify the student while retaining the distillation experiment.

### 8.3 Teacher selection

Candidate teachers, in priority order:

1. A larger source-trained supervised EEG model using the same semantic heads and valid prefixes. Start from random initialization with width/depth increased within measured memory limits.
2. A source-trained ATCNet reference adapted to a declared common montage for a strong task-specialist comparison.
3. CBraMod and MIRepNet checkpoint-based candidates after checking their source datasets, model/card version, license, and downstream exposure.

Choose a teacher using source selection data and a finite search budget. Its benefit at short prefixes must be measured; a strong four-second score is insufficient. Cache outputs only for split-authorized training examples and supported budgets.

A teacher whose pretraining included an external cohort cannot support the clean unseen-dataset result for that cohort, even if the student never directly reads those EEG files. Unknown pretraining overlap is unresolved, not verified absence. Use the from-scratch teacher for the primary clean arm when needed; report checkpoint-based arms separately.

Training a large general EEG foundation model from scratch is outside the initial scope. LaBraM's reference training is substantially beyond this laptop's resources [R10].

### 8.4 Candidate transfer mechanism

Let `b = (C, t)` identify observed electrode count and elapsed imagery duration, and `h` identify the semantic task head with `K_h` classes. Let `S_b(x)` be the student prediction and `T_t(x_dense)` the teacher prediction for the **same temporal prefix** with dense source electrodes. Both use the same valid semantic head for that example.

For each source calibration participant and valid budget, obtain predictions from models that did not train on that participant. Compare the dense teacher with the supervised, non-distilled student using log loss, normalized by `log(number_of_classes)`:

```text
gain[d,h,b] = participant_mean(
    (NLL_supervised_student[h,b] - NLL_dense_teacher[h,t]) / log(K_h)
)
```

Estimate this table from held-out source participants, with prespecified shrinkage toward a pooled estimate for the **same semantic head and budget**. Do not combine binary and four-class gains merely because both came from BCI. Sparse/unsupported cells use a source-calibration fallback within the same head, or zero KD if no valid estimate exists; record the rule and contributing participants.

Probability calibration must be symmetric and out of sample. Split source-calibration participants into temperature-fit and gain-estimation sub-roles, then swap and average, or use participant-level cross-fitting. Fit a teacher temperature and a supervised-student temperature with the same objective and budget; estimate their NLL difference only on people excluded from those temperature fits. Never compare an in-sample calibrated teacher against an uncalibrated student and call that incremental teacher benefit. Where a task has too few independent participants, use raw logits for both or a predeclared pooled same-head fallback. Confirmation aggregates prespecified role rotations. Cache all model/temperature hashes and participant exclusions, and include a raw-logit sensitivity analysis.

Initial weighting rule:

```text
lambda[d,h,b] = lambda_max * clip(shrunk_gain[d,h,b] / gain_scale, 0, 1)

loss = cross_entropy(true_task_label, student_logits)
     + lambda[d,h,b] * tau^2 * KL(teacher_softmax(logits/tau),
                               student_softmax(logits/tau))
```

`gain_scale`, shrinkage, `lambda_max`, and distillation temperature `tau` are selected from the bounded source-only grid and frozen. Probability-calibration temperatures used to estimate benefit are distinct from the shared KD softening temperature `tau`: the initial KD objective uses raw teacher/student logits with the same `tau`; calibrated-teacher targets are an explicit separate sensitivity arm. The supervised loss always includes all sampled valid training trials. A zero KD weight does not discard a trial.

This rule is the concrete initial hypothesis, not a proven best formula. Test whether joint `(C,t)` weighting adds value beyond a global constant, a source/head-specific constant `lambda[d,h]`, channel-only, time-only, or factorized weighting. Match average KD strength and tuning access so source reweighting alone cannot explain the claimed budget interaction. Do not add contrastive/feature losses to the proposed arm until this mechanism has been isolated; they belong first in the nearest-prior comparator.

The benefit table affects training only. The deployed student does not require a teacher or a target-dataset identity. Target few-shot adaptation initially uses supervised loss on the student's support observations, without dense target EEG.

### 8.5 Privilege controls

Include three clearly labeled teaching conditions in development:

- **Matched evidence:** teacher and student have the same montage and prefix.
- **Spatial privilege:** dense teacher and sparse student have the same prefix; this is the proposed primary condition.
- **Spatial and temporal privilege:** dense full-duration teacher teaches a shorter-prefix student during training only.

The third condition is legitimate privileged learning when restricted to permitted training examples. It is a different mechanism and must not be conflated with a teacher that only observed the elapsed prefix. No teacher is consulted using future external test samples to issue an early student decision.

## 9. Training and selection recipe

### 9.1 Initial recipe

- Start with float32 and batch size 8 or 16; increase only after profiling. Gradient accumulation is allowed and logged.
- Initial optimizer: AdamW; source learning-rate candidates `{3e-4, 1e-3}`, weight decay `{1e-4, 1e-3}`; clip global gradient norm at 1.
- Maximum source training: initially 100 logical epochs with early stopping on source-selection participant-balanced scores. One logical epoch is 2,048 parent-trial presentations sampled with the declared hierarchy. Log unique trials, repeated exposure, effective batch size, accumulation, and optimizer updates; this definition does not imply one full pass through every source.
- Initial target adaptation: head plus small conditioning parameters; learning-rate candidates `{1e-4, 3e-4}`, fixed epochs chosen on source pseudo-targets. The final target schedule is identical for every target participant at a given K.
- Budget sampling: one prefix and one measured montage per parent trial presentation, with logged exposure. This does not increase the independent sample size.
- Confirmation seeds: `42, 2026, 2027`. Record all results; do not choose a deployment seed from external scores.
- Checkpoint ranking: participant-balanced score within dataset, then equal weighting across datasets. When class counts differ, use chance-adjusted BA `(BA - 1/K) / (1 - 1/K)` for development ranking, while reporting native BA per task.
- Ties: lower participant-balanced log loss, then fewer deployed parameters.

Do not execute the full Cartesian product of the optimizer grid. Use at most six named recipe configurations per model family, with equal tuning access for central comparators. Log failed and stopped trials as part of the search history.

### 9.2 Staged experiments

| ID | Experiment | Required controls / output | Gate |
| --- | --- | --- | --- |
| E0 | Data and runtime integrity | Loader fixtures, split hashes, units/timing, tiny overfit sanity check, causal future-invariance | No real campaign until passed |
| E1 | Controlled task baselines | FBCSP or covariance baseline, EEGNet, ATCNet, compact student at primary and full-context conditions | Validate trustworthy pipeline and competitive training |
| E2 | Source composition | Single source, pooled OpenBMI+Cho, plus BCI auxiliary task; optional PhysioNet addition | Require source-held-domain value or document negative transfer |
| E3 | Teacher assessment | Supervised dense teacher and feasible pretrained alternatives; same-prefix predictions | Require measured benefit at primary budget |
| E4 | Proposed mechanism | Supervised student, constant KD, closest-prior KD, joint-budget weighting | Isolate the method from data/compute changes |
| E5 | Complete development confirmation | Full selected source cohorts/rotations, three seeds, fixed candidate list | Freeze selected methods and analysis |
| E6 | External primary | Yang 2C, K=6/class, eight channels, two seconds; all planned methods/people/seeds | Primary paired comparison |
| E7 | Independent replication | Admitted second raw cohort at the primary budget; Ma2022 separately as offline full-window replication | Distinguish causal generalization from offline supporting evidence |
| E8 | Secondary budget curves | K=0/6/12/24; 8/16/dense; 1/2/3 s; valid four-second extension | Describe trade-offs without selecting a new headline |
| E9 | Four-class retrospective benchmark | BCI all nine E cohorts; both declared adaptation tracks | Report full four-class results and historical limitation |
| E10 | Efficiency and robustness | Batch-one CPU/GPU timings, missing-sensor masks, noise perturbations, export parity | Quantify practical limits |

E8 scoring/reporting is staged: evaluate sensor/time grids from shared checkpoints where valid; target calibration sizes require their own support-adapted bundles. All confirmatory bundles and eligible conditions are frozen before E6 outcomes are opened. Do not conceal adaptation fits inside “one model.” Complete mandatory comparisons before optional exploratory extensions.

### 9.3 Minimum final method set

The primary external table contains at least:

1. The shared compact student trained with supervised loss only.
2. The same student with constant same-prefix spatial KD.
3. The strongest matched-budget nearest-prior KD method selected on source development.
4. The proposed joint-budget method.

Select the primary comparator from **all prespecified matched-budget KD controls**, including constant KD and the reproduced nearest-prior variants, using the same source-selection criterion. Freeze its identity before external evaluation. If constant KD wins development, it remains the primary comparator; do not replace it with a weaker named prior method.

Also report a compact specialist and a strong full-context reference for the efficiency trade-off, with their differing resource budgets explicit. EEGNet/ATCNet and nearest-prior implementations receive documented tuning budgets. Published numbers from incompatible protocols appear only as literature context.

Reproduce SK-KD, SDDA, or CKD only to the extent supported by available methods/code. A matched-budget adaptation of a published method is labeled as such. If the closest competitor cannot be reproduced faithfully, document the limitation and avoid claiming superiority over the original paper.

### 9.4 Minimum discriminating ablations

| Ablation | Isolated question |
| --- | --- |
| Single-source versus pooled source, equal training steps | Does source diversity help? |
| Supervised versus constant KD | Does the selected teacher transfer useful information? |
| Same-prefix sparse versus same-prefix dense teacher | What comes from additional source electrodes? |
| Full-duration versus same-prefix teacher | What comes from temporal privilege? |
| Budget conditioning removed, training budgets unchanged | Does explicit conditioning help beyond augmentation? |
| Global constant / source-head constant / channel-only / time-only / factorized / joint KD weights | Does the proposed interaction matter beyond source reweighting and average KD strength? |
| Held-out benefit weights versus confidence-based weights | Is the proposed benefit estimate useful? |
| Cross-fitted calibrated gain versus raw-logit gain | Is apparent teacher benefit a calibration artifact? |
| Proposed method versus same-size independently trained fixed-budget model | Is flexibility purchased at an unacceptable accuracy cost? |
| PhysioNet excluded versus included | Is this additional source beneficial or harmful? |

Run screening ablations on source development first. Predeclare the smaller subset carried into external evaluation. A failed ablation remains in the development report rather than disappearing from the paper's reasoning.

## 10. Metrics, uncertainty, and decision rules

### 10.1 Primary analysis

Primary cohort: Yang 2C. Primary budget: eight measured electrodes, two seconds of imagery, K=6/class. Primary comparator: the strongest source-development performer among all prespecified matched-budget KD controls, frozen before external evaluation. This includes constant KD and reproduced nearest-prior methods, as defined in Section 9.3.

For each participant, average session BA across evaluation days and then across the three seeds. Calculate paired proposed-minus-comparator differences. Report their cohort mean, median, full distribution, and a 95% participant bootstrap interval using 10,000 resamples and a fixed analysis seed. Preserve pairing of methods/days/seeds during resampling.

The primary hypothesis is superiority on this one prespecified comparison. A two-sided paired permutation/sign-flip test may accompany the interval; report its assumptions and do not substitute trial-level pseudoreplication for participants. For secondary formal comparisons, use a declared family and Holm correction. Describe small-cohort uncertainty explicitly.

Report an admitted second raw cohort and Ma's offline replication separately. Do not pool offline processed-window results into the causal early-decision endpoint. Even multiple external datasets do not establish generalization to the population of all EEG datasets. Binary and four-class percentages are never pooled into one headline accuracy.

### 10.2 Required metrics

- Accuracy, balanced accuracy, per-class precision/recall/F1/support, participant macro F1, and confusion matrices.
- Cohen's kappa, MCC, multiclass log loss, Brier score, and reliability diagrams/ECE with predefined bins.
- Classwise ROC/PR summaries where defined, with participant- versus pooled-aggregation stated.
- Performance by participant and day; worst-quartile participants; complete original-trial coverage.
- Calibration-label count, encountered-label count, recorded calibration duration, adaptation computation and parameter count.
- Deployed model parameters, artifact size, peak GPU allocation/reservation, process memory, batch-one cold/warm p50/p95, and throughput.
- End-to-end cue/imagery-to-decision timing with acquisition and algorithmic delay accounted for.

Primary predictions use all-trial argmax. An optional abstention/stopping experiment reports accuracy together with coverage, error-versus-coverage curves, and time-to-decision; it never replaces the all-trial endpoint.

### 10.3 Efficiency benchmark

Use fixed hardware, power mode, runtime, thread count, and batch size. Warm up, synchronize the GPU, and time at least 1,000 representative decisions where feasible. Report cold start separately. Include preprocessing, referencing, normalization, model execution, and output conversion; report data-loading time separately.

Compare methods with the same input budget as well as showing the full accuracy/resource curve. State whether feature caching, teacher caching, compiled graphs, quantization, or exports are used. CPU/GPU/export argmax and probability parity must pass declared tolerances before speed claims are accepted.

No live EEG hardware is required for this offline algorithm study. Actual wearable power, electrode setup burden, user control, and clinical usefulness require different experiments and are not inferred from software replay.

## 11. Compute feasibility and scheduling

Use a new WSL environment. Preserve the existing TensorFlow GPU environment used by v1. PyTorch is the initial framework candidate because relevant teachers provide PyTorch implementations, but pin versions only after a real forward/backward/save/load check on Pascal compute capability 6.1. Newest CUDA wheels are not assumed compatible.

Start with a working GPU allocation ceiling of approximately 4.5 GiB to leave operational headroom, subject to measurement. Mixed precision is an experiment on this GPU, not an assumed acceleration. Teacher feature extraction can run separately from student training and use provenance-keyed caches.

| Gate | Provisional compute cap | Required decision |
| --- | ---: | --- |
| G0: correctness checks | 1 GPU-hour | Fix failures before scaling |
| G1: runtime profiles | 2 GPU-hours | Measure batch 1/8/16/32 and teacher feasibility |
| G2: pooled-data pilot | 8 GPU-hours | Decide whether source combination has enough value |
| G3: mechanism screening | 16 GPU-hours | Retain at most two recipes plus fixed controls |
| G4: complete source confirmation | Initially 40 GPU-hours | Reforecast from measured rates; stop at the recorded cap |
| G5: final refit/adaptation/evaluation | Separately forecast and capped before launch | Execute only the frozen matrix |

These are planning limits, not runtime forecasts or permission to spend cloud money. A capped stage writes an incomplete status and awaits a deliberate budget decision; it does not silently drop required participants or declare success.

Estimate wall time using:

```text
sum(planned optimizer steps * measured median step time)
  + measured preparation/checkpoint/evaluation time
  + 25% operational reserve
```

At the primary calibration budget, four final methods × three seeds × 51 Yang participants already require 612 support-adapted fits, in addition to source training. An analogous four-method/three-seed Ma offline study adds 300, under its separately frozen full-window contract. An additional raw replication cohort requires its own count. These adaptations are intended to be small, but their time must be profiled; the budget grid can multiply them substantially. Zero-shot inference requires no adaptation fit, and several sensor/time evaluations can share a valid checkpoint.

A realistic planning envelope is approximately **6–10 weeks of research/engineering**, dependent on data access, pilot outcomes, available working time, and compute. This is not a promised completion date. Review progress at the gates instead of scheduling a large unattended search immediately.

Suggested order: week 1 inventory/novelty/protocol; weeks 2–3 loaders and baselines; weeks 3–5 teacher/mechanism experiments; weeks 5–7 confirmation and freezes; weeks 7–10 external evaluation, audits, analysis, and manuscript. Overlap independent preparation work where practical.

Colab or another GPU is a fallback after a concrete workload estimate. Any paid service or upload requires the applicable user authorization. Do not automatically export local data or activate a paid runtime.

## 12. Implementation layout

Proposed paths, not claims that these modules already exist:

```text
configs/neurotransfer_mi/
  datasets.yaml
  label_ontology.yaml
  montages.yaml
  preprocessing.yaml
  split_protocol.yaml
  experiment_protocol.yaml
  budgets.yaml

src/neurorun/research/neurotransfer_mi/
  data/
    schema.py
    adapters/{bnci,openbmi,cho,physionet,yang,ma2022}.py
    manifests.py
    splits.py
    preprocessing.py
    sampler.py
  models/
    spatial_adapter.py
    temporal_student.py
    task_heads.py
    teacher_adapter.py
    budget_conditioning.py
    distillation.py
  training/
    objectives.py
    benefit_estimation.py
    adaptation.py
    runner.py
    checkpoints.py
    provenance.py
  evaluation/
    metrics.py
    release.py
    audit.py
    latency.py
    prediction_export.py

scripts/neurotransfer/
  inventory.py
  prepare_data.py
  audit_data.py
  benchmark_runtime.py
  train.py
  estimate_teacher_benefit.py
  freeze_source.py
  adapt_targets.py
  freeze_targets.py
  evaluate.py
  audit_evaluation.py
  report.py

requirements/neurotransfer_mi-*.lock
data/derived/neurotransfer_mi/<preprocessing_hash>/
artifacts/experiments/neurotransfer_mi/<experiment_id>/
reports/neurotransfer_mi/<experiment_id>/
tests/test_neurotransfer_*.py
```

Reuse scientific patterns from existing cue conversion, causal processing, trial-aware sampling, provenance, independent metrics audits, and replay checks. The legacy `data/multisource.py` is a binary adapter, not the required new framework. Existing `neurocross` model/release code is fixed to nine people, four classes, 22 channels and particular windows; do not silently generalize frozen files in place.

Each campaign has an experiment lock and also acquires a project-wide GPU mutex. A different experiment lock alone would allow competing jobs on the same GPU. Save optimizer, RNG, sampler, step/epoch, source hashes, code hashes, environment, and completed-stage records atomically. Resume only an exactly matching protocol/source; changed science creates a new experiment ID.

Teacher-cache keys include checkpoint hash, raw trial hash, task head, preprocessing, prefix, montage, split role, and release. Teacher outputs from a different split cannot be reused silently.

## 13. Verification and release gates

### 13.1 Data and leakage tests

- [ ] Dataset adapters match original-format fixtures for units, onset, labels, reference and EEG channel order.
- [ ] Raw copies/mirrors, repeated people and parent-trial descendants cannot cross forbidden splits.
- [ ] All teacher, self-supervised, normalization and source-calibration access obeys participant/dataset exclusions.
- [ ] Changing target test labels or values cannot change fitted source artifacts or target support-adapted models.
- [ ] Source sampling preserves valid semantic heads and records the realized class/source exposure.
- [ ] Support labels, additional encountered labels, and every target-dependent fitted statistic have an explicit ledger.
- [ ] Corrupted/missing records produce a transparent coverage report under outcome-independent rules.

### 13.2 Causality and sensor tests

- [ ] Changing all future samples after a cutoff leaves the current prediction unchanged through the entire pipeline.
- [ ] Causal filter/resampler output agrees across arbitrary chunk boundaries and documented reset conditions.
- [ ] Reduced-montage referencing and normalization never read absent channels.
- [ ] Changing a masked channel's values cannot affect the prediction.
- [ ] Channel permutation with matching metadata preserves predictions for the coordinate-aware path.
- [ ] Short prefixes never include padded later task/rest data as measured EEG.
- [ ] Physical timing includes necessary signal support and any look-ahead.

### 13.3 Model, provenance, and evaluation tests

- [ ] Finite gradients, small-set overfit sanity check, save/load parity, and parameter-count reporting.
- [ ] Teacher parameters stay frozen during student training; KD only compares valid equal-semantics output spaces.
- [ ] Benefit estimates come from excluded source participants with traceable model/head hashes; teacher/student probability calibration is symmetric and fitted without the gain-estimation participant.
- [ ] Interrupted checkpoint continuation preserves the intended optimizer/sampler state; reproducibility limitations are documented.
- [ ] Source release and all target support-adapted bundles are frozen before final outcome evaluation.
- [ ] Every planned participant/day/seed/method has complete prediction coverage or an explicit failure record.
- [ ] Independent audit recomputes metrics and intervals from original labels/predictions.
- [ ] CPU/GPU/export parity and synchronized batch-one latency checks pass.
- [ ] Application replay predictions are independent of annotation labels.

### 13.4 Required release artifacts

```text
dataset_manifest.json              raw versions, hashes, counts, licenses
split_manifest.json                participant/session/trial roles
pretraining_exposure.json           teacher and checkpoint overlap audit
protocol.json                      frozen science and resource budgets
provenance.json                    source, environment and configuration hashes
search_ledger.json                  all development fits and selection decisions
benefit_estimates.json              held-out participant predictions and weights
source_freeze.json                  every source checkpoint and transformation
support_manifest.json              target support sets and label/time accounting
target_freeze.json                  complete adapted-model cohort
predictions.parquet                all final per-trial probabilities and labels
evaluation.json                    native-task and participant-level metrics
evaluation_audit.json               independent verification
latency.json                       hardware/runtime/measurement details
MODEL_CARD.md                      intended use, provenance, limitations
RESULTS.md                         measured outcomes, failed hypotheses included
```

Do not overwrite the deployed v1 model when a new score first appears. Integration follows completed scientific verification and a separate application compatibility check.

## 14. Publication package and decision gates

The manuscript should center on one research question and its decisive evidence. The old 23-page lecture paper is background material; it should not be expanded by appending every experiment to its existing structure.

Planned main figures:

1. Data roles, protected external cohorts, and participant/session splits.
2. Student/teacher observations and the proposed budget-dependent transfer mechanism.
3. Joint channel/time teacher-benefit surface from development data.
4. External paired participant effects at the primary operating point.
5. Accuracy versus observation time and sensor count, with uncertainty.
6. Calibration-data versus performance curves.
7. Full computation/acquisition cost breakdown and accuracy/resource trade-off.
8. Main ablation summary and calibration/reliability behavior.

Tables cover nearest prior art, actual cohort counts, matched-protocol baselines, external results, retrospective four-class results, compute costs, and limitations. Additional plots belong in a supplement. Figure and reference counts are driven by evidence, not page filling.

Before submission:

- Validate every citation and every numerical claim against saved artifacts.
- Check whether the claimed distinction survives comparison with CKD, SDDA, MIRepNet, spatial KD and duration-adaptive work.
- Publish reproducible code, source/weight provenance, raw-data retrieval instructions, and the analysis protocol where permitted.
- Clearly disclose borrowed implementations, pretrained initialization, author contributions, and AI assistance according to the selected journal's policy.
- Verify author names/affiliation, including Nadia's complete name, before submission.
- Review text attribution and source overlap before the paid similarity check. A similarity report is a diagnostic; no percentage is promised.
- Select journals based on scope and evidence after results. Verify the chosen indexing system, category and year when describing Q1; no current quartile is asserted by this plan.

**Proceed toward an ambitious submission** if the contribution remains distinct, the primary external improvement is supported, replication is directionally consistent, and cost/ablation evidence explains the benefit.

**Revise the contribution** if gains come only from extra data, tuning, target exposure or teacher size. A useful reproducibility/benchmark result can be reported honestly, but it is a different paper.

**Stop expanding the architecture** if the proposed mechanism cannot beat constant KD or strong simple controls within the bounded development budget. Preserve and report the negative result, then redesign using source development only; the external cohorts remain locked until the final candidate is ready.

## 15. First implementation backlog

The next execution phase starts with these items in order:

1. **P0 — Literature/provenance freeze:** obtain full nearest-prior methods, checkpoint exposure records, and a claim matrix; record unavailable materials.
2. **P1 — Data inventory:** identify existing raw records, selected downloads, metadata/channel availability, storage, terms, and external lock files.
3. **P2 — Protocol serialization:** create the proposed YAML/JSON contracts, deterministic participant/support manifests, and explicit stage access rules.
4. **P3 — New environment:** prove a supported P3200 runtime, isolate it, lock dependencies, and profile a minimal student.
5. **P4 — Adapters/preprocessing:** implement source loaders, causal signal transforms, semantic heads and the mandatory integrity tests.
6. **P5 — Baselines:** reproduce compact and strong controls at the primary operating point, then test pooled versus single-source training.
7. **P6 — Teacher and mechanism:** verify same-prefix teacher benefit, implement the weighted objective, and run the minimum discriminating ablations.
8. **P7 — Confirmation:** complete predefined cohorts/seeds, finalize the measured compute forecast, and freeze the external experiment.
9. **P8 — External study:** support-only adaptation, complete-cohort freeze, evaluation and independent audit.
10. **P9 — Publication/integration:** build the final research tables/figures and revise the paper around measured evidence; integrate only after scientific release checks.

Completion of this document authorizes no result claims. The implementation milestones and their measured outputs determine what can eventually be written in the paper.

## 16. Primary references and implementation resources

All links below are research papers, original dataset documentation, or authors' repositories. Reviewed 18–19 October 2026. Publication metadata and licenses must be pinned again when code/data are acquired.

- **R1 — ATCNet:** Altaheri et al., *Physics-Informed Attention Temporal Convolutional Network for EEG-Based Motor Imagery Classification*. [IEEE article](https://ieeexplore.ieee.org/document/9852687/) · [author code](https://github.com/Altaheri/EEG-ATCNet).
- **R2 — Label alignment:** He and Wu, *Different Set Domain Adaptation for Brain-Computer Interfaces: A Label Alignment Approach*. [Manuscript](https://arxiv.org/abs/1912.01166).
- **R3 — Sparse-channel distillation:** *Enhancing Low-Density EEG-Based Brain-Computer Interfaces with Similarity-Keeping Knowledge Distillation*. [Manuscript](https://arxiv.org/abs/2212.03329).
- **R4 — Cross-dataset GCN:** *Cross-dataset motor imagery decoding — A transfer learning assisted graph convolutional network approach*. DOI: [10.1016/j.bspc.2024.107213](https://doi.org/10.1016/j.bspc.2024.107213) · [author manuscript](https://eprints.whiterose.ac.uk/id/eprint/236823/).
- **R5 — SDDA:** *Spatial Distillation based Distribution Alignment for Cross-Headset EEG Classification*. [Manuscript](https://arxiv.org/abs/2503.05349).
- **R6 — MIRepNet:** Liu et al., *MIRepNet: A Pipeline and Foundation Model for EEG-Based Motor Imagery Classification*. [Manuscript and journal metadata](https://arxiv.org/abs/2507.20254) · DOI: [10.1016/j.knosys.2026.115966](https://doi.org/10.1016/j.knosys.2026.115966) · [author code](https://github.com/staraink/MIRepNet).
- **R7 — CKD:** Wang et al., *CKD: Contrastive Knowledge Distillation for Cross-Dataset EEG Classification*, IEEE TBME, online June 2026. DOI: [10.1109/TBME.2026.3701548](https://doi.org/10.1109/TBME.2026.3701548) · [indexed author abstract](https://pubmed.ncbi.nlm.nih.gov/42258675/).
- **R8 — STEAM:** *A Spatio-TEmporal Alignment Mixture-of-Experts Model with Hierarchical Pre-training for EEG Decoding*, 2026 preprint. [Manuscript](https://arxiv.org/abs/2608.02070).
- **R9 — CBraMod:** Wang et al., ICLR 2025. [Paper](https://openreview.net/forum?id=NPNUHgHF2w) · [author code/checkpoint instructions](https://github.com/wjq-learning/CBraMod).
- **R10 — LaBraM:** Jiang et al., ICLR 2024. [Paper](https://openreview.net/forum?id=QzTpTRVtrP) · [author code and training resources](https://github.com/935963004/LaBraM).
- **R11 — MI-BMInet:** *An Efficient Convolutional Neural Network for Motor Imagery Brain–Machine Interfaces with EEG Channel Selection*. [Manuscript](https://arxiv.org/abs/2203.14592).
- **R12 — RMKD:** *Relaxed matching knowledge distillation for short-length SSVEP-based brain–computer interfaces*. [Publisher article](https://www.sciencedirect.com/science/article/pii/S0893608025000127).
- **R13 — Adaptive duration:** *Toward a Fast and Robust MI-BCI: Online Adaptation of Stimulus Paradigm and Classification Model*. [IEEE article](https://ieeexplore.ieee.org/document/10490233/).
- **R14 — BCI IV-2a:** [Original competition dataset description](https://www.bbci.de/competition/iv/desc_2a.pdf).
- **R15 — OpenBMI:** Lee et al., *EEG dataset and OpenBMI toolbox for three BCI paradigms: an investigation into BCI illiteracy*. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6501944/) · [data deposit](https://gigadb.org/dataset/100542).
- **R16 — Cho2017:** Cho et al., *EEG datasets for motor imagery brain–computer interface*. [Paper](https://academic.oup.com/gigascience/article/6/7/gix034/3796323) · [data deposit](https://gigadb.org/dataset/100295).
- **R17 — PhysioNet:** [Original EEG Motor Movement/Imagery Dataset release](https://www.physionet.org/content/eegmmidb/1.0.0/) · [original protocol overview](https://archive.physionet.org/physiobank/database/eegmmidb/).
- **R18 — Yang2025:** Yang et al., *A multi-day and high-quality EEG dataset for motor imagery brain-computer interface*. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11930978/) · DOI: [10.1038/s41597-025-04826-y](https://doi.org/10.1038/s41597-025-04826-y) · [original data](https://doi.org/10.25452/figshare.plus.22671172).
- **R19 — Ma2022:** Ma et al., *A large EEG dataset for studying cross-session variability in motor imagery brain-computer interface*. [Original paper and access information](https://www.nature.com/articles/s41597-022-01647-1).
- **R20 — MOABB:** [Benchmark methodology and results](https://moabb.neurotechx.com/docs/paper_results.html) · [dataset/API documentation](https://moabb.neurotechx.com/docs/api.html). Verify original records when catalog summaries and source documentation disagree.
- **R21 — Euclidean alignment:** He and Wu, *Transfer Learning for Brain–Computer Interfaces: A Euclidean Space Data Alignment Approach*. [Manuscript](https://arxiv.org/abs/1808.05464).
- **R22 — Foundation-model audit:** *Matched-Input Estimates Differ in Sign Across Architectures: Auditing EEG Foundation Models on Motor Imagery*, September 2026 preprint. [Manuscript](https://arxiv.org/abs/2609.23924). Use as motivation for matched comparisons, not a settled universal ranking.
- **R23 — Confidence-weighted MI distillation:** Xu and Yu, *Entropy-Based Dual-Teacher Distillation for Efficient Motor Imagery EEG Classification*, Entropy 28(3), 310, 2026. DOI: [10.3390/e28030310](https://doi.org/10.3390/e28030310) · [full article](https://pmc.ncbi.nlm.nih.gov/articles/PMC13026056/).

