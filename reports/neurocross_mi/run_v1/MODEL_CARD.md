# NeuroRun-MI model card

## Intended use and evidence

Offline four-command motor-imagery EEG research and recorded-signal replay. Classifier weights were trained here from random initialization. No external checkpoints initialize this model.

## Selected architecture

Temporal multi-scale convolution (kernels 16/32/64), learned 22-channel spatial filtering, 31 temporal tokens of width 48, fixed time encoding, two-head self-attention, and residual TCN blocks with dilations 1/2/4. Global average pooling and a four-logit classifier complete the network. The serialized multi-output graph has 59,880 parameters, including auxiliary/projection heads that are unused by inference and remain unoptimized in this ordinary-classification recipe. The classifier path receives the training loss.

The selected network uses temporal EEG. Cross-attention, gated fusion and the spectral-only network were screened but did not win T-only selection. Spectral filtering remains in the adapter's current normalization path and is included in measured replay cost.

## Input and training

22 channels in original BNCI order; 250 Hz; exactly 1,000 microvolt samples beginning at the imagery cue. MATLAB fixation index converts to zero-based index plus 500 samples. Training-only channel statistics are fitted across original T trials and time. Final pooled refit uses all 2,592 T trials; each participant adapts on its 288 T trials while preserving shared normalization. No E normalization is fitted.

Shared refit: 97 fixed epochs per seed. Adaptation epochs A01–A09: 34, 17, 31, 16, 26, 24, 30, 27, 32.

AdamW, batch size 32, weight decay 0.0001, global gradient norm clipping at 1, Learning-rate warm-up is min(5, max(1, epochs // 10)) epochs, followed by cosine decay to 5% of the base rate. Shared base rate 0.001; adaptation 0.0001; dropout 0.3. Development checkpoints use T-validation balanced accuracy with cross-entropy tie breaking; final refit uses fixed T-selected durations and last weights.

## Measured retrospective E benchmark

Mean participant balanced accuracy across predefined seeds: **71.91%** (participant bootstrap 95% interval **62.69%–80.53%**). Mean participant macro F1: **71.05%**.

All nine participants and all 2,592 E trials per seed are included. Seeds 42, 2026 and 2027 are repeated models on the same people and trials. Deployment seed 42 was fixed before E scoring. Original expert artifact flags remain in the prediction records.

## Verification and latency

The independent audit verified 27 final participant/seed artifacts, three shared refits, original source hashes, fixed epochs, every E label/flag, confusion-derived scores, calibration and the participant bootstrap aggregate. Trial probabilities and complete metrics are in evaluation.json.

CPU (2.20.0): decision tick p50/p95 **75.60/100.77 ms**. Verified all 2,592 default-seed E predictions and 432 sequential replay windows.

GPU (2.17.1): decision tick p50/p95 **73.98/105.70 ms**. Verified all 2,592 default-seed E predictions and 432 sequential replay windows.

Four seconds of signal acquisition precede inference. Compute timing excludes acquisition, loading, network transfer and browser rendering. Replay maps left/right/feet/tongue to left/right/jump/duck. The 0.25 acceptance threshold does not change scientific all-trial argmax metrics.

## Limitations and attribution

This is retrospective T-only selection because earlier project work already observed E. Participants occur in training and evaluation across sessions, so this is not unseen-person evaluation. No live EEG acquisition or prospective closed-loop human study was performed. Within-window zero-phase filter-bank processing is offline; causal TCN layers alone do not establish a continuously causal system. Attention weights are not verified physiological explanations.

ATCNet published checkpoints and older NeuroWaveFusion variants remain historical references under their original epoch/preprocessing contracts. The current pilot and recipe results are development ablations, not separate E comparisons or evidence that more complicated attention always helps.

Reproduction instructions: docs/NEUROCROSS_REPRODUCIBILITY.md. Immutable protocol, runtime and source/weight hashes are retained in the experiment. The implementation combines established CNN, attention, TCN and participant-adaptation methods; the model name alone is not a claim of a new neural operation.

## Recorded computational cost

252 distinct fits and 17,303 committed epochs. Their recorded epoch timers sum to **15.90 hours**. This excludes pauses, setup/preprocessing and uncommitted work lost in interruptions.

A separate six-architecture GPU integration check measured 642 MiB at peak. The complete training campaign's peak GPU memory was not continuously recorded.
