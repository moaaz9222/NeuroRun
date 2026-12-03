# NeuroRun 2.0 model card

115 local personal models; CSP, FBCSP, wavelet CSP or tangent covariance features
with LDA/LR. Native 160 Hz (21 motor EEG channels) or 250 Hz (22 EEG channels).

BNCI independent session E: 80.86% mean participant BA,
9 participants / 1296 binary imagery trials, 95% participant-bootstrap interval
69.21%-90.82%.
Individual performance varies from 47.92% to 97.92%.

PhysioNet first ten: v1 53.13%, v2 62.95%. Expanded 106-person cohort:
62.09%. Retrospective follow-up; old tests already opened.

All headline scores include low-confidence and quality-rejected trial predictions.
Confidence/quality affects game commands, with coverage reported separately.
Selected-model OOF confidence thresholds are not evidence of calibrated probabilities.
No external pretrained weights. No EOG features. No expert artifact test exclusions.

Intended use: local educational recorded EEG replay. Not live thought reading or a
medical product. The current player's thoughts are not measured without hardware.
Personal models require the same participant and source. New population models were
not trained; the original population baseline remains a v1 experiment.

All BNCI bundles frozen before E scoring; no test-feedback refitting. Frozen sources
archived under references/releases/v2, formatting equivalence verified by AST.
Reconstruction and all windows use past samples. One command per trial; hold on
abstention. Game obstacles use independent randomness. FPS is browser/machine-specific.
