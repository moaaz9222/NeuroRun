# Starting projects reviewed on 2026-10-10

Review method: repository documentation, GitHub API file inventories, and selected
source files. No upstream application has been run locally during this review.

## Selected references

### SethR0ice/eeg-bci-toolkit

- Repository: https://github.com/SethR0ice/eeg-bci-toolkit
- License: MIT; standalone LICENSE and package metadata checked.
- Reviewed: data.py, preprocessing.py, pipeline.py, classify.py, pyproject.toml.
- Useful: MNE download/read/channel normalization, annotation lookup, band-power
  features, sklearn pipeline organization, test structure.
- Required adaptation: preserve run/trial metadata rather than filtering one
  combined train/test recording; replace ShuffleSplit with run-based development
  folds; replace noncausal FIR with the shared causal SOS path.
- The convenience wrapper fits ICA before cross-validation. Do not reuse that
  wrapper as NeuroRun's evaluation protocol. Omit ICA in the initial release.
- Its default CSP has six components; this cannot be copied unchanged to a
  three-channel experiment. CSP is an extension and must respect channel rank.
- No Wavelet, game or complete streaming controller is supplied.

### goyalyatin/Car-Racing-Pygame

- Repository: https://github.com/goyalyatin/Car-Racing-Pygame
- License: MIT; LICENSE confirmed.
- Reviewed: requirements.txt and src/python/car_racing_simple.py.
- Useful: drawing, obstacle animation, avoidance score, collision and pause ideas.
- Required adaptation: isolate state/update/render, convert continuous keyboard
  motion to two absolute lanes, accept idempotent commands, seed the obstacle
  schedule, remove nested restart loops and fix relative asset paths.
- The module initializes a window and starts loops on import. Do not import it
  into the app unchanged. Its speed/difficulty settings are unsuitable for slow
  EEG decisions until adjusted.

## Additional references

### Z-bros/EEG-MotorImagery

https://github.com/Z-bros/EEG-MotorImagery

Full MIT text is in README.md even though GitHub's API reports no detected
license. Reviewed the dashboard entry point and file inventory. Useful for
Streamlit page organization, plots and per-subject result presentation. Reported
metrics and hardcoded dashboard numbers belong to that project; they are not
NeuroRun results. The larger preprocessing/deep-learning pipeline is outside the
initial release.

### zarakel/total-perspective-vortex

https://github.com/zarakel/total-perspective-vortex

Reviewed src/features.py and inventory. Contains actual db4 DWT and FBCSP-related
code. Its Wavelet features are mean absolute coefficients and standard deviation,
not the energy/entropy contract in NeuroRun. Exceptions silently become zero
features; our implementation must expose invalid input instead. No license file
or explicit reuse grant was identified in the reviewed material. Reference for
comparison; do not treat it as a ready implementation of the PRD.

### gabfarmarcondes/Motor-Imagery-BCI

https://github.com/gabfarmarcondes/Motor-Imagery-BCI

Reviewed src/play_bci.py, documentation and inventory. Actual EEG-model-game
integration using prerecorded BCI IV-2a, four classes, a grid game and saved
EEGNet weights. Space triggers one full-trial inference; it is not continuous
causal playback. True class is passed to game-state scoring, which does not fit
NeuroRun's ground-truth isolation. The held-out run also supplies validation and
early stopping, so its displayed accuracy is not an untouched final-test result.
No explicit license was identified. Architectural reference, not the selected
base or a source of trusted model bundles.

## Reuse procedure

Pin the selected upstream commits and preserve their notices in reference
snapshots. Record each imported file and our changes in THIRD_PARTY_NOTICES.md.
Only run reviewed source; do not load downloaded pickle/joblib/model bundles.
Do not copy upstream metrics into our UI. Verification of local installation is
separate from reproducing upstream EEG results.
