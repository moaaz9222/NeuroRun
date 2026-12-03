# NeuroRun-MI measured results

Retrospective E benchmark; T-only selection; all trials retained

Architecture: **temporal**. Training recipe: **pooled**.

Mean participant balanced accuracy across all predefined seeds: **71.91%**.
All 2,592 trials per seed are included. Seeds are repetitions, not additional independent participants.

| Seed | Mean participant BA | Mean participant F1 | Pooled macro precision | Pooled macro recall | Pooled macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 70.83% | 69.32% | 71.36% | 70.83% | 70.94% |
| 2026 | 71.72% | 71.16% | 72.30% | 71.72% | 71.72% |
| 2027 | 73.19% | 72.68% | 73.60% | 73.19% | 73.19% |

70% target met: **True**. 80% stretch target met: **False**.

Detailed trial probabilities, all confusion matrices, calibration metrics, and artifact flags are saved in the experiment's evaluation.json.

Published ATCNet checkpoints are a historical reproduction reference; this model was trained here from random initialization.
