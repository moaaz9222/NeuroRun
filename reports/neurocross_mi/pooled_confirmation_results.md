# NeuroRun-MI pooled recipe: completed three-seed T confirmation

Recorded: 2026-10-13 at the authorized 17:32 Dubai campaign resumption.

Source records: `artifacts/experiments/neurocross_mi/run_v1/jobs/temporal/pooled/seed*/run*/A*/result.json` and `confirmation_progress.json`.

## Completed recipe coverage

The temporal self-attention + TCN architecture has 59,880 parameters. Pooled pretraining and participant adaptation completed all 81 participant jobs: nine participants, held-out T runs 4, 5, and 6, and seeds 42, 2026, and 2027. Its nine shared source fits also completed. No external pretrained weights were used.

For each fold, shared training and normalization excluded the held-out run from every participant. The shared source used 2,160 original training trials and validated on the pooled 432 held-out trials. Each participant adaptation used 240 training trials, retained the shared normalization, and validated on that participant's 48 held-out trials. Checkpoints were selected using these validation records, making the results development evidence rather than independent test estimates.

## Measured T-validation results

Each seed mean weights all nine participants equally after averaging the three held-out runs within each participant. The overall mean then averages the three predefined seed means. Macro F1 below is mean participant macro F1, rather than macro F1 from one pooled confusion matrix.

| Seed | Participant jobs | Mean participant balanced accuracy | Mean participant macro F1 |
| ---: | ---: | ---: | ---: |
| 42 | 27 | 78.55% | 78.40% |
| 2026 | 27 | 79.17% | 78.94% |
| 2027 | 27 | 80.56% | 80.29% |
| All predefined seeds | 81 | 79.42% | 79.21% |

The three seeds reuse the same original T records. Each seed covers 1,296 original validation trials across three runs; the 3,888 prediction records across seeds are repeated model predictions, not 3,888 independent trials or additional participants. The best seed is not substituted for the three-seed mean.

## Remaining comparison and final evaluation

At resumption, nine participant-only confirmation jobs remained. That comparison must finish under the predeclared protocol before the final selection is recorded. Final refit uses all eligible T records with fixed durations derived from T checkpoints; all 27 final participant/seed bundles must be verified and frozen before E scoring.

The 79.42% result does not establish the 70% or 80% E target. Final evaluation includes all 2,592 E trials per seed, every participant, and the full classification and calibration metrics. Earlier project work already observed E, so the eventual evaluation remains a retrospective benchmark with T-only selection.
