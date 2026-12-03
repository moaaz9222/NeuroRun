# NeuroRun-MI participant adaptation comparison

Recorded: 2026-10-12. Source: `artifacts/experiments/neurocross_mi/run_v1/adaptation_summary.json`.

These are T-validation development results from selected checkpoints. The new experiment has not read E and has not established final test accuracy.

## Paired protocol

All three configurations used all nine participants, held-out T runs 4, 5, and 6, seed 42, and the same cue-aligned four-second, 22-channel inputs. Each configuration has 27 participant fits and 1,296 original validation trials across the three held-out runs. Candidate scores average folds within participants and then weight participants equally.

For pooled temporal training, each fold's shared source used 2,160 training trials: five runs from every participant. The held-out run was excluded from all nine participants before fitting normalization or model parameters. Each of the nine adaptations then used its own 240 training trials and retained the source's pooled training-only normalization. Validation comprised 48 trials per participant. Shared fits validated on the pooled 432 held-out trials. These validation records determined checkpoint selection, so the scores remain development estimates.

Both temporal recipes share the 59,880-parameter architecture. Participant-only and shared training used an initial peak learning rate of 1e-3; adaptation used 1e-4. The predeclared budgets were 200 initial/shared epochs and 100 adaptation epochs, with their respective early-stopping rules. No external weights were used.

## Complete configuration ranking

| Configuration | Mean participant balanced accuracy | Mean participant macro F1 |
| --- | ---: | ---: |
| Temporal self-attention + pooled training + adaptation | 78.55% | 78.40% |
| Temporal self-attention + participant-only training | 75.62% | 75.52% |
| Cross-attention + participant-only training | 73.07% | 72.68% |

The pooled temporal recipe improved the observed mean by 2.93 percentage points relative to the same temporal architecture trained participant by participant. This is participant adaptation, not generalization to an unseen person. The individual differences are heterogeneous.

| Participant | Temporal participant-only BA | Temporal pooled/adapted BA | Difference in percentage points |
| --- | ---: | ---: | ---: |
| A01 | 77.08% | 83.33% | +6.25 |
| A02 | 56.94% | 60.42% | +3.47 |
| A03 | 83.33% | 88.19% | +4.86 |
| A04 | 62.50% | 65.97% | +3.47 |
| A05 | 71.53% | 78.47% | +6.94 |
| A06 | 68.06% | 72.22% | +4.17 |
| A07 | 85.42% | 84.72% | -0.69 |
| A08 | 87.50% | 86.11% | -1.39 |
| A09 | 88.19% | 87.50% | -0.69 |

Six participants improved and three declined under the pooled recipe. Every participant remains included in the aggregate, including A02 and A04. This first-seed comparison does not establish seed robustness or the final E result.

## Recorded next step

The temporal pooled/adapted and temporal participant-only recipes advance to confirmation across seeds 42, 2026, and 2027, all nine participants, and all three predeclared held-out T runs. Identical completed seed-42 jobs are reused. Subsequent selection uses T only; refit durations are derived from the selected T checkpoints under the fixed rule.

All 27 final participant/seed bundles must be refitted and frozen before E scoring. The final report will include every predefined seed and all 2,592 E trials per seed. Historical E results have already been observed in earlier project work, so that evaluation remains retrospective.
