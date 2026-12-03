# NeuroRun-MI: completed paired three-seed T confirmation

Recorded: 2026-10-13. Sources: `confirmation_summary.json`, individual job records, and `release/selection.json` in `artifacts/experiments/neurocross_mi/run_v1/`.

## Complete comparison

Both finalists use the same 59,880-parameter temporal CNN, self-attention, and TCN architecture. Both completed all nine participants, held-out T runs 4, 5, and 6, and seeds 42, 2026, and 2027. Each recipe has 81 participant fits. Pooled initialization additionally has nine shared source fits. Every fold uses 240 participant training trials and 48 validation trials. Pooled sources exclude the held-out run from every participant before normalization and parameter fitting.

Checkpoint selection uses the corresponding held-out T run. Consequently, these numbers support the predeclared development selection and are not independent test estimates. Each headline mean averages folds and seeds within participants before weighting the nine participants equally. Macro F1 is mean participant macro F1.

| Recipe | Seed | Participant fits | Mean participant balanced accuracy | Mean participant macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Participant-only | 42 | 27 | 75.62% | 75.52% |
| Participant-only | 2026 | 27 | 77.01% | 76.91% |
| Participant-only | 2027 | 27 | 75.23% | 75.04% |
| Pooled + adaptation | 42 | 27 | 78.55% | 78.40% |
| Pooled + adaptation | 2026 | 27 | 79.17% | 78.94% |
| Pooled + adaptation | 2027 | 27 | 80.56% | 80.29% |
| Participant-only, all seeds | All | 81 | 75.95% | 75.82% |
| Pooled + adaptation, all seeds | All | 81 | 79.42% | 79.21% |

The pooled recipe improves the observed balanced-accuracy mean by 3.47 percentage points. It leads for eight participants and declines for A07. Every participant remains in the aggregate.

| Participant | Participant-only BA | Pooled/adapted BA | Difference in percentage points |
| --- | ---: | ---: | ---: |
| A01 | 78.01% | 83.10% | +5.09 |
| A02 | 57.41% | 62.50% | +5.09 |
| A03 | 84.03% | 88.43% | +4.40 |
| A04 | 61.57% | 65.74% | +4.17 |
| A05 | 73.15% | 77.78% | +4.63 |
| A06 | 69.21% | 75.69% | +6.48 |
| A07 | 88.19% | 86.81% | -1.39 |
| A08 | 84.26% | 85.65% | +1.39 |
| A09 | 87.73% | 89.12% | +1.39 |

The seeds and recipes reuse the same original T records. Repeated predictions across seeds are not additional independent trials or participants. The 80.56% best-seed development score does not replace the predefined three-seed mean.

## T-only selection and fixed final refit

The predeclared ranking selects temporal pooled training followed by participant adaptation. `release/selection.json` records the choice before E scoring, with all seeds and deployment seed 42 fixed.

Each shared final model trains on all 2,592 T trials for 97 epochs. Each participant adaptation uses all 288 of that participant's T trials, retains shared normalization, and runs for a fixed duration derived from the rounded median of selected T checkpoints.

| Participant | Fixed adaptation epochs |
| --- | ---: |
| A01 | 34 |
| A02 | 17 |
| A03 | 31 |
| A04 | 16 |
| A05 | 26 |
| A06 | 24 |
| A07 | 30 |
| A08 | 27 |
| A09 | 32 |

Thirty final fits are required: three shared fits and 27 participant/seed models. E evaluation begins only after all 27 participant bundles pass cohort verification and their manifest is frozen. Every seed must include all 2,592 E trials with full precision, recall, F1, confusion matrices, calibration, and uncertainty reporting.

E was already observed during earlier project work. The eventual new evaluation is therefore a retrospective benchmark with T-only selection, not a fresh blind test. The 70% and 80% E objectives remain unevaluated at this development checkpoint. Existing ATCNet and NeuroWaveFusion results are preserved as historical comparisons with their original protocols.
