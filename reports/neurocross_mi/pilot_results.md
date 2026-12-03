# NeuroRun-MI architecture pilot

Completed: 2026-10-12. Source: `artifacts/experiments/neurocross_mi/run_v1/pilot_summary.json`.

## Protocol and interpretation

Each candidate was initialized randomly and trained separately for A01, A02, and A03 using T runs 1-5 (240 trials per participant). T run 6 supplied 48 validation trials per participant. The screening seed was fixed at 42. All four classes and all original validation trials were included. The input was a four-second, 22-channel EEG window starting at the imagery cue.

Checkpoints were selected using this same T-validation run. Scores support development decisions and are not independent test estimates. The 18 jobs reuse the same 144 original validation trials across six candidates. Session E has not been read by this experiment. Historical E results from earlier work remain a separate retrospective reference.

## Complete candidate ranking

Balanced accuracy and macro F1 are averaged equally across the three participants. Class supports are balanced, so accuracy equals balanced accuracy for these validation sets.

| Rank | Candidate | A01 BA | A02 BA | A03 BA | Mean BA | Mean macro F1 | Parameters |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Temporal self-attention + TCN | 72.92% | 58.33% | 81.25% | 70.83% | 71.00% | 59,880 |
| 2 | Ungated cross-attention fusion + TCN | 79.17% | 47.92% | 81.25% | 69.44% | 69.07% | 70,484 |
| 3 | CNN + TCN | 70.83% | 50.00% | 85.42% | 68.75% | 68.30% | 50,376 |
| 4 | Gated cross-attention fusion + TCN | 77.08% | 47.92% | 81.25% | 68.75% | 66.18% | 75,140 |
| 5 | Simple temporal/spectral fusion + TCN | 64.58% | 41.67% | 81.25% | 62.50% | 60.09% | 65,540 |
| 6 | Spectral-only classifier | 64.58% | 31.25% | 66.67% | 54.17% | 53.33% | 3,296 |

## Recorded decision

Temporal self-attention and ungated cross-attention advance to cohort screening: all nine participants, held-out T runs 4, 5, and 6, seed 42. Their pilot rankings do not determine the final architecture; subsequent predeclared development rounds compare training recipes, pooled adaptation, and three confirmation seeds.

The learned gate and simple fusion did not improve the pilot mean relative to temporal self-attention under this configuration. This small development comparison does not establish that those architectural ideas are generally inferior.

All underperforming candidates, checkpoints, normalization files, predictions, metrics, and training histories remain in the experiment ledger. No final E accuracy or achievement of the 70% target is established by this pilot.
