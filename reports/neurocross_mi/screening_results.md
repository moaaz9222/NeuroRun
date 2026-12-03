# NeuroRun-MI cohort screening and training-recipe pilot

Recorded: 2026-10-12. These are checkpoint-selected T-validation development results. Final E evaluation is pending.

## Cohort screening

Sources: `artifacts/experiments/neurocross_mi/run_v1/screen_summary.json` and individual job records.

Both shortlisted architectures used all nine participants, seed 42, and held-out T runs 4, 5, and 6. Each participant fit used 240 original training trials and 48 validation trials. There were 27 jobs per candidate, with 1,296 original validation trials per candidate across the three disjoint run sets. Checkpoints were selected using their corresponding validation run, so these scores are development evidence rather than independent test estimates. Scores are averaged over folds within each participant and then equally over participants.

| Candidate | Mean balanced accuracy | Mean participant macro F1 | Parameters |
| --- | ---: | ---: | ---: |
| Temporal self-attention + TCN | 75.62% | 75.52% | 59,880 |
| Ungated cross-attention + TCN | 73.07% | 72.68% | 70,484 |

| Participant | Temporal BA | Cross-attention BA |
| --- | ---: | ---: |
| A01 | 77.08% | 76.39% |
| A02 | 56.94% | 60.42% |
| A03 | 83.33% | 75.69% |
| A04 | 62.50% | 50.00% |
| A05 | 71.53% | 71.53% |
| A06 | 68.06% | 72.92% |
| A07 | 85.42% | 81.94% |
| A08 | 87.50% | 80.56% |
| A09 | 88.19% | 88.19% |

The temporal architecture leads by 2.55 percentage points on the overall development mean. Cross-attention performs better for A02 and A06, so the aggregate ranking does not describe every participant identically. Difficult participants remain in every aggregate score.

## Temporal training-recipe pilot

Source: `artifacts/experiments/neurocross_mi/run_v1/recipe_pilot_summary.json`.

This separate pilot holds the temporal architecture fixed and compares five recipes on A01-A03, held-out T run 6, seed 42. Each recipe has three participant jobs. Contrastive and consistency recipes also include the predeclared mild augmentation; their differences from the baseline therefore involve both that augmentation and the extra objective. Five-crop prediction averages the five crop probability vectors into one original-trial prediction.

| Recipe | A01 BA | A02 BA | A03 BA | Mean BA | Mean participant macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary cross-entropy | 72.92% | 58.33% | 81.25% | 70.83% | 71.00% |
| Supervised contrastive + augmentation | 75.00% | 54.17% | 79.17% | 69.44% | 69.66% |
| Two-view consistency + augmentation | 72.92% | 56.25% | 79.17% | 69.44% | 69.19% |
| Five overlapping two-second crops | 85.42% | 54.17% | 68.75% | 69.44% | 67.52% |
| Mild augmentation | 68.75% | 41.67% | 85.42% | 65.28% | 65.40% |

The ordinary cross-entropy recipe advances under the predeclared selection rule. Correlated crops did not produce a fixed accuracy gain in this pilot. Their improvement for A01 came with lower results for A02 and A03. These observations concern this small pilot and its configurations, not a general rejection of augmentation or representation learning.

## Next comparison and remaining evidence

The adaptation round compares temporal participant-only training, cross-attention participant-only training, and temporal pooled training followed by participant adaptation. For each fold, the pooled source excludes that held-out T run from every participant. Only completed T results determine the next shortlist.

All nine participants, three confirmation seeds, all-T refit, complete-cohort artifact verification, and all 2,592 E trials per seed remain required before a final target claim. Existing ATCNet and NeuroWaveFusion E results use their historical protocols and are preserved separately.
