# NeuroRun-MI development ablations

These are T-validation results selected during development, not final E accuracies.

| Stage | Candidate | Recipe | People | Fits | BA | Macro F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| pilot | temporal | personal | 3 | 3 | 70.83% | 71.00% |
| pilot | cross | personal | 3 | 3 | 69.44% | 69.07% |
| pilot | cnn | personal | 3 | 3 | 68.75% | 68.30% |
| pilot | gated | personal | 3 | 3 | 68.75% | 66.18% |
| pilot | concat | personal | 3 | 3 | 62.50% | 60.09% |
| pilot | spectral | personal | 3 | 3 | 54.17% | 53.33% |
| screen | temporal | personal | 9 | 27 | 75.62% | 75.52% |
| screen | cross | personal | 9 | 27 | 73.07% | 72.68% |
| recipe_pilot | temporal | personal | 3 | 3 | 70.83% | 71.00% |
| recipe_pilot | temporal | contrastive | 3 | 3 | 69.44% | 69.66% |
| recipe_pilot | temporal | consistent | 3 | 3 | 69.44% | 69.19% |
| recipe_pilot | temporal | crops | 3 | 3 | 69.44% | 67.52% |
| recipe_pilot | temporal | augmented | 3 | 3 | 65.28% | 65.40% |
| adaptation | temporal | pooled | 9 | 27 | 78.55% | 78.40% |
| adaptation | temporal | personal | 9 | 27 | 75.62% | 75.52% |
| adaptation | cross | personal | 9 | 27 | 73.07% | 72.68% |
| confirmation | temporal | pooled | 9 | 81 | 79.42% | 79.21% |
| confirmation | temporal | personal | 9 | 81 | 75.95% | 75.82% |

Only comparisons within the same stage share its cohort/folds/budget. The pilot uses A01–A03/run 6/seed 42. Screening and adaptation use all nine people, runs 4–6, seed 42. Confirmation repeats both temporal finalists over all three seeds. Auxiliary branch loss was not a real-data recipe comparison for the temporal finalists. A no-TCN ablation, wavelet alternative, bidirectional cross-attention, external pretraining, controlled ATCNet retraining and ensembles were not evaluated by this campaign.
