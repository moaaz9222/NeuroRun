# NeuroRun decisions

Recorded: 2026-10-10. These are implementation decisions, not experiment results.

| ID | Decision | Reason |
|---|---|---|
| D01 | Local recorded EEG replay; no headset | User has no EEG hardware |
| D02 | One developer; two-week core, extensions through week six | User's delivery window |
| D03 | PhysioNet runs 4/8/12; C3/Cz/C4 initially | Match the PRD's binary imagery task |
| D04 | Personal development runs 4/8; final test run 12 | Preserve recording boundaries |
| D05 | Pilot subjects 1/2/3; personal cohort 1–10 | Fix the initial cohort before model results |
| D06 | Reserve subjects 25–30 for the cross-subject extension | Keep future subject test data outside core experiments |
| D07 | Source reference preserved; causal filters reset per run | Match training with playback |
| D08 | Two lanes; starting lane 0 (left); commands select an absolute lane | Resolve the PRD's two-lane/middle-position ambiguity |
| D09 | Game obstacle schedule independent of labels and predictions | Prevent game construction from manufacturing success |
| D10 | Score measures obstacle avoidance; classifier metrics remain separate | Correct classifications need not avoid random obstacles |
| D11 | E0–E3 core; E4 and cross-subject work deferred if delivering at two weeks | Document the reduced scope relative to full P0 |
| D12 | Confidence 0.70 and obstacle timings are initial development settings | Freeze after validation, before final test |
| D13 | No CNN, WPT, Docker or 3D in the initial release | Protect the critical path |
| D14 | Python 3.12 local virtual environment | Available runtime; isolate project dependencies |
| D15 | Reuse selected upstream modules, not their complete evaluation pipelines | Their split/filtering defaults differ from this PRD |
| D16 | Download all 109 subjects, 327 imagery runs; retain personal cohort 1–10 | User requested large training data on 2026-10-10 |
| D17 | Population train 1–18 and 31–85; validation 19–24 and 86–97; test 25–30 and 98–109 | Fixed disjoint 73/18/18 subject groups before results; preserves D06 |
| D18 | Implement E0–E4 and cross-subject evaluation in this release | User authorized the entire project; supersedes D11 |
| D19 | Official public S3 mirror verified against canonical PhysioNet SHA-256 | Faster transport of identical source bytes |
| D20 | Train classical models locally; decline incompatible all-subject pretrained weights | Their training overlaps our held-out cohort |
| D21 | C in {0.1, 1, 10}; threshold grid 0.50–0.90 with validation coverage >=50% | Select accepted validation accuracy, then coverage; never test |
| D22 | QC limit = training 99.5th percentile peak-to-peak ×1.5; flat floor 1e-12 V | Explicit heuristic fitted separately within each training fold |
| D23 | Default collisions counted with continued replay; optional Game Over | Show entire recording including model mistakes |
| D24 | Cache includes reserved test rows; fitting/selection never uses their scores | Independent per-run causal preprocessing is fixed and label-free |

Changes to cohorts, exclusions, feature definitions and selection rules must be
recorded here before final test evaluation. Data-quality exclusions need a stated
reason; model accuracy is not a reason to exclude a subject.
