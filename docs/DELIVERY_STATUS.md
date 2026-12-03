# NeuroRun delivery status

2026-10-10. P0 implemented. Original PRD/planning are retained as history; this
file and generated reports describe the actual delivered release.

## Data and results

327/327 EDF files downloaded from109subjects;833,940,288bytes; source SHA-256 checked.
318 valid runs;106 usable subjects;4,767 eligible windows. Subjects88/92/100 rejected
because fs128 vs160Hz; one short S104R08 trial excluded. No accuracy-based exclusions.

11 frozen bundles:personal_001 through personal_010 and population; all E0–E4 done.
Final BA personal mean0.53125; population equal-subject0.561709762956566 and
pooled0.5601849299966928. The65% development target was not met; weak accuracy is
disclosed. Scores were not used to change selected models or confidence thresholds.

## FR01–FR12 acceptance

| Requirement | Result and evidence |
|---|---|
| FR01 EDF validation | Pass: real EDF contract test; fs/channel/event validation; rejected-run manifest |
| FR02 mapping by run | Pass: only4/8/12; T1/T2 checked against actual annotation codes |
| FR03 trial manifest | Pass: unique IDs, source hash, sample bounds, split and exclusion reason |
| FR04 causal parity | Pass: arbitrary37-sample chunks and real-run replay match continuous causal outputs within1e-18 absolute tolerance |
| FR05 reconstruction | Pass: relative DWT error <1e-6; real development EEG figure/report |
| FR06 fitting boundaries | Pass: recorded disjoint folds, train-only scaler/calibration/QC, validation-only C/threshold |
| FR07 bundle contract | Pass: fs/channels/DSP/features compatibility and registry/metadata/model checksums |
| FR08 abstention | Pass: uncertain/invalid/duplicate never move; actual uncertain demo segment |
| FR09 game controls | Pass with documented lane change: Pause/Stop/Reset/Game Over tests; reset to lane0 in two-lane game |
| FR10 evaluation provenance | Pass: config/manifest/registry hashes and immutable final reports; E0–E4 ablations |
| FR11 exports | Pass: CSV/JSON metrics, evaluation predictions, session traces, Markdown/HTML/PDF and MP4 |
| FR12 truth isolated | Pass: swapping actual T1/T2 while retaining real samples leaves probabilities/commands unchanged |

13pytesttests passed before test freeze and in independent `.verify-env`; zero skips.
Machine-readable results:`reports/tests.xml`,`fresh_environment_tests.xml`.
`reports/release_verification.json`: all11actual-model replays in the fresh environment
match frozen offline probabilities within1e-10, with identical accepted/rejected decisions.
All original frozen source files and the registry were verified unchanged.
Six UI pages, exploration wavelet changes and playback controls passed AppTest and
actual Edge browser interaction. Screenshots reviewed, including DWT/filter-bank plots.

Real-clock soak:600.047seconds,72decisions,four complete development runs; no crash
or repeated trial command. Mailbox capacity1 and signal buffer480. Measured
feature→inference→command p95=10.587ms. Window3s;cue→decision3.5s plus execution.
Classifier-only latency in final_evaluation is a different measurement.
Full causal-filter→feature→model→policy/game decision-tick p95=6.26ms in a separate
development benchmark, below the250ms execution target; excludes loading/UI/acquisition.

Arabic PDF:8A4pages, Poppler-rendered and visually inspected. Demo:85.55seconds,
1711decodedframes,1280×720,20FPS,H264. Main full S001R12 at2×:7correct/8wrong.
Declared first16recordedseconds of S003R12:2uncertain. Manual5seconds labeled,
no AI commands. Truth overlay used for evaluation only. Silent rendered video.

## Documented changes and limitations

- User requested expansion:109downloads and73/18/18fixed subject allocations before results.
- Earlier reserved test25–30 retained. QC leaves73/16/17usable subjects.
- Default collisions counted with continued replay; optional Game Over supported.
- Reset uses lane0 because two lanes have no center lane.
- Signal Lab exploration does not alter frozen inference inputs.
- External weights found overlap test subjects or have incompatible inputs; no imported weights.
- Optional P1 CNN/WPT/CSP/Docker/extra lanes deferred as allowed by the PRD.
- Supported pinned sklearn1.9.1 still implements SVC probability; deprecated for1.11.
  Use the exact lockfile. A calibration migration belongs to a new release.
- Fixed game simulation60Hz is separate from browser refresh and EEG decision delay.
- Streamlit snapshot redraw is nominally10Hz; desktop Pygame targets60FPS. The
  browser30–60FPS display goal is not met by this UI; its simulation still runs60Hz.
  Higher browser redraw is a future optimization, not a measured release claim.
- QC is heuristic; probability confidence is not medically validated certainty.
- Further ML tuning requires a new independent test protocol.

Application works offline after dependencies, data and models are present.
Node/Playwright/Edge are optional PDF/browser-authoring tools, not runtime dependencies.
