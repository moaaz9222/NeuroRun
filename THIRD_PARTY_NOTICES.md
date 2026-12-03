# Third-party references

Updated 2026-10-10. The application reuses MNE, SciPy, PyWavelets, scikit-learn,
Pygame, Streamlit, Plotly, NumPy, pandas, Matplotlib and imageio. GitHub snapshots
below were reviewed as references. No snapshot source files/artwork or external
pretrained weights were copied into the application. The integrated causal pipeline
and game drawing were written for NeuroRun. Code notices do not license the dataset.

| Project | Source | Notice | Intended use |
|---|---|---|---|
| eeg-bci-toolkit | https://github.com/SethR0ice/eeg-bci-toolkit | MIT; keep original LICENSE with snapshot | Data/feature/pipeline reference |
| Car-Racing-Pygame | https://github.com/goyalyatin/Car-Racing-Pygame | MIT; keep original LICENSE with snapshot | Game drawing and mechanics reference |
| EEG-MotorImagery | https://github.com/Z-bros/EEG-MotorImagery | Full MIT text in original README | Optional dashboard reference |

Snapshot commit IDs and selected reference-file checksums are recorded in
`references/upstream_sources.json` once reference preparation succeeds.

When importing code, add the original path, pinned commit, copyright notice,
destination and changes here. Code attribution does not replace dataset citation.

Dataset: PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0,
https://physionet.org/content/eegmmidb/1.0.0/ ; DOI 10.13026/C28G6P.
Data attribution: Schalk, G. (2009). EEG Motor Movement/Imagery Dataset (v1.0.0),
PhysioNet. DOI10.13026/C28G6P. Also cite Schalk et al. BCI2000 (2004),
DOI10.1109/TBME.2004.827072, and Goldberger et al. PhysioNet (2000),
DOI10.1161/01.CIR.101.23.e215. Dataset uses Open Data Commons Attribution License1.0,
as stated by PhysioNet. Raw EDFs are not in source control.
# NeuroRun v2 additions

- BNCI2014-001 / BCI Competition IV dataset 2a: original MAT recordings from
  https://bnci-horizon-2020.eu/database/data-sets/001-2014/ . Dataset catalogue lists
  CC BY-ND 4.0, Institute for Knowledge Discovery, Graz University of Technology.
  Cite Brunner, Leeb, Müller-Putz, Schlögl and Pfurtscheller, BCI Competition 2008
  Graz dataset A: https://www.bbci.de/competition/iv/desc_2a.pdf . Original recordings
  are preserved unchanged. Raw files and trained binaries are excluded from Git.
- FastAPI (MIT) and Uvicorn (BSD-3-Clause) provide the local dashboard API/server.
- Plotly.js (MIT) is bundled locally from installed Plotly; its license header is
  preserved in `app/web/plotly.min.js`.
- Spatial filters and Canvas renderer were implemented in this project. MOABB
  documentation was consulted to verify channel order, MAT units and event indexing;
  no MOABB code or pretrained weights were copied.

# NeuroRun v3: official pretrained ATCNet

- Upstream: Hamdi Altaheri / King Saud University, EEG-ATCNet,
  https://github.com/Altaheri/EEG-ATCNet
- Pinned commit: 65162fb359ea46a2f62c885a9987247ab491ee7a.
- Original models.py and attention_models.py are copied into
  src/neurorun/vendor/atcnet/. Copyright notices and the full Apache-2.0 LICENSE
  are preserved. Changes: TensorFlow Keras imports use tf_keras for compatible
  loading of original Keras 2 H5 weights; attention import is package-relative.
- Nine original results/saved models/run-1/subject-N.h5 checkpoints are copied
  unchanged into artifacts/models/v3/atcnet_ANN.h5. Exact URLs, commit and SHA256
  hashes are retained in references/atcnet_sources.json and UPSTREAM_PROVENANCE.json.
- Input extraction and per-channel/per-time standardization follow the original
  preprocess.py convention. The 288 session-T trials recover scaler statistics;
  no session-E data is used to fit these statistics. The checkpoints are external
  pretrained assets; their measured session-E scores are a reproduction of public
  assets, not a new independently trained result.
- Paper: Altaheri, Muhammad and Alsulaiman, Physics-Informed Attention Temporal
  Convolutional Network for EEG-Based Motor Imagery Classification, IEEE TII 2023,
  DOI: 10.1109/TII.2022.3197419.
- TensorFlow (Apache-2.0), tf-keras (Apache-2.0), h5py (BSD-3-Clause).

# NeuroWaveFusion: project training from scratch

- `src/neurorun/models/fusion.py` is a project implementation combining a compact
  temporal/spatial convolution branch with a DWT log-energy branch and late fusion.
  The temporal branch follows established EEGNet-style depthwise and separable
  convolution ideas: Lawhern et al., EEGNet, J. Neural Engineering 2018,
  https://arxiv.org/abs/1611.08024 , DOI 10.1088/1741-2552/aace8c.
- No EEGNet/ATCNet source files or external checkpoints are loaded by this training
  path. The temporal topology is credited to established techniques; this project
  does not assert that the combined architecture is a novel research invention.
- PyWavelets provides db4 DWT; common-average reference and the fixed 4..40 Hz filter
  are implemented with NumPy and SciPy. These operations use only the available EEG
  window. Statistics and epoch selection use session T only.
- The first v1 experiment and its source are preserved in
  `artifacts/models/fusion_v1` and `references/releases/fusion_v1/fusion.py`.
  The smaller v2 design was selected after examining A01 session-T validation only;
  no session-E feedback was used for that change.
- Training logs, optimizer checkpoints, initial/final parameter hashes, normalization
  artifacts, runtime versions and physical devices are saved per participant.
  Previously observed session-E benchmark results are disclosed in the evaluation.
