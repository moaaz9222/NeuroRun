"""Train participant A01 while GPU dependencies download; never open session E."""

from neurorun.common import ROOT
from neurorun.models.fusion import train_subject

train_subject(
    ROOT / "data/raw/bnci2014_001",
    ROOT / "artifacts/models/fusion_v2",
    subject=1,
    variant="fusion",
    epochs=200,
    seed=42,
)
