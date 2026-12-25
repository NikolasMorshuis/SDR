"""Hugging Face location of the released models, and the example slice."""
import os
from pathlib import Path

MODEL_REPO = os.environ.get("SDR_MODEL_REPO") or "FlyingDutchman123/sdr-vitdet-fastmri-knee"


def load_example(folder="sample_data"):
    """Load the artificial example slice. It is created on first use and kept in ``folder``."""
    from .data import Sample
    from .synthetic import make_sample

    path = Path(folder) / "synthetic_knee.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        make_sample().save(path)
    return Sample.load(path)
