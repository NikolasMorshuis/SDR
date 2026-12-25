"""Hugging Face locations of the released models and the example slice."""
import os
from pathlib import Path

# Set these after uploading, e.g. "user/sdr-vitdet-fastmri-knee"
MODEL_REPO = os.environ.get("SDR_MODEL_REPO") or None
SAMPLE_REPO = os.environ.get("SDR_SAMPLE_REPO") or None
SAMPLE_FILE = "file1000277_018_acc12.npz"


def load_example(folder="sample_data"):
    """Load the example slice from ``folder`` or from Hugging Face."""
    from .data import Sample

    path = Path(folder) / SAMPLE_FILE
    if not path.exists():
        if SAMPLE_REPO is None:
            raise FileNotFoundError(f"'{path}' does not exist. Create it with scripts/make_sample.py.")
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(SAMPLE_REPO, SAMPLE_FILE, repo_type="dataset")
    return Sample.load(path)
