"""Convert the original .pth/.pt checkpoints to safetensors.

This unpickles the files, so only run it on checkpoints from a trusted source.
Training state and duplicate entries are dropped.
"""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

FILES = {
    "vitdet_clean": "vitdet_clean.pth",
    "vitdet_robust_ft_in": "vitdet_robust_ft_in.pt",
    "vitdet_robust_ft_fastmri": "vitdet_robust_ft_fastmri.pt",
    "faster_rcnn_r101_eval": "faster_rcnn_r101_eval.pth",
}


def clean(state):
    """Drop ``stages.*``, which the backbone checkpoints store as aliases of ``simfp_*``."""
    kept = {k: v.contiguous().clone() for k, v in state.items() if not k.startswith("stages.")}
    for key, value in state.items():
        if key.startswith("stages."):
            stage, rest = key.split(".", 2)[1:]
            # stages 0-3 have strides 4, 8, 16, 32, i.e. simfp_2 to simfp_5
            if not torch.equal(value, kept[f"simfp_{int(stage) + 2}.{rest}"]):
                raise ValueError(f"{key} is not a duplicate")
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, default=Path("models"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, filename in FILES.items():
        source = args.input / filename
        if not source.exists():
            print(f"Skipping {source}: not found")
            continue
        state = torch.load(source, map_location="cpu", weights_only=False)
        state = clean(state.get("model", state))
        target = args.output / f"{name}.safetensors"
        save_file(state, target, metadata={"format": "pt"})
        saved = load_file(target)
        assert saved.keys() == state.keys()
        assert all(torch.equal(saved[k], state[k]) for k in state)
        print(f"{target}: {len(state)} tensors, {target.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
