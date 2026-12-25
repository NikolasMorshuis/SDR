"""Preprocess one fastMRI slice into the small .npz format used by the demos.

The output contains fastMRI data. Do not share it without permission from NYU.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from sdr.data import FastMRIKnee, check_sample, load_mask

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="sample_data/fastMRI/knee")
    p.add_argument("--annotations", default="data/labels_yolo_knee")
    p.add_argument("--volume", default="file1000277")
    p.add_argument("--slice", type=int, default=18)
    p.add_argument("--acc_factor", type=int, default=12)
    p.add_argument("--recon", help="complex .npy initial reconstruction")
    p.add_argument("--output", type=Path, default=Path("sample_data"))
    args = p.parse_args()

    sample = FastMRIKnee(args.root, args.annotations).load(args.volume, args.slice)
    sample.undersample(load_mask(args.volume, args.acc_factor))
    recon = args.recon or (
        f"sample_data/initial_recons/ddip/acc{args.acc_factor}/{sample.name}_00.npy"
    )
    sample.init_recon = torch.from_numpy(np.load(recon)).squeeze().to(torch.complex64)
    check_sample(sample)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{sample.name}_acc{args.acc_factor}.npz"
    sample.save(path)
    print(f"Saved {path} ({path.stat().st_size / 1e6:.0f} MB)")
