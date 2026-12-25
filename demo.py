"""Run SDR on annotated fastMRI slices or on a preprocessed .npz sample."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from sdr import SDRConfig, generate_diverse_reconstructions
from sdr.data import FastMRIKnee, Sample, check_sample, load_mask
from sdr.detector import BACKBONES, Detector
from sdr.hub import MODEL_REPO
from sdr.visualize import plot_result


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--sample", help="preprocessed .npz sample; replaces the fastMRI options")
    p.add_argument("--config", default="config.yaml", help="file with the data paths")
    p.add_argument("--volume", default="file1000277", help="fastMRI volume")
    p.add_argument("--slice", type=int, help="slice index; default: all annotated slices")
    p.add_argument("--acc_factor", type=int, default=12, help="acceleration factor, even, 2 to 24")
    p.add_argument("--baserec", default="ddip", help="folder name of the initial reconstructions")
    p.add_argument("--sigma_y", type=float, default=0.0, help="noise level added to k-space")
    p.add_argument("--vit_rob", default="imagenet", choices=list(BACKBONES), help="robust backbone")
    p.add_argument("--models", default="models", help="folder with the model weights")
    p.add_argument("--hf_repo", default=MODEL_REPO, help="Hugging Face repo to use if weights are not in --models")
    p.add_argument("--use_proposed_bbox", action="store_true",
                   help="use regions proposed by the detector instead of annotations")
    p.add_argument("--gamma", type=float, default=5.0, help="data consistency weight")
    p.add_argument("--min_score", type=float, default=0.2, help="hide detections below this score in the figure")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", help="output folder; default: output_dir from the config")
    p.add_argument("--debug", action="store_true", help="also show the figure in a window")
    return p.parse_args()


def fastmri_samples(args, paths):
    """Yield the requested slices that have an initial reconstruction."""
    dataset = FastMRIKnee(paths["fastmri_data"], annotation_dir="data/labels_yolo_knee")
    recon_dir = Path(paths["initial_recons"]) / args.baserec / f"acc{args.acc_factor}"
    mask = load_mask(args.volume, args.acc_factor)
    slices = [args.slice] if args.slice is not None else dataset.annotated_slices(args.volume)
    for idx in slices:
        recon_file = recon_dir / f"{args.volume}_{idx:03d}_00.npy"
        if not recon_file.exists():
            print(f"Skipping slice {idx}: no initial reconstruction at {recon_file}")
            continue
        sample = dataset.load(args.volume, idx).undersample(mask, args.sigma_y)
        recon = torch.from_numpy(np.load(recon_file)).squeeze()
        # CSGM reconstructions are stored on the original intensity scale
        sample.init_recon = recon / sample.scale if args.baserec == "csgm" else recon
        yield sample


def save(result, sample, output, min_score):
    output.mkdir(parents=True, exist_ok=True)
    recons = torch.stack([result.original, *result.variants]).numpy()
    np.savez_compressed(output / f"{sample.name}.npz", recons=recons,
                        distances=result.distances, boxes=result.boxes.numpy())
    plot_result(result, sample, min_score).savefig(output / f"{sample.name}.png", dpi=150)


def main():
    args = parse_args()
    paths = yaml.safe_load(Path(args.config).read_text())["paths"] if not args.sample else {}
    torch.manual_seed(args.seed)
    if args.sample:
        samples = [Sample.load(args.sample)]
        output = Path(args.output or "results")
    else:
        samples = fastmri_samples(args, paths)
        output = Path(args.output or paths["output_dir"]) / args.baserec / f"acc{args.acc_factor}"

    detector = Detector.from_pretrained(args.vit_rob, args.models, args.hf_repo, args.device)
    config = SDRConfig(gamma=args.gamma, seed=args.seed)
    n_done = 0
    for sample in samples:
        start = time.time()
        check_sample(sample)
        if sample.boxes is None and not args.use_proposed_bbox:
            print(f"{sample.name} has no annotations; using regions proposed by the detector")
        result = generate_diverse_reconstructions(
            sample.init_recon, sample.kspace, sample.maps, sample.mask, detector,
            boxes=None if args.use_proposed_bbox else sample.boxes, config=config,
        )
        save(result, sample, output, args.min_score)
        n_done += 1
        print(f"{sample.name}: feature distance {result.distances[0]:.1f} -> "
              f"{result.distances[-1]:.1f}, {time.time() - start:.0f} s, saved to {output}")
        if args.debug:
            import matplotlib.pyplot as plt

            plt.imshow(plt.imread(output / f"{sample.name}.png"))
            plt.axis("off")
            plt.show()
    if n_done == 0:
        raise SystemExit("No slice was processed.")


if __name__ == "__main__":
    main()
