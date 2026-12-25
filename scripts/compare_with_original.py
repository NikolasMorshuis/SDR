"""Check that the package reproduces the original demo script.

Runs the original demo.py from git history on file1000277_018, then the package
with the same inputs and random state. SDR amplifies rounding errors: scaling the
input by 1 + 1e-7 visibly changes the original's own results. A tolerance would
therefore prove little, and this script expects bit-identical results on the same
device. Data loading is compared separately, up to float precision.

Needs the git history, the full sample data, the original checkpoints (.pth/.pt),
the converted ones and the annotations (`python -m sdr.annotations`). To get the
checkpoints:

    wget --content-disposition -P models "https://nc.mlcloud.uni-tuebingen.de/index.php/s/85eWEAbm8S2yWLS/download"
    wget --content-disposition -P models "https://nc.mlcloud.uni-tuebingen.de/index.php/s/GAS9fGAdZsBKQfJ/download"
    python scripts/convert_checkpoints.py

The original code also needs some packages that `sdr` does not:

    pip install scikit-image scipy sigpy pandas "setuptools<81"

    python scripts/compare_with_original.py --device cuda
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "62e9e34"
SLICE = 18


def replace_once(text, old, new):
    assert text.count(old) == 1, f"expected one match for: {old}"
    return text.replace(old, new)


def run_original(workdir, device):
    """Run the original algorithm. Only device, loading and output are changed."""
    archive = subprocess.run(["git", "-C", str(ROOT), "archive", COMMIT], check=True, capture_output=True)
    subprocess.run(["tar", "x", "-C", str(workdir)], input=archive.stdout, check=True)
    (workdir / "models").symlink_to(ROOT / "models")
    (workdir / "sample_data").symlink_to(ROOT / "sample_data")
    (workdir / "data/labels_yolo_knee").symlink_to(ROOT / "data/labels_yolo_knee")
    (workdir / "data/volume_info_val.csv").write_text("volume_id,number_of_slices\nfile1000277,42\n")
    # The only function used from ultralytics, which is no longer a dependency
    ops = workdir / "ultralytics/utils"
    ops.mkdir(parents=True)
    (ops.parent / "__init__.py").touch()
    (ops / "__init__.py").touch()
    (ops / "ops.py").write_text(
        "import numpy as np, torch\n"
        "def xywh2xyxy(x):\n"
        "    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)\n"
        "    y[..., :2] = x[..., :2] - x[..., 2:] / 2\n"
        "    y[..., 2:] = x[..., :2] + x[..., 2:] / 2\n"
        "    return y\n"
    )

    code = (workdir / "demo.py").read_text()
    code = code.replace(".cuda()", f".to('{device}')").replace("'cuda'", f"'{device}'")
    # utils.py imports sporco only for a metric that the demo does not use
    code = (
        "import sys, types, torch\n"
        "_m = types.ModuleType('sporco.metric'); _m.gmsd = _m.mse = None\n"
        "sys.modules['sporco'] = types.ModuleType('sporco'); sys.modules['sporco.metric'] = _m\n"
        "_load = torch.load\n"
        "torch.load = lambda *a, **k: _load(*a, **{**k, 'map_location': 'cpu', 'weights_only': False})\n"
    ) + code
    code = replace_once(code, "        eps_adv = torch.randn(",
        "        RNG = torch.get_rng_state()\n"
        "        DEVICE_RNG = torch.cuda.get_rng_state() if torch.cuda.is_available() else RNG\n"
        "        DETECTIONS = []\n"
        "        eps_adv = torch.randn(")
    pattern = r"\n( +)(postprocessed_results = detection_model\._postprocess\([^)]*\))"
    code, n = re.subn(pattern, r"\n\1\2\n\1DETECTIONS.append(postprocessed_results[0]['instances'].to('cpu'))", code)
    assert n == 2
    code = replace_once(code, "        toc = time.time()\n",
        "        torch.save(dict(x0=x_rec_orig.cpu(), y=y_idx.cpu(), maps=mps_idx.cpu(), rng=RNG, device_rng=DEVICE_RNG, initial=outputs_npy[0],\n"
        "            variants=outputs_npy_attacked, distances=all_distances,\n"
        "            boxes=proposals_final.proposal_boxes.tensor.cpu(),\n"
        "            scores=[d.scores.detach() for d in DETECTIONS],\n"
        "            det_boxes=[d.pred_boxes.tensor.detach() for d in DETECTIONS]), 'reference.pt')\n"
        "        raise SystemExit(0)\n")
    (workdir / "demo.py").write_text(code)
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONPATH": str(workdir)}
    subprocess.run([sys.executable, "demo.py", "--debug"], cwd=workdir, env=env, check=True)
    return torch.load(workdir / "reference.pt", weights_only=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        ref = run_original(Path(tmp), args.device)

    sys.path.insert(0, str(ROOT))
    from sdr import SDRConfig, generate_diverse_reconstructions
    from sdr.data import FastMRIKnee, load_mask
    from sdr.detector import Detector

    dataset = FastMRIKnee(ROOT / "sample_data/fastMRI/knee", ROOT / "data/labels_yolo_knee")
    sample = dataset.load("file1000277", SLICE).undersample(load_mask("file1000277", 12))
    detector = Detector.from_pretrained("imagenet", ROOT / "models", device=args.device)
    torch.set_rng_state(ref["rng"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state(ref["device_rng"])
    result = generate_diverse_reconstructions(
        ref["x0"].squeeze(), ref["y"][0], ref["maps"][0], sample.mask,
        detector, boxes=sample.boxes, config=SDRConfig(seed=None),
    )

    n = len(ref["variants"])
    # The original saves the last variant first, see SDRConfig.n_updates
    n_updates = len(ref["distances"])
    order = [(n_updates - n + k) % n for k in range(n)]
    pairs = {
        "initial reconstruction": (result.original, ref["initial"]),
        "regions of interest": (result.boxes, ref["boxes"]),
        "feature distances": (result.distances, -np.array(ref["distances"])),
        "initial detection scores": (result.original_detections.scores, ref["scores"][0]),
        "initial detection boxes": (result.original_detections.pred_boxes.tensor, ref["det_boxes"][0]),
    }
    for k, i in enumerate(order):
        pairs[f"variant {i + 1}"] = (result.variants[i], ref["variants"][k])
        found = result.variant_detections[i]
        pairs[f"variant {i + 1} detection scores"] = (found.scores, ref["scores"][3 + k])
    loading = {"coil maps": (sample.maps, ref["maps"][0]), "k-space": (sample.kspace, ref["y"][0])}
    ok = True
    for name, (new, old) in {**loading, **pairs}.items():
        new, old = np.asarray(new), np.asarray(old)
        if new.shape != old.shape:
            print(f"{name:28s} FAILED: shape {new.shape} instead of {old.shape}")
            ok = False
            continue
        error = np.linalg.norm(new - old) / max(np.linalg.norm(old), 1e-12)
        ok &= bool(error <= (1e-5 if name in loading else 0))
        print(f"{name:28s} relative error {error:.1e}")
    print("PASSED" if ok else "FAILED")
    raise SystemExit(not ok)


if __name__ == "__main__":
    main()
