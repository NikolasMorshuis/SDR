"""Load fastMRI knee data, undersampling masks and preprocessed samples."""
import json
import pickle
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import yaml

from .physics import fft2c, ifft2c

ASSETS = Path(__file__).parent / "assets"
IMAGE_SIZE = 320
ACCELERATIONS = tuple(range(2, 25, 2))


@lru_cache(maxsize=None)
def class_names() -> List[str]:
    """Names of the 22 fastMRI+ knee classes, ordered by class index."""
    labels = yaml.safe_load((ASSETS / "label_map.yaml").read_text())
    return [labels[i] for i in sorted(labels)]


def patient_split(split: str) -> List[str]:
    """Volumes of the ``val`` or ``test`` split (both from fastMRI multicoil_val)."""
    return json.loads((ASSETS / f"{split}_patients.json").read_text())


@lru_cache(maxsize=None)
def _test_masks():
    with open(ASSETS / "test_masks.pkl", "rb") as f:  # trusted file, part of this package
        return pickle.load(f)


def load_mask(volume: str, acceleration: int) -> torch.Tensor:
    """The fixed 1D mask of a test volume, shape ``(320,)``."""
    if acceleration not in ACCELERATIONS:
        raise ValueError(f"acceleration must be one of {ACCELERATIONS}, got {acceleration}")
    masks = _test_masks()
    if volume not in masks:
        raise KeyError(f"No mask for '{volume}'; masks exist for the test volumes only")
    # Stored in the order 24x, 22x, ..., 2x
    return torch.from_numpy(masks[volume][-acceleration // 2]).float()


@dataclass
class Sample:
    """One preprocessed slice. See the README for the format."""

    name: str
    maps: torch.Tensor  # complex (coils, H, W), sum(|maps|^2) = 1
    init_recon: Optional[torch.Tensor] = None  # complex (H, W)
    image: Optional[torch.Tensor] = None  # fully sampled reference, complex (H, W)
    kspace: Optional[torch.Tensor] = None  # undersampled, complex (coils, H, W)
    mask: Optional[torch.Tensor] = None  # (W,) or (H, W)
    boxes: Optional[torch.Tensor] = None  # (N, 4), normalised xywh
    labels: Optional[torch.Tensor] = None  # (N,) class indices
    scale: float = 1.0  # intensities were divided by this value

    def undersample(self, mask: torch.Tensor, sigma: float = 0.0) -> "Sample":
        """Simulate a measurement from ``image``, with optional Gaussian noise."""
        if self.image is None:
            raise ValueError("The sample has no fully sampled image")
        self.mask = mask
        kspace = fft2c(self.maps * self.image)
        if sigma > 0:
            kspace = kspace + sigma * torch.randn_like(kspace)
        self.kspace = kspace * mask
        return self

    def save(self, path):
        arrays = {k: v for k, v in vars(self).items() if v is not None}
        np.savez_compressed(path, **{k: np.asarray(v) for k, v in arrays.items()})

    @classmethod
    def load(cls, path) -> "Sample":
        """Load an ``.npz`` file. Pickled content is rejected."""
        with np.load(path, allow_pickle=False) as f:
            known = [k for k in cls.__dataclass_fields__ if k in f.files]
            data = {k: f[k] for k in known}
        if "maps" not in data:
            raise ValueError("The file has no 'maps' array")
        name = str(data.pop("name", Path(path).stem))
        scale = float(data.pop("scale", 1.0))
        return cls(name=name, scale=scale, **{k: torch.from_numpy(v) for k, v in data.items()})


def check_sample(sample: Sample) -> None:
    """Raise ``ValueError`` if a sample cannot be used as SDR input."""
    for key in ("maps", "kspace", "mask", "init_recon"):
        value = getattr(sample, key)
        if value is None:
            raise ValueError(f"The sample has no '{key}'")
        if not torch.isfinite(value.abs()).all():
            raise ValueError(f"'{key}' contains NaN or infinite values")
    H, W = sample.init_recon.shape[-2:]
    if sample.init_recon.dim() != 2 or sample.maps.dim() != 3 or sample.maps.shape[1:] != (H, W):
        raise ValueError("Expected init_recon (H, W) and maps (coils, H, W)")
    if sample.kspace.shape != sample.maps.shape:
        raise ValueError("kspace and maps must have the same shape")
    if sample.mask.shape not in ((W,), (H, W)):
        raise ValueError("mask must have shape (W,) or (H, W)")
    if not ((sample.mask == 0) | (sample.mask == 1)).all():
        raise ValueError("mask must only contain 0 and 1")
    power = sample.maps.abs().pow(2).sum(0)
    if not torch.allclose(power, torch.ones_like(power), atol=1e-2):
        raise ValueError("Coil maps must be normalised: sum(|maps|^2) over the coils must be 1")
    peak = float(torch.quantile(sample.init_recon.abs().float(), 0.99))
    if not 0.3 < peak < 3:
        raise ValueError(
            f"The 99th percentile of |init_recon| is {peak:.3g} but should be about 1. "
            "Divide init_recon and kspace by the same constant."
        )
    residual = (fft2c(sample.maps * sample.init_recon) - sample.kspace) * sample.mask
    error = float(residual.norm() / (sample.kspace * sample.mask).norm())
    if error > 0.5:
        raise ValueError(
            f"init_recon does not fit kspace (relative error {error:.2f}). "
            "Check the FFT convention, orientation and intensity scale."
        )


def _center_crop(x, h, w):
    top = int(round((x.shape[-2] - h) / 2.0))
    left = int(round((x.shape[-1] - w) / 2.0))
    return x[..., top : top + h, left : left + w]


def _resize_maps(maps: torch.Tensor) -> torch.Tensor:
    """Crop coil maps in image space (rows) and k-space (columns), then normalise."""
    H, W = maps.shape[-2:]
    top, left = H // 2 - IMAGE_SIZE // 2, W // 2 - IMAGE_SIZE // 2
    maps = fft2c(maps)[..., left : left + IMAGE_SIZE]
    maps = _ifft_rows(maps)[..., top : top + IMAGE_SIZE, :]
    maps = ifft2c(_fft_rows(maps))
    return maps / maps.abs().pow(2).sum(0).sqrt()


def _fft_rows(x):
    return torch.fft.fftshift(
        torch.fft.fft(torch.fft.ifftshift(x, dim=-2), dim=-2, norm="ortho"), dim=-2
    )


def _ifft_rows(x):
    return torch.fft.fftshift(
        torch.fft.ifft(torch.fft.ifftshift(x, dim=-2), dim=-2, norm="ortho"), dim=-2
    )


class FastMRIKnee:
    """Slices of the fastMRI multi-coil knee validation set.

    ``root`` contains ``multicoil_val/<volume>.h5`` (original fastMRI files) and
    ``multicoil_val_maps/<volume>.h5`` (coil maps, dataset ``s_maps`` with shape
    ``(slices, coils, H, W)``).
    """

    def __init__(self, root, annotation_dir=None, split="val"):
        self.data_dir = Path(root) / f"multicoil_{split}"
        self.maps_dir = Path(root) / f"multicoil_{split}_maps"
        self.annotation_dir = Path(annotation_dir) if annotation_dir else None
        if self.annotation_dir and not self.annotation_dir.is_dir():
            raise FileNotFoundError(
                f"'{annotation_dir}' does not exist. Run `python -m sdr.annotations` first."
            )

    def annotated_slices(self, volume: str) -> List[int]:
        files = self.annotation_dir.glob(f"{volume}_*.txt")
        return sorted(int(f.stem.rsplit("_", 1)[1]) for f in files)

    def load(self, volume: str, slice_idx: int) -> Sample:
        """Load one slice, scaled by the 99th percentile of its magnitude."""
        import h5py

        with h5py.File(self.data_dir / f"{volume}.h5", "r") as f:
            kspace = torch.from_numpy(f["kspace"][slice_idx]).to(torch.complex128)
        with h5py.File(self.maps_dir / f"{volume}.h5", "r") as f:
            maps = torch.from_numpy(f["s_maps"][slice_idx])

        image = (ifft2c(kspace) * maps.conj()).sum(0)
        image = _center_crop(image, IMAGE_SIZE, IMAGE_SIZE)
        scale = torch.quantile(image.abs(), 0.99)

        sample = Sample(
            name=f"{volume}_{slice_idx:03d}",
            maps=_resize_maps(maps),
            image=(image / scale).to(torch.complex64),
            scale=float(scale),
        )
        if self.annotation_dir:
            path = self.annotation_dir / f"{sample.name}.txt"
            if path.exists():
                rows = torch.from_numpy(np.loadtxt(path, ndmin=2))
                sample.labels, sample.boxes = rows[:, 0].long(), rows[:, 1:]
        return sample
