"""The SDR algorithm.

Starting from one reconstruction, SDR looks for other reconstructions that agree
with the measured k-space but look different to a pathology detector:

1. Add a small perturbation to the initial reconstruction.
2. Project the result back onto the measurements (CG, then exact replacement of
   the sampled k-space).
3. Compute detector features inside the regions of interest.
4. Update the perturbations to push these features away from those of the other
   reconstructions, keeping the perturbation norm below ``epsilon``.
"""
from dataclasses import dataclass, field
from typing import List, Optional

import torch

from .boxes import perturb_boxes, xywh_to_xyxy
from .physics import MulticoilMRI, conjugate_gradient


@dataclass
class SDRConfig:
    """SDR hyperparameters. The defaults are those of the original demo."""

    n_recons: int = 3  # including the unperturbed one
    epsilon: float = 3.0  # maximum L2 norm of each perturbation
    lr: float = 0.02  # Adam step size
    steps: int = 10  # see ``n_updates``
    gamma: float = 5.0  # data consistency weight in CG
    cg_iters: int = 5
    perturb_boxes: bool = True  # randomly jitter the given boxes
    seed: Optional[int] = 0  # None keeps the current random state

    def __post_init__(self):
        if self.n_recons < 2:
            raise ValueError("n_recons must be at least 2")
        if self.n_updates < self.n_variants:
            raise ValueError("steps is too small: each variant needs an update")

    @property
    def n_variants(self) -> int:
        return self.n_recons - 1

    @property
    def n_updates(self) -> int:
        """Total number of updates, shared by all variants in turn.

        The original code counts the ``n_recons`` initial evaluations towards
        ``steps * n_variants``. The defaults therefore give 17 updates: 9 for
        the first variant and 8 for the second.
        """
        return self.steps * self.n_variants - self.n_recons


@dataclass
class SDRResult:
    """All images are complex CPU tensors of shape ``(H, W)``."""

    original: torch.Tensor  # data-consistent initial reconstruction
    variants: List[torch.Tensor]  # semantically diverse reconstructions
    original_detections: object  # detectron2 ``Instances``
    variant_detections: List[object]
    zero_filled: torch.Tensor
    boxes: torch.Tensor  # regions of interest, normalised xyxy
    distances: List[float] = field(default_factory=list)  # feature distance per update


def _data_consistent(x, zero_filled, y, physics, config):
    def normal_operator(z):
        return z + config.gamma * physics.adjoint(physics.forward(z))

    x = conjugate_gradient(normal_operator, x + config.gamma * zero_filled, x, config.cg_iters)
    return physics.replace_measured(x, y)


def _project(eps, max_norm):
    return eps.flatten(1).renorm(p=2, dim=0, maxnorm=max_norm).view_as(eps)


def generate_diverse_reconstructions(
    init_recon: torch.Tensor,
    kspace: torch.Tensor,
    maps: torch.Tensor,
    mask: torch.Tensor,
    detector,
    boxes: Optional[torch.Tensor] = None,
    config: Optional[SDRConfig] = None,
    device: Optional[str] = None,
    progress=None,
) -> SDRResult:
    """Generate reconstructions that fit ``kspace`` but differ semantically.

    Args:
        init_recon: complex ``(H, W)`` initial reconstruction, scaled so that the
            99th percentile of the magnitude is about 1.
        kspace: complex ``(coils, H, W)`` undersampled k-space on the same scale.
        maps: complex ``(coils, H, W)`` coil maps with ``sum(|maps|^2) = 1``.
        mask: ``(W,)`` or ``(H, W)`` sampling mask, 1 = sampled.
        detector: a :class:`sdr.detector.Detector` or an object with the same methods.
        boxes: ``(N, 4)`` regions of interest as normalised (centre x, centre y,
            width, height) in the displayed (vertically flipped) image. If
            ``None``, the detector proposes the regions.
        progress: optional callable ``progress(step, total)``.
    """
    config = config or SDRConfig()
    device = device or detector.device
    if config.seed is not None:
        torch.manual_seed(config.seed)

    H, W = init_recon.shape[-2:]
    if kspace.shape != maps.shape or kspace.shape[-2:] != (H, W):
        raise ValueError(
            f"Shapes do not match: init_recon {tuple(init_recon.shape)}, "
            f"kspace {tuple(kspace.shape)}, maps {tuple(maps.shape)}"
        )
    x0 = init_recon.reshape(1, 1, H, W).to(device, torch.complex64)
    y = kspace.unsqueeze(0).to(device, torch.complex64)
    maps = maps.unsqueeze(0).to(device, torch.complex64)
    mask = mask.expand(H, W).reshape(1, 1, H, W).to(device, torch.float32)
    physics = MulticoilMRI(maps, mask)
    y = y * mask
    zero_filled = physics.adjoint(y)

    n = config.n_recons
    eps = torch.randn((n, 1, H, W), dtype=torch.complex64, device=device)
    eps = eps / (eps.norm(dim=(-2, -1), keepdim=True) + 1e-8) * config.epsilon
    eps[0] = 0  # reconstruction 0 is the unperturbed reference

    if boxes is not None:
        if len(boxes) == 0:
            raise ValueError("boxes is empty; pass None to let the detector propose regions")
        boxes = boxes.detach().cpu()
        if config.perturb_boxes:
            boxes = perturb_boxes(boxes)
        boxes = xywh_to_xyxy(boxes).to(device, torch.float32)

    # Initial evaluation of all reconstructions
    features = []
    with torch.no_grad():
        for i in range(n):
            x = _data_consistent(x0 + eps[i : i + 1], zero_filled, y, physics, config)
            state = detector.encode(x)
            if boxes is None:
                boxes = detector.propose(state)
            features.append(detector.roi_features(state, boxes))
            if i == 0:
                original = x[0, 0].cpu()
                original_detections = detector.detect(state)

    # Update one variant at a time
    eps.requires_grad_(True)
    optimizer = torch.optim.Adam([eps], lr=config.lr)
    variants = [None] * config.n_variants
    detections = [None] * config.n_variants
    distances = []
    for step in range(config.n_updates):
        i = step % config.n_variants + 1
        x = _data_consistent(x0 + eps[i : i + 1], zero_filled, y, physics, config)
        state = detector.encode(x)
        current = detector.roi_features(state, boxes)
        distance = sum(
            torch.norm(features[j] - current, dim=1).sum() for j in range(n) if j != i
        )
        (-distance).backward()
        distances.append(distance.item())
        optimizer.step()
        optimizer.zero_grad()
        with torch.no_grad():
            eps.copy_(_project(eps, config.epsilon))
        features[i] = current.detach()

        if step >= config.n_updates - config.n_variants:
            variants[i - 1] = x.detach()[0, 0].cpu()
            with torch.no_grad():
                detections[i - 1] = detector.detect(state)
        if progress is not None:
            progress(step + 1, config.n_updates)

    return SDRResult(
        original=original,
        variants=variants,
        original_detections=original_detections,
        variant_detections=detections,
        zero_filled=zero_filled[0, 0].cpu(),
        boxes=boxes.cpu(),
        distances=distances,
    )
