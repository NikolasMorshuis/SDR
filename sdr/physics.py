"""Multi-coil MRI forward model and conjugate gradient solver.

Shapes: images are complex ``(1, 1, H, W)``, coil maps and k-space are complex
``(1, coils, H, W)``, and masks broadcast to k-space (1 = sampled).

Adapted from DDIP3D (https://github.com/hyungjin-chung/DDIP3D) and
fastMRI (https://github.com/facebookresearch/fastMRI, MIT licence).
"""
import torch


def fft2c(x: torch.Tensor) -> torch.Tensor:
    """Centred, orthonormal 2D FFT over the last two dimensions."""
    x = torch.fft.ifftshift(x, dim=(-2, -1))
    x = torch.fft.fft2(x, dim=(-2, -1), norm="ortho")
    return torch.fft.fftshift(x, dim=(-2, -1))


def ifft2c(x: torch.Tensor) -> torch.Tensor:
    """Centred, orthonormal 2D inverse FFT over the last two dimensions."""
    x = torch.fft.ifftshift(x, dim=(-2, -1))
    x = torch.fft.ifft2(x, dim=(-2, -1), norm="ortho")
    return torch.fft.fftshift(x, dim=(-2, -1))


class MulticoilMRI:
    """SENSE forward operator ``A(x) = mask * FFT(maps * x)`` and its adjoint."""

    def __init__(self, maps: torch.Tensor, mask: torch.Tensor):
        self.maps = maps
        self.mask = mask

    def forward(self, x: torch.Tensor, use_mask: bool = True) -> torch.Tensor:
        kspace = fft2c(self.maps * x)
        return kspace * self.mask if use_mask else kspace

    def adjoint(self, y: torch.Tensor, use_mask: bool = True) -> torch.Tensor:
        if use_mask:
            y = y * self.mask
        return torch.sum(torch.conj(self.maps) * ifft2c(y), dim=1, keepdim=True)

    def replace_measured(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Overwrite the sampled k-space of ``x`` with the measurements ``y``."""
        kspace = torch.where(self.mask.bool(), y, self.forward(x, use_mask=False))
        return self.adjoint(kspace, use_mask=False)


def _dot(a, b):
    # Not torch.sum(a * b): SDR amplifies rounding differences, and matmul keeps
    # the results bit-identical to the original code.
    return torch.matmul(a.reshape(1, -1), b.reshape(1, -1).T)


def conjugate_gradient(operator, b, x, n_iter: int = 5, eps: float = 1e-5):
    """Run ``n_iter`` CG steps on ``operator(x) = b``, starting from ``x``.

    As in the paper's code, the inner products are *not* conjugated.
    """
    r = b - operator(x)
    if r.norm() < eps:  # already solved; the first step would divide 0 by 0
        return x
    p = r
    rs_old = _dot(r, r)
    for _ in range(n_iter):
        Ap = operator(p)
        alpha = rs_old / _dot(p, Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = _dot(r, r)
        if torch.abs(torch.sqrt(rs_new)) < eps:
            break
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new
    return x
