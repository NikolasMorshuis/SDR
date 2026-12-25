import torch

from sdr import SDRConfig, generate_diverse_reconstructions
from sdr.detector import Detector, build_model
from sdr.physics import fft2c


def test_sdr_with_real_architecture():
    """One update per variant with a randomly initialised ViTDet, in both box modes."""
    torch.manual_seed(0)
    detector = Detector(build_model())
    image = torch.rand(320, 320).to(torch.complex64)
    maps = torch.ones(1, 320, 320, dtype=torch.complex64)
    mask = (torch.arange(320) % 4 == 0).float()
    for boxes in (torch.tensor([[0.5, 0.5, 0.2, 0.2]]), None):
        result = generate_diverse_reconstructions(
            image, fft2c(maps * image) * mask, maps, mask, detector, boxes,
            SDRConfig(n_recons=2, steps=3),
        )
        assert torch.isfinite(result.variants[0].abs()).all()
        assert len(result.boxes) > 0
