from types import SimpleNamespace

import pytest
import torch

from sdr import SDRConfig, generate_diverse_reconstructions
from sdr.physics import fft2c


class ToyDetector:
    """Random linear features of the magnitude image."""

    device = "cpu"

    def __init__(self, size):
        self.weights = torch.randn(32, size * size, generator=torch.Generator().manual_seed(1))

    def encode(self, x):
        return x.abs().flatten()

    def roi_features(self, state, boxes):
        return (self.weights @ state).expand(len(boxes), -1)

    def propose(self, state):
        return torch.tensor([[0.2, 0.2, 0.6, 0.6]])

    def detect(self, state):
        return SimpleNamespace(scores=torch.zeros(0))


@pytest.fixture
def problem():
    torch.manual_seed(0)
    size = 32
    maps = torch.randn(4, size, size, dtype=torch.complex64)
    maps = maps / maps.abs().pow(2).sum(0).sqrt()
    image = torch.rand(size, size).to(torch.complex64)
    mask = (torch.arange(size) % 4 == 0).float()
    return dict(init_recon=image, kspace=fft2c(maps * image) * mask, maps=maps, mask=mask,
                detector=ToyDetector(size))


BOXES = torch.tensor([[0.5, 0.5, 0.2, 0.2]])


@pytest.mark.parametrize("boxes", [BOXES, None])
@pytest.mark.parametrize("n_recons", [2, 3, 4])
def test_variants_diverge(problem, boxes, n_recons):
    result = generate_diverse_reconstructions(**problem, boxes=boxes, config=SDRConfig(n_recons=n_recons))
    assert len(result.variants) == n_recons - 1
    assert all(v is not None and torch.isfinite(v.abs()).all() for v in result.variants)
    assert result.distances[-1] > result.distances[0]


def test_perturbation_is_bounded(problem):
    result = generate_diverse_reconstructions(**problem, boxes=BOXES, config=SDRConfig(epsilon=0.1))
    for v in result.variants:
        # The data consistency step is a contraction here, up to the CG accuracy
        assert (v - result.original).norm() < 0.2


def test_default_number_of_updates(problem):
    assert SDRConfig().n_updates == 17
    assert len(generate_diverse_reconstructions(**problem, boxes=BOXES).distances) == 17


def test_seed(problem):
    a, b = (generate_diverse_reconstructions(**problem, boxes=BOXES).variants[0] for _ in range(2))
    c = generate_diverse_reconstructions(**problem, boxes=BOXES, config=SDRConfig(seed=1)).variants[0]
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_invalid_input(problem):
    with pytest.raises(ValueError):
        SDRConfig(n_recons=1)
    with pytest.raises(ValueError):
        SDRConfig(steps=1)
    with pytest.raises(ValueError):
        generate_diverse_reconstructions(**problem, boxes=torch.zeros(0, 4))
    problem["maps"] = problem["maps"][:2]
    with pytest.raises(ValueError):
        generate_diverse_reconstructions(**problem, boxes=BOXES)
