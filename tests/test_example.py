from types import SimpleNamespace

import torch

from sdr import hub, synthetic
from sdr.data import check_sample
from sdr.visualize import plot_result


def test_example_is_valid_and_reproducible(tmp_path, monkeypatch):
    make_sample = synthetic.make_sample
    monkeypatch.setattr(synthetic, "make_sample", lambda: make_sample(n_iter=20))
    state = torch.get_rng_state()
    first = hub.load_example(tmp_path)
    assert torch.equal(torch.get_rng_state(), state)  # the global random state is not touched
    check_sample(first)
    assert len(first.boxes) == len(first.labels) == 1
    monkeypatch.setattr(synthetic, "make_sample", None)  # now it must come from the file
    assert torch.equal(hub.load_example(tmp_path).kspace, make_sample(n_iter=1).kspace)


def test_plot_hides_uncertain_boxes():
    image = torch.rand(32, 32)
    detections = SimpleNamespace(
        scores=torch.tensor([0.9, 0.15]), pred_classes=torch.tensor([0, 1]),
        pred_boxes=SimpleNamespace(tensor=torch.tensor([[5.0, 5, 9, 9], [8.0, 8, 20, 20]])),
    )
    result = SimpleNamespace(original=image, zero_filled=image, variants=[image * 0.9],
                             original_detections=detections, variant_detections=[detections])

    def n_boxes(**kwargs):
        return sum(len(a.patches) for a in plot_result(result, **kwargs).axes)

    assert n_boxes() == 2  # default: 20 %
    assert n_boxes(min_score=0.05) == 4
    assert n_boxes(show_boxes=False) == 0
