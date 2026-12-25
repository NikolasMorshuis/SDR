import numpy as np
import pytest
import torch

from sdr.annotations import convert_annotations
from sdr.boxes import perturb_boxes, xywh_to_xyxy
from sdr.data import ACCELERATIONS, FastMRIKnee, Sample, check_sample, class_names, load_mask, patient_split


@pytest.mark.parametrize("acceleration", ACCELERATIONS)
def test_mask_matches_acceleration(acceleration):
    for volume in patient_split("test"):
        assert load_mask(volume, acceleration).sum() == 320 // acceleration


def test_mask_errors():
    volume = patient_split("test")[0]
    for bad in (0, 3, 26):
        with pytest.raises(ValueError):
            load_mask(volume, bad)
    with pytest.raises(KeyError):
        load_mask("unknown", 4)


def test_boxes():
    boxes = torch.tensor([[0.5, 0.4, 0.2, 0.1]], dtype=torch.float64)
    torch.testing.assert_close(xywh_to_xyxy(boxes), torch.tensor([[0.4, 0.35, 0.6, 0.45]], dtype=torch.float64))
    before = boxes.clone()
    changed = perturb_boxes(boxes)
    assert torch.equal(boxes, before)  # the input is not modified
    assert ((changed[:, 2:] / boxes[:, 2:] >= 0.75) & (changed[:, 2:] / boxes[:, 2:] <= 1.25)).all()


def test_annotations(tmp_path):
    csv = tmp_path / "a.csv"
    csv.write_text(
        "file,slice,study_level,x,y,width,height,label\n"
        "f1,3,No,16,32,32,64,common\nf1,4,No,0,0,32,32,common\n"
        "f1,3,No,0,0,320,320,rare\nf2,1,Yes,,,,,common\nf2,2,No,1,1,1,1,artifact\n"
    )
    assert convert_annotations(csv, tmp_path / "out") == 2
    lines = (tmp_path / "out/f1_003.txt").read_text().splitlines()
    assert lines[0] == "0 0.1 0.2 0.1 0.2"
    assert lines[1].startswith("1 0.5 0.5")


def test_class_names():
    assert len(class_names()) == 22
    assert class_names()[0] == "Meniscus Tear"


def test_sample_roundtrip(tmp_path):
    maps = torch.ones(1, 8, 8, dtype=torch.complex64)
    image = torch.randn(8, 8, dtype=torch.complex64)
    sample = Sample("s", maps, image=image, scale=2.0).undersample(torch.ones(8))
    sample.save(tmp_path / "s.npz")
    loaded = Sample.load(tmp_path / "s.npz")
    assert loaded.name == "s" and loaded.scale == 2.0 and loaded.boxes is None
    assert torch.equal(loaded.kspace, sample.kspace)


def test_noise_reaches_the_measurement():
    sample = Sample("s", torch.ones(1, 8, 8, dtype=torch.complex64), image=torch.zeros(8, 8))
    assert sample.undersample(torch.ones(8), sigma=1.0).kspace.abs().sum() > 0


def test_fastmri_loader(tmp_path):
    h5py = pytest.importorskip("h5py")
    rng = np.random.default_rng(0)
    for folder, key in (("multicoil_val", "kspace"), ("multicoil_val_maps", "s_maps")):
        (tmp_path / folder).mkdir()
        x = (rng.normal(size=(2, 2, 640, 356)) + 1j * rng.normal(size=(2, 2, 640, 356))).astype(np.complex64)
        with h5py.File(tmp_path / folder / "v.h5", "w") as f:
            f[key] = x
    sample = FastMRIKnee(tmp_path).load("v", 1)
    assert sample.image.shape == (320, 320) and sample.maps.shape == (2, 320, 320)
    torch.testing.assert_close(sample.maps.abs().pow(2).sum(0), torch.ones(320, 320))
    torch.testing.assert_close(torch.quantile(sample.image.abs(), 0.99), torch.tensor(1.0))


def test_check_sample():
    def make(**changes):
        image = torch.ones(8, 8, dtype=torch.complex64)
        sample = Sample("s", torch.ones(1, 8, 8, dtype=torch.complex64), init_recon=image, image=image)
        sample.undersample(torch.ones(8))
        for key, value in changes.items():
            setattr(sample, key, value)
        return sample

    good = make()
    check_sample(good)
    bad = [
        dict(init_recon=None),
        dict(maps=2 * good.maps),
        dict(kspace=1000 * good.kspace),
        dict(init_recon=1000 * good.init_recon),
        dict(mask=torch.full((8,), 0.5)),
        dict(kspace=good.kspace * float("nan")),
    ]
    for changes in bad:
        with pytest.raises(ValueError):
            check_sample(make(**changes))
