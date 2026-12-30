# Semantically Diverse Reconstructions (SDR)

[![Paper](https://img.shields.io/badge/MICCAI%202025-Paper-1f6feb)](https://papers.miccai.org/miccai-2025/0567-Paper1731.html)
[![arXiv](https://img.shields.io/badge/arXiv-2507.00670-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2507.00670)
[![Live demo](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Demo-ffc107)](https://huggingface.co/spaces/FlyingDutchman123/sdr-demo)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-ffc107)](https://huggingface.co/FlyingDutchman123/sdr-vitdet-fastmri-knee)

Official code for the MICCAI 2025 paper **"Mind the Detail: Uncovering Clinically Relevant Image Details in Accelerated MRI with Semantically Diverse Reconstructions"** ([proceedings](https://doi.org/10.1007/978-3-032-04937-7_34), [open access](https://papers.miccai.org/miccai-2025/0567-Paper1731.html), [arXiv](https://arxiv.org/abs/2507.00670)).

**[Try the live demo](https://huggingface.co/spaces/FlyingDutchman123/sdr-demo)** in your browser, without installing anything. It runs SDR on an artificial knee slice.

![Teaser figure](figs/teaser_fig.png)

Accelerated MRI measures only part of k-space, so many images fit the same measurement. A reconstruction method returns one of them and can miss a small pathology. SDR takes an existing reconstruction and searches for others that fit the measurement equally well but look different to a pathology detector.

**This is research code. It is not intended for clinical use.**

## Quickstart

You need Python 3.10 or newer. A GPU is recommended, but not required: one slice took about 25 seconds on an Apple M5 Pro CPU.

```bash
git clone --recursive https://github.com/NikolasMorshuis/SDR
cd SDR
python -m venv .venv && source .venv/bin/activate
pip install -e ".[notebooks]"
```

Then open [notebooks/01_quickstart.ipynb](notebooks/01_quickstart.ipynb). It needs no data. The [models](https://huggingface.co/FlyingDutchman123/sdr-vitdet-fastmri-knee) (about 800 MB) are downloaded from Hugging Face on first use.

To run the same example from the command line:

```bash
python -c "from sdr.hub import load_example; load_example()"   # create the example slice
python demo.py --sample sample_data/synthetic_knee.npz
```

This writes a figure and the reconstructions to `results/`.

fastMRI data may not be redistributed, so this repository does not include any. To run SDR on real data, get access to fastMRI and follow [Use the fastMRI dataset](#use-the-fastmri-dataset).

## Notebooks

The notebooks use an artificial knee slice without patient data. It is created on first use by `sdr/synthetic.py`. It illustrates the method; for results on real data, see the paper.

| Notebook | Content |
|---|---|
| [01_quickstart](notebooks/01_quickstart.ipynb) | Run SDR on one slice and compare the results |
| [02_how_sdr_works](notebooks/02_how_sdr_works.ipynb) | The algorithm step by step, and its main parameters |
| [03_use_your_own_data](notebooks/03_use_your_own_data.ipynb) | Input format, conventions, and running without annotations |

## Use it in Python

```python
from sdr import SDRConfig, generate_diverse_reconstructions
from sdr.detector import Detector

detector = Detector.from_pretrained("imagenet", device="cuda")
result = generate_diverse_reconstructions(
    init_recon,  # complex (H, W)
    kspace,      # complex (coils, H, W), undersampled
    maps,        # complex (coils, H, W), sum(|maps|^2) = 1
    mask,        # (W,) or (H, W), 1 = sampled
    detector,
    boxes=None,  # None: the detector proposes the regions of interest
    config=SDRConfig(seed=0),
)
result.variants  # list of complex (H, W) reconstructions
```

The FFT is centred and orthonormal, and intensities are scaled so that the 99th percentile of the image magnitude is about 1. `sdr.data.check_sample` tells you if a convention does not match.

### Parameters (`SDRConfig`)

| Name | Default | Meaning |
|---|---|---|
| `n_recons` | 3 | number of reconstructions, including the initial one |
| `epsilon` | 3.0 | maximum L2 norm of each perturbation |
| `lr` | 0.02 | Adam step size |
| `steps` | 10 | optimisation length; the total is `steps * (n_recons - 1) - n_recons` = 17 updates |
| `gamma` | 5.0 | data consistency weight in the conjugate gradient step |
| `cg_iters` | 5 | conjugate gradient iterations |
| `perturb_boxes` | `True` | randomly shift and rescale the given boxes |
| `seed` | 0 | random seed |

### Regions of interest

- **Annotated boxes** are the default in `demo.py`. They come from the *ground-truth* fastMRI+ annotations and are randomly shifted and rescaled. This simulates a reader who points to a suspicious region.
- **Proposed boxes** (`boxes=None` or `--use_proposed_bbox`) come from the detector and need no annotations.

### Detector backbones (`--vit_rob`)

- `imagenet` (default): ViTDet trained on fastMRI+, backbone then made adversarially robust on ImageNet
- `fastmri`: the same, but made robust on fastMRI+
- `none`: the standard, non-robust detector

## Use the fastMRI dataset

Request access to the multi-coil knee validation set from [NYU fastMRI](https://fastmri.med.nyu.edu/). You also need coil maps, for example estimated with ESPIRiT (BART or SigPy), and an initial reconstruction of each slice from any method. This repository does not include code for either. Set the paths in `config.yaml`:

```
<fastmri_data>/multicoil_val/<volume>.h5            original fastMRI files
<fastmri_data>/multicoil_val_maps/<volume>.h5       coil maps, dataset "s_maps" (slices, coils, H, W)
<initial_recons>/<method>/acc<N>/<volume>_<slice>_00.npy   complex (320, 320)
```

Then convert the fastMRI+ annotations once and run the demo:

```bash
python -m sdr.annotations
python demo.py --volume file1000277 --slice 18 --acc_factor 12 --baserec ddip
```

`--baserec` is the `<method>` folder. The results are written to `results/<method>/acc<N>/`. Without `--slice`, all annotated slices of the volume are used. Slices without an initial reconstruction are skipped. Fixed masks for the 104 test volumes are included for even acceleration factors from 2 to 24. The volumes of the validation and test splits are in `sdr/assets/`.

### Evaluation Protocol & Data Split 
To ensure efficient evaluation focused on clinically relevant regions, the metrics reported in the paper were calculated on a curated subset of the data:

- Pathology Focus: We filtered for slices containing pathology annotations (n=1005).
- Subsampling: To reduce redundancy between adjacent slices and computational load, we selected every second slice.

The final evaluation set consists of 503 slices.

## Reproducibility

The optimisation amplifies rounding errors. The same seed can give visibly different variants on other hardware or library versions, so judge several seeds rather than a single image. `scripts/compare_with_original.py` checks that this package gives bit-identical results to the originally released script on the same machine.

## Repository structure

```
sdr/            the package: method.py (algorithm), physics.py, detector.py, data.py, visualize.py,
                synthetic.py (artificial example)
notebooks/      tutorials
scripts/        checkpoint conversion, sample creation, comparison with the original code
space/          the live demo (Hugging Face Space)
tests/          fast tests, run with `pytest`
detectron2/     bundled copy of detectron2 (see its NOTICE.md)
fastmri-plus/   fastMRI+ annotations (submodule)
```

The bundled `detectron2` conflicts with a separately installed one, so use a fresh environment.

## Citation

```bibtex
@inproceedings{morshuis2025mind,
  title     = {Mind the Detail: Uncovering Clinically Relevant Image Details in Accelerated {MRI} with Semantically Diverse Reconstructions},
  author    = {Morshuis, Jan Nikolas and Schlarmann, Christian and K{\"u}stner, Thomas and Baumgartner, Christian F. and Hein, Matthias},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2025},
  pages     = {356--366},
  year      = {2026},
  publisher = {Springer Nature Switzerland},
  doi       = {10.1007/978-3-032-04937-7_34}
}
```

If you use the data or annotations, please also cite [fastMRI](https://fastmri.med.nyu.edu/) and [fastMRI+](https://github.com/microsoft/fastmri-plus).

## Acknowledgements

This project builds on [DDIP3D](https://github.com/hyungjin-chung/DDIP3D), [detectron2](https://github.com/facebookresearch/detectron2), [CSGM-MRI-Langevin](https://github.com/utcsilab/csgm-mri-langevin), [Robust CLIP](https://github.com/chs20/RobustVLM), [fastMRI](https://github.com/facebookresearch/fastMRI) and [fastMRI+](https://github.com/microsoft/fastmri-plus). Thanks to the authors for making their work available.

## Licence

The code is released under the licence in [LICENSE](LICENSE). The model weights are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The bundled detectron2 is licensed under Apache 2.0. The fastMRI data has its own data use agreement and may not be redistributed without permission.
