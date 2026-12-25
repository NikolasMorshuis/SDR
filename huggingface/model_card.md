---
license: cc-by-nc-4.0
library_name: pytorch
pipeline_tag: object-detection
tags: [mri, medical-imaging, fastmri, vitdet, image-reconstruction]
---

# SDR detector for fastMRI knee images

ViTDet (ViT-B) pathology detectors used by **Semantically Diverse Reconstructions (SDR)**, from the MICCAI 2025 paper [Mind the Detail](https://arxiv.org/abs/2507.00670). SDR uses their features to find MRI reconstructions that fit the same measurement but differ in clinically relevant content.

| File | Content |
|---|---|
| `vitdet_clean.safetensors` | full detector, trained on fastMRI+ knee annotations |
| `vitdet_robust_ft_in.safetensors` | adversarially robust backbone, fine-tuned on ImageNet (default) |
| `vitdet_robust_ft_fastmri.safetensors` | adversarially robust backbone, fine-tuned on fastMRI+ |

The robust files contain only the backbone and are loaded on top of `vitdet_clean`.

## Usage

Install the [code](https://github.com/NikolasMorshuis/SDR), then:

```python
from sdr.detector import Detector

detector = Detector.from_pretrained("imagenet", repo_id="REPO_ID")
```

The input is a 320 x 320 magnitude image, scaled so that its 99th percentile is about 1. The model predicts boxes for the 22 fastMRI+ knee classes, listed in `sdr/assets/label_map.yaml`.

## Limitations

- **Not for clinical use.** The models are research tools and were not validated for diagnosis.
- They were trained on fastMRI knee images only. Other anatomies, scanners or contrasts are untested.
- Many classes are rare in the training data, so detection quality differs strongly between them.
- SDR variants show what the measurement does not rule out. They are not evidence that a pathology is present.

## Licence

The weights are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), for non-commercial use with attribution. The code has its own licence.

## Citation

See the [code repository](https://github.com/NikolasMorshuis/SDR#citation).
