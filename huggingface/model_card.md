---
license: cc-by-nc-4.0
library_name: pytorch
pipeline_tag: object-detection
tags: [mri, medical-imaging, fastmri, vitdet, image-reconstruction]
---

# SDR detectors for fastMRI knee images

Pathology detectors used by **Semantically Diverse Reconstructions (SDR)**, from the MICCAI 2025 paper [Mind the Detail](https://arxiv.org/abs/2507.00670). SDR uses the features of the ViTDet (ViT-B) models to find MRI reconstructions that fit the same measurement but differ in clinically relevant content.

**[Try the live demo](https://huggingface.co/spaces/FlyingDutchman123/sdr-demo)** in your browser.

| File | Content |
|---|---|
| `vitdet_clean.safetensors` | full detector, trained on fastMRI+ knee annotations |
| `vitdet_robust_ft_in.safetensors` | adversarially robust backbone, fine-tuned on ImageNet (default) |
| `vitdet_robust_ft_fastmri.safetensors` | adversarially robust backbone, fine-tuned on fastMRI+ |
| `faster_rcnn_r101_eval.safetensors` | separate Faster R-CNN (ResNet-101 FPN), used only to evaluate the reconstructions |

The robust files contain only the backbone and are loaded on top of `vitdet_clean`.

The Faster R-CNN is independent of the ViTDet models, so that SDR is not evaluated with the network that it optimises against. It was trained on fully sampled fastMRI images with fastMRI+ annotations, starting from COCO weights. It uses the detectron2 config `COCO-Detection/faster_rcnn_R_101_FPN_3x.yaml` with 22 classes. In the paper's evaluation, images were resized from 320 to 800 pixels (detectron2's default) and then to 640 pixels by its test-time augmentation wrapper, without flips; skipping the first step changes the scores. A loader and the evaluation code are not part of the `sdr` package yet.

## Usage

Install the [code](https://github.com/NikolasMorshuis/SDR), then:

```python
from sdr.detector import Detector

detector = Detector.from_pretrained("imagenet", repo_id="REPO_ID")
```

The ViTDet input is a 320 x 320 magnitude image, scaled so that its 99th percentile is about 1. All models predict boxes for the 22 fastMRI+ knee classes, listed in `sdr/assets/label_map.yaml`.

## Limitations

- **Not for clinical use.** The models are research tools and were not validated for diagnosis.
- They were trained on fastMRI knee images only. Other anatomies, scanners or contrasts are untested.
- Many classes are rare in the training data, so detection quality differs strongly between them.
- SDR variants show what the measurement does not rule out. They are not evidence that a pathology is present.

## Licence

The weights are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), for non-commercial use with attribution. The code has its own licence.

## Citation

See the [code repository](https://github.com/NikolasMorshuis/SDR#citation).
