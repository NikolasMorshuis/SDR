# Bundled copy of detectron2

This folder is a copy of [detectron2](https://github.com/facebookresearch/detectron2) 0.6 (development version from 2024), Copyright Facebook, Inc. and its affiliates, licensed under the Apache License 2.0 (see `LICENSE`).

It is bundled because SDR needs only the Python part, which works without compiling the C++ extensions.

Known changes in this repository:

- added `configs/common/models/mask_rcnn_vitdet_mri_knee.py`
- `model_zoo/model_zoo.py`: find configs without `pkg_resources`
- import from `timm.layers` instead of the deprecated `timm.models.layers`
