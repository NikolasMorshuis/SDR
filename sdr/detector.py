"""ViTDet pathology detector used as the semantic feature extractor."""
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from .hub import MODEL_REPO

IMAGE_SIZE = 640  # detector input size
BACKBONES = {
    "imagenet": "vitdet_robust_ft_in",
    "fastmri": "vitdet_robust_ft_fastmri",
    "none": None,
}
BASE = "vitdet_clean"


def _load_weights(name: str, model_dir, repo_id: Optional[str]) -> dict:
    from safetensors.torch import load_file

    path = Path(model_dir) / f"{name}.safetensors"
    if not path.exists():
        if not repo_id:
            raise FileNotFoundError(
                f"'{path}' does not exist. Download the models as described in the README; "
                "convert .pth/.pt files with scripts/convert_checkpoints.py."
            )
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id, f"{name}.safetensors")
    return load_file(str(path))


def build_model():
    """Create the ViTDet architecture with random weights."""
    from detectron2 import model_zoo
    from detectron2.config import instantiate

    return instantiate(model_zoo.get_config("common/models/mask_rcnn_vitdet_mri_knee.py").model)


class Detector:
    """Wraps the detector with the four operations that SDR needs."""

    def __init__(self, model, device="cpu"):
        self.device = str(device)
        self.model = model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @classmethod
    def from_pretrained(cls, backbone="imagenet", model_dir="models", repo_id=MODEL_REPO, device="cpu"):
        """Load the detector.

        Args:
            backbone: ``imagenet`` or ``fastmri`` for the adversarially robust
                backbones (names as in the paper's code), ``none`` for the
                standard, non-robust one.
            repo_id: Hugging Face repo to use if the files are not in ``model_dir``.
        """
        if backbone not in BACKBONES:
            raise ValueError(f"backbone must be one of {list(BACKBONES)}, got '{backbone}'")
        model = build_model()
        _load(model, _load_weights(BASE, model_dir, repo_id))
        if BACKBONES[backbone]:
            _load(model.backbone, _load_weights(BACKBONES[backbone], model_dir, repo_id))
        return cls(model, device)

    def encode(self, x: torch.Tensor):
        """Compute backbone features of a complex ``(1, 1, H, W)`` image."""
        self._hw = x.shape[-2:]
        # The detector was trained on vertically flipped magnitude images
        image = torch.clamp(x.abs().flip(-2), 0, 1) * 255
        image = F.interpolate(
            image.repeat(1, 3, 1, 1), size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear"
        )
        image = torch.clamp(image[0], 0, 255)
        inputs = [{"image": image, "height": self._hw[0], "width": self._hw[1]}]
        images = self.model.preprocess_image(inputs)
        return inputs, images, self.model.backbone(images.tensor)

    def roi_features(self, state, boxes: torch.Tensor) -> torch.Tensor:
        """Pooled features ``(N, D)`` for normalised xyxy boxes."""
        from detectron2.structures import Boxes

        heads = self.model.roi_heads
        features = [state[2][name] for name in heads.box_in_features]
        return heads.box_pooler(features, [Boxes(boxes * IMAGE_SIZE)]).flatten(1)

    def propose(self, state, max_proposals=750, iou_threshold=0.05) -> torch.Tensor:
        """Non-overlapping region proposals as normalised xyxy boxes."""
        from torchvision.ops import nms

        _, images, features = state
        proposals, _ = self.model.proposal_generator(images, features, None)
        # Proposals are sorted by objectness; equal scores would lose this order
        boxes = proposals[0].proposal_boxes.tensor[:max_proposals]
        scores = proposals[0].objectness_logits[:max_proposals]
        return boxes[nms(boxes, scores, iou_threshold)] / IMAGE_SIZE

    def detect(self, state):
        """Final detections as detectron2 ``Instances`` in image coordinates."""
        inputs, images, features = state
        proposals, _ = self.model.proposal_generator(images, features, None)
        results, _ = self.model.roi_heads(images, features, proposals, None)
        output = self.model._postprocess(results, inputs, images.image_sizes)
        return output[0]["instances"].to("cpu")


def _load(module, state):
    missing, unexpected = module.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}")
