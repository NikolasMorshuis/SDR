"""Bounding box helpers. Boxes are normalised to [0, 1] unless stated otherwise."""
import torch


def xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert (centre x, centre y, width, height) to corner coordinates."""
    centre, half = boxes[..., :2], boxes[..., 2:] / 2
    return torch.cat([centre - half, centre + half], dim=-1)


def perturb_boxes(boxes: torch.Tensor) -> torch.Tensor:
    """Randomly rescale (0.75-1.25x) and shift (up to 25 %) xywh boxes.

    SDR only needs a rough region of interest, so the paper perturbs the
    annotated boxes instead of using their exact position.
    """
    boxes = boxes.clone()
    n = boxes.shape[0]
    boxes[:, 2] *= torch.rand(n) * 0.5 + 0.75
    boxes[:, 3] *= torch.rand(n) * 0.5 + 0.75
    shift_x = torch.rand(n) * 0.25 * boxes[:, 2]
    shift_y = torch.rand(n) * 0.25 * boxes[:, 3]
    sign = torch.randint(0, 2, [n, 2]) * 2 - 1
    boxes[:, 0] += shift_x * sign[:, 0]
    boxes[:, 1] += shift_y * sign[:, 1]
    return boxes
