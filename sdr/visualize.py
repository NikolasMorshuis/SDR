"""Plot reconstructions, detections and differences.

Images are flipped vertically for display, matching the fastMRI+ annotations.
"""
import numpy as np
import torch

from .boxes import xywh_to_xyxy
from .data import class_names


def to_display(x: torch.Tensor) -> np.ndarray:
    """Magnitude image in [0, 1] in display orientation."""
    return x.detach().cpu().abs().flip(-2).clamp(0, 1).numpy()


def draw_boxes(ax, boxes, labels=None, scores=None, color="tab:red"):
    """Draw xyxy pixel boxes on an axis that already shows an image."""
    from matplotlib.patches import Rectangle

    names = class_names()
    height, width = ax.images[0].get_array().shape[:2]
    for i, (x0, y0, x1, y1) in enumerate(np.asarray(boxes)):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color=color, lw=1.5))
        text = names[int(labels[i])].strip() if labels is not None else ""
        if scores is not None:
            text += f" {float(scores[i]):.0%}"
        if not text:
            continue
        # Alternate above and below the box, since detections often overlap
        offset = 4 + 13 * (i // 2)
        y, va = (y0 - offset, "bottom") if i % 2 == 0 else (y1 + offset, "top")
        y = min(max(y, 14), height - 14)
        x, ha = (x0, "left") if x0 < width / 2 else (x1, "right")
        # in_layout=False: the images must not move when boxes are hidden
        ax.text(x, y, text, color="white", fontsize=7, va=va, ha=ha, in_layout=False,
                bbox=dict(facecolor=color, alpha=0.7, pad=1, lw=0))


def _detections(ax, instances, min_score):
    keep = instances.scores >= min_score
    draw_boxes(ax, instances.pred_boxes.tensor[keep], instances.pred_classes[keep],
               instances.scores[keep])


def plot_result(result, sample=None, min_score=0.2, show_boxes=True):
    """Compare all reconstructions. Returns a matplotlib figure.

    Top row: images with detections (annotations for the reference). Bottom row:
    zero-filled image and absolute differences to the initial reconstruction.
    Detections with a score below ``min_score`` are hidden (the detector itself drops
    those below 0.05). With ``show_boxes=False`` the images are shown without boxes and labels.
    """
    from matplotlib.figure import Figure

    n = len(result.variants)
    fig = Figure(figsize=(4 * (n + 2), 8.4), layout="constrained")
    ax = fig.subplots(2, n + 2)
    for a in ax.flat:
        a.axis("off")

    def show(a, image, title, **kwargs):
        a.imshow(image, **{"cmap": "gray", "vmin": 0, "vmax": 1, **kwargs})
        a.set_title(title)

    show(ax[1, 0], to_display(result.zero_filled), "Zero-filled")
    if sample is not None and sample.image is not None:
        show(ax[0, 0], to_display(sample.image), "Fully sampled + annotations" if show_boxes else "Fully sampled")
        if show_boxes and sample.boxes is not None:
            size = sample.image.shape[-1]
            draw_boxes(ax[0, 0], xywh_to_xyxy(sample.boxes) * size, sample.labels, color="tab:green")

    show(ax[0, 1], to_display(result.original), "Initial reconstruction")
    if show_boxes:
        _detections(ax[0, 1], result.original_detections, min_score)

    original = to_display(result.original)
    diffs = [np.abs(to_display(v) - original) for v in result.variants]
    vmax = max(d.max() for d in diffs) or 1
    for i, variant in enumerate(result.variants):
        show(ax[0, i + 2], to_display(variant), f"SDR variant {i + 1}")
        if show_boxes:
            _detections(ax[0, i + 2], result.variant_detections[i], min_score)
        show(ax[1, i + 2], diffs[i], f"|Variant {i + 1} - initial|", cmap="magma", vmax=vmax)
    return fig
