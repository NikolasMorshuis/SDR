"""Hugging Face Space for SDR. Runs on ZeroGPU, or locally on any device."""
try:
    import spaces  # must be imported before torch
except ImportError:
    spaces = None

from dataclasses import replace

import gradio as gr
import torch

from sdr import SDRConfig, generate_diverse_reconstructions
from sdr.detector import Detector
from sdr.hub import load_example
from sdr.visualize import plot_result

DEVICE = "cuda" if spaces or torch.cuda.is_available() else "cpu"
DETECTORS = {name: Detector.from_pretrained(name, device=DEVICE) for name in ("imagenet", "fastmri")}
EXAMPLE = load_example()

INTRO = """
# Semantically Diverse Reconstructions (SDR)

Accelerated MRI measures only part of the data, so many images fit the same measurement.
SDR starts from one reconstruction and searches for others that fit equally well but look
different to a pathology detector. A finding that changes between them is not settled by
the measurement.

[Paper](https://arxiv.org/abs/2507.00670) · [Code](https://github.com/NikolasMorshuis/SDR)

**Research demo, not for diagnosis or any clinical use.**

**The example is artificial.** It is a drawn knee with a subtle cartilage defect, not
patient data. It shows that the measurement cannot settle whether there is a defect: a variant
may show one even where none exists. For results on real data, see the paper.
To run SDR on your own data, see the notebook `03_use_your_own_data` in the code repository.
"""


def _run(regions, backbone, epsilon, steps, seed):
    sample = EXAMPLE
    boxes = sample.boxes if regions == "Annotated" else None
    config = SDRConfig(epsilon=epsilon, steps=int(steps), seed=int(seed))
    return generate_diverse_reconstructions(
        sample.init_recon, sample.kspace, sample.maps, sample.mask,
        DETECTORS[backbone], boxes=boxes, config=config,
    )


if spaces:
    _run = spaces.GPU(duration=60)(_run)


def draw(shown, show_boxes, min_certainty):
    return plot_result(*shown, min_score=min_certainty / 100, show_boxes=show_boxes) if shown else None


def run(regions, backbone, epsilon, steps, seed, show_boxes, min_certainty):
    result = _run(regions, backbone, epsilon, steps, seed)
    note = f"Feature distance: {result.distances[0]:.1f} at the start, {result.distances[-1]:.1f} at the end."
    # Keep only what the plot needs, so that it can be redrawn without running SDR again
    shown = result, replace(EXAMPLE, maps=None, kspace=None, mask=None, init_recon=None)
    return shown, draw(shown, show_boxes, min_certainty), note


with gr.Blocks(title="SDR") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column(scale=1):
            regions = gr.Radio(["Annotated", "Proposed by the detector"], value="Annotated",
                               label="Regions of interest")
            seed = gr.Slider(0, 100, value=0, step=1, label="Seed", info="Each seed gives different variants")
            epsilon = gr.Slider(0.5, 6, value=3, step=0.5, label="Maximum perturbation",
                                info="Large values can create unrealistic structures")
            with gr.Accordion("More settings", open=False):
                backbone = gr.Radio(list(DETECTORS), value="imagenet", label="Robust backbone")
                steps = gr.Slider(4, 20, value=10, step=1, label="Steps")
            button = gr.Button("Run SDR", variant="primary")
        with gr.Column(scale=3):
            with gr.Row():
                show_boxes = gr.Checkbox(value=True, label="Show boxes",
                                         info="Turn off to see the image under the boxes and labels")
                min_certainty = gr.Slider(5, 95, value=20, step=5, label="Minimum certainty (%)",
                                          info="Hides detections the detector is less sure about")
            plot = gr.Plot(label="Result")
            note = gr.Markdown()
    shown = gr.State()
    view = [shown, show_boxes, min_certainty]
    # The second step applies view changes made during the run
    button.click(
        run, [regions, backbone, epsilon, steps, seed, show_boxes, min_certainty], [shown, plot, note]
    ).success(draw, view, plot)
    gr.on([show_boxes.change, min_certainty.change], draw, view, plot, trigger_mode="always_last")

if __name__ == "__main__":
    demo.launch()
