"""Hugging Face Space for SDR. Runs on ZeroGPU, or locally on any device."""
try:
    import spaces  # must be imported before torch
except ImportError:
    spaces = None

import gradio as gr
import torch

from sdr import SDRConfig, generate_diverse_reconstructions
from sdr.data import Sample, check_sample
from sdr.detector import Detector
from sdr.hub import load_example
from sdr.visualize import plot_result

DEVICE = "cuda" if spaces or torch.cuda.is_available() else "cpu"
MAX_COILS = 32
DETECTORS = {name: Detector.from_pretrained(name, device=DEVICE) for name in ("imagenet", "fastmri")}
EXAMPLE = load_example()

INTRO = """
# Semantically Diverse Reconstructions (SDR)

Accelerated MRI measures only part of the data, so many images fit the same measurement.
SDR starts from one reconstruction and searches for others that fit equally well but look
different to a pathology detector. A finding that changes between them is not settled by
the measurement.

[Paper](https://arxiv.org/abs/2507.00670) · [Code](https://github.com/NikolasMorshuis/SDR)

**Research demo, not for diagnosis or any clinical use.** Do not upload data that could
identify a patient.
"""
FORMAT = """
An `.npz` file for one 320 x 320 slice with the arrays `kspace` and `maps`
(complex, coils x 320 x 320), `mask` (320 or 320 x 320) and `init_recon` (complex, 320 x 320).
Optional: `image` (fully sampled) and `boxes` (N x 4). The notebook `03_use_your_own_data`
in the code repository shows how to create it.
"""


def _run(sample, regions, backbone, epsilon, steps, seed):
    boxes = sample.boxes if regions == "Annotated" else None
    config = SDRConfig(epsilon=epsilon, steps=int(steps), seed=int(seed))
    return generate_diverse_reconstructions(
        sample.init_recon, sample.kspace, sample.maps, sample.mask,
        DETECTORS[backbone], boxes=boxes, config=config,
    )


if spaces:
    _run = spaces.GPU(duration=60)(_run)


def run(file, regions, backbone, epsilon, steps, seed):
    sample = EXAMPLE
    if file is not None:
        try:
            sample = Sample.load(file)
            check_sample(sample)
        except Exception as e:
            raise gr.Error(f"Cannot use this file: {e}")
        if sample.init_recon.shape != (320, 320) or sample.maps.shape[0] > MAX_COILS:
            raise gr.Error(f"The demo accepts 320 x 320 slices with at most {MAX_COILS} coils.")
    note = ""
    if regions == "Annotated" and (sample.boxes is None or len(sample.boxes) == 0):
        note = "The file has no annotated boxes, so the detector proposed the regions. "
        regions = "Proposed by the detector"
    result = _run(sample, regions, backbone, epsilon, steps, seed)
    note += f"Feature distance: {result.distances[0]:.1f} at the start, {result.distances[-1]:.1f} at the end."
    return plot_result(result, sample), note


with gr.Blocks(title="SDR") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column(scale=1):
            file = gr.File(label="Your slice (.npz). Leave empty for the example.", file_types=[".npz"])
            with gr.Accordion("File format", open=False):
                gr.Markdown(FORMAT)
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
            plot = gr.Plot(label="Result")
            note = gr.Markdown()
    button.click(run, [file, regions, backbone, epsilon, steps, seed], [plot, note])

if __name__ == "__main__":
    demo.launch(max_file_size="100mb")
