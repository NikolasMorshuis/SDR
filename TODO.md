# To do before the release

Goal: researchers can install the code, run SDR on their own data, evaluate the results as in the paper, and try a live demo on Hugging Face.

**(M)** = needs the maintainer. Everything else can be done by a coding agent.

## Done

- [x] Installable `sdr` package, bit-identical to the original script (tested on CPU)
- [x] Three notebooks, tests, CI file, README
- [x] Four models in a private Hugging Face repo, with model card and licence
- [x] Gradio Space written and tested locally

## 1. Evaluation code

- [ ] **(M)** Confirm whether the paper's figures come from the runs with feature noise (`tta` in the run name)
- [ ] Add this option to `SDRConfig`, off by default
- [ ] `sdr/evaluation.py`: detector, merging of detections, recall and mAP
- [ ] Reproduce the saved scores of the paper runs
- [ ] `evaluate.py`, notebook `04_evaluate_reconstructions.ipynb`, tests, README section

## 2. Publish code and models

- [ ] **(M)** Run `python scripts/compare_with_original.py --device cuda` on an NVIDIA GPU
- [ ] **(M)** Read the README and the model card
- [ ] Push `research-release`, check that CI passes, open a pull request (after the maintainer's OK)
- [ ] **(M)** Merge into `main`
- [ ] **(M)** Make the model repo public
- [ ] Set `MODEL_REPO` in `sdr/hub.py`, and replace the manual download and conversion steps in the README

The code can be published before section 1 is finished. The README then keeps listing the evaluation as not included.

## 3. Hugging Face demo

- [ ] **(M)** Get NYU's permission to share one fastMRI slice and images of it
- [ ] Upload the example slice as a private dataset, and set `SAMPLE_REPO` in `sdr/hub.py`
- [ ] **(M)** Check that the Hugging Face account can host a ZeroGPU Space
- [ ] Upload the Space as private and test it on ZeroGPU (it installs the code from `main`, so section 2 comes first)
- [ ] **(M)** Make the dataset and the Space public

If NYU says no: remove the built-in example, so that the Space only accepts uploads.

## 4. Finish

- [ ] Test the notebooks on Colab and add "Open in Colab" links
- [ ] Link the paper, code, models and demo to each other
- [ ] **(M)** Reply to the comment on Hugging Face
- [ ] Delete this file
