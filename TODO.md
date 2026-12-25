# To do before the release

Goal: researchers can install the code, run SDR on their own data, evaluate the results as in the paper, and try a live demo on Hugging Face.

**(M)** = needs the maintainer. Everything else can be done by a coding agent.

## Done

- [x] Installable `sdr` package, bit-identical to the original script (tested on CPU)
- [x] Three notebooks, tests, CI file, README
- [x] Four models in a private Hugging Face repo, with model card and licence
- [x] Gradio Space written and tested locally

## 1. Evaluation code

- [ ] `sdr/evaluation.py`: detector, merging of detections, recall and mAP
- [ ] Reproduce the saved scores of the paper runs
- [ ] `evaluate.py`, notebook `04_evaluate_reconstructions.ipynb`, tests, README section

## 2. Publish code and models

- [ ] **(M)** Run `python scripts/compare_with_original.py --device cuda` on an NVIDIA GPU
- [ ] **(M)** Read the README and the model card
- [ ] Push `research-release`, check that CI passes, open a pull request (after the maintainer's OK)
- [x] **(M)** Merge into `main`
- [x] **(M)** Make the model repo public
- [ ] Set `MODEL_REPO` in `sdr/hub.py`, and replace the manual download and conversion steps in the README

The code can be published before section 1 is finished. The README then keeps listing the evaluation as not included.

## 3. Hugging Face demo

- [x] Artificial example slice (`sdr/synthetic.py`), so that no permission from NYU is needed
- [x] **(M)** Check that the Hugging Face account can host a ZeroGPU Space
- [x] Upload the Space as private and test it on ZeroGPU (it needs the code on `main` and the public models, so section 2 comes first)
- [ ] **(M)** Make the Space public

A real fastMRI slice may only be added after written permission from NYU (fastmri@med.nyu.edu).

## 4. Finish

- [ ] Test the notebooks on Colab and add "Open in Colab" links
- [ ] Link the paper, code, models and demo to each other
- [ ] **(M)** Reply to the comment on Hugging Face
- [ ] Delete this file
