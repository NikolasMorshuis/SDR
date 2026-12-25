# Notes for coding agents

Code for the MICCAI 2025 paper "Mind the Detail" (SDR). See `README.md` for what it does. If `HANDOFF.local.md` exists, read it first: it holds the current task and local paths. `TODO.md` lists what is left before the release; tick items off as you finish them.

## Layout

- `sdr/method.py`: the algorithm; `physics.py`: forward model and CG; `detector.py`: ViTDet; `data.py`: samples, masks, input checks; `hub.py`: Hugging Face repo name; `synthetic.py`: artificial example slice, no patient data
- `demo.py`, `notebooks/`, `space/app.py`: thin users of the package
- `scripts/compare_with_original.py`: bit-exact check against the originally released script (commit 62e9e34)
- `detectron2/`: bundled copy, see its `NOTICE.md`; change it as little as possible

## Setup and checks

```bash
python -m venv .venv && .venv/bin/pip install -e ".[notebooks,demo,test]"
.venv/bin/python -m pytest                                          # seconds, no data or weights
.venv/bin/python scripts/compare_with_original.py --device cpu      # about 1 minute, needs data and weights
.venv/bin/python -m nbconvert --to notebook --execute notebooks/01_quickstart.ipynb --output-dir /tmp/nb
```

The comparison needs extra packages, listed in its header. Notebooks and the comparison are independent, so run them in parallel.

## Things that are easy to break

- **SDR amplifies rounding errors.** Scaling the input by 1 + 1e-7 visibly changes the result. After any change to `method.py`, `physics.py` or `detector.py`, the comparison script must report zero error, not a small one. This is why `_dot` in `physics.py` uses `matmul`, and why the inner products are not conjugated.
- With the defaults there are 17 updates (9 and 8 per variant). This is inherited from the original code and documented, not a bug to fix.
- `demo.py` uses perturbed ground-truth boxes by default; `boxes=None` uses detector proposals.
- Images are flipped vertically for the detector and for display. Boxes refer to the flipped image.
- PyTorch must stay below the version that removed `torch.jit.script`, which `fvcore` needs (2.16 fails; 2.8 and 2.11 were tested).

## Rules

- fastMRI data may not be redistributed. Never commit or upload k-space, images or notebook outputs that show it without the maintainer's confirmation that NYU agreed. Commit notebooks without outputs.
- Never commit weights. They belong in the Hugging Face model repo (CC BY-NC 4.0).
