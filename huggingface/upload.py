"""Upload the models, the example slice or the Space. Repos are created as private.

    hf auth login
    python huggingface/upload.py models --repo USER/NAME
    python huggingface/upload.py sample --repo USER/NAME --nyu-permission-confirmed
    python huggingface/upload.py space  --repo USER/NAME --model-repo ... --sample-repo ... --nyu-permission-confirmed
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ["vitdet_clean", "vitdet_robust_ft_in", "vitdet_robust_ft_fastmri", "faster_rcnn_r101_eval"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["models", "sample", "space"])
    p.add_argument("--repo", required=True)
    p.add_argument("--model-repo", help="for the Space")
    p.add_argument("--sample-repo", help="for the Space")
    p.add_argument("--nyu-permission-confirmed", action="store_true",
                   help="you have NYU's permission to share this fastMRI slice and images of it")
    args = p.parse_args()

    if args.what != "models" and not args.nyu_permission_confirmed:
        p.error("this publishes fastMRI data; it needs --nyu-permission-confirmed")
    if args.what == "space" and not (args.model_repo and args.sample_repo):
        p.error("the Space needs --model-repo and --sample-repo")

    if args.what == "models":
        card = (ROOT / "huggingface/model_card.md").read_text().replace("REPO_ID", args.repo)
        if "TODO" in card:
            p.error("choose a licence in huggingface/model_card.md first")
        files = [ROOT / f"models/{name}.safetensors" for name in WEIGHTS]
    elif args.what == "sample":
        card = (ROOT / "huggingface/dataset_card.md").read_text()
        files = [ROOT / "sample_data/file1000277_018_acc12.npz"]
    else:
        card = (ROOT / "space/README.md").read_text()
        files = [ROOT / "space/app.py", ROOT / "space/requirements.txt"]
    for f in files:
        if not f.exists():
            p.error(f"{f} does not exist")

    api = HfApi()
    kind = {"models": "model", "sample": "dataset", "space": "space"}[args.what]
    extra = {"space_sdk": "gradio"} if kind == "space" else {}
    api.create_repo(args.repo, repo_type=kind, private=True, exist_ok=True, **extra)
    if kind == "space":
        api.add_space_variable(args.repo, "SDR_MODEL_REPO", args.model_repo)
        api.add_space_variable(args.repo, "SDR_SAMPLE_REPO", args.sample_repo)
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=args.repo, repo_type=kind)
    for f in files:
        api.upload_file(path_or_fileobj=f, path_in_repo=f.name, repo_id=args.repo, repo_type=kind)
        print(f"Uploaded {f.name}")
    print("Done. Check the repo, then make it public in its settings.")


if __name__ == "__main__":
    main()
