"""Convert fastMRI+ annotations to one YOLO text file per slice."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

IMAGE_SIZE = 320


def convert_annotations(csv_file, output_dir) -> int:
    """Write ``<volume>_<slice>.txt`` files and return their number.

    Each line is ``class x_centre y_centre width height``, normalised to [0, 1].
    Classes are numbered by frequency, matching ``sdr/assets/label_map.yaml``.
    """
    with open(csv_file, newline="") as f:
        rows = list(csv.DictReader(f))
    counts = Counter(row["label"] for row in rows)
    class_index = {label: i for i, (label, _) in enumerate(counts.most_common())}

    slices = defaultdict(list)
    for row in rows:
        if row["label"] == "artifact" or row["x"] == "":
            continue
        x, y, w, h = (int(row[k]) for k in ("x", "y", "width", "height"))
        values = ((x + w / 2) / IMAGE_SIZE, (y + h / 2) / IMAGE_SIZE, w / IMAGE_SIZE, h / IMAGE_SIZE)
        slices[f"{row['file']}_{int(row['slice']):03d}"].append(
            " ".join(map(str, (class_index[row["label"]], *values)))
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, lines in slices.items():
        (output_dir / f"{name}.txt").write_text("\n".join(lines))
    return len(slices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="fastmri-plus/Annotations/knee.csv")
    parser.add_argument("--output", default="data/labels_yolo_knee")
    args = parser.parse_args()
    n = convert_annotations(args.csv, args.output)
    print(f"Wrote annotations for {n} slices to {args.output}")


if __name__ == "__main__":
    main()
