"""Build the force-label manifests for the selected train and validation CSVs."""

import argparse
import json
import re
from os.path import relpath
from pathlib import Path


LABELS = ("irregular", "minimal", "slight", "uniform")
TRAIN_LABELS = {
    "irregular_deformation": 0, "minimal_deformation": 1,
    "slightly_deformation": 2, "slight_deformation": 2, "uniform_deformation": 3,
}
MINIMAL_OBJECTS = {
    "aluminum cube", "rigid", "full_cola_can",
    "fake_banana", "real_banana", "fake_cucumber", "real_cucumber",
    "fake_eggplant", "real_eggplant", "fake_garlic", "real_garlic",
    "fake_green_paprika", "real_green_paprika", "fake_paprika",
    "fake_red_paprika", "real_red_paprika", "fake_green_bell_pepper",
    "real_green_bell_pepper", "fake_red_bell_pepper", "real_red_bell_pepper",
    "fake_lemon", "real_lemon", "fake_potato", "real_potato",
    "fake_tomato", "real_tomato",
}


def label_from_name(name, training):
    key = re.sub(r"_\d+$", "", Path(name).stem)
    # Training files are named by deformation grade. Validation uses object and state names.
    if training:
        if key not in TRAIN_LABELS:
            raise ValueError(f"Unknown training label: {name}")
        return TRAIN_LABELS[key]
    if key in ("empty_cola_can", "empty_water_bottle"):
        return 0
    if key == "full_water_bottle":
        return 2
    if key in ("soft", "uniform_deformation"):
        return 3
    if key in MINIMAL_OBJECTS:
        return 1
    raise ValueError(f"Unknown evaluation label: {name}; add an explicit mapping.")


def main():
    processed = Path(__file__).resolve().parent / "processed"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=processed)
    parser.add_argument("--output", type=Path, default=processed)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        manifest = args.output / f"{split}.jsonl"
        with manifest.open("w", encoding="utf-8") as file:
            for path in sorted((args.source / split).glob("*.csv")):
                label = label_from_name(path.name, training=split == "train")
                with path.open(encoding="utf-8-sig") as sequence:
                    next(sequence)
                    num_points = sum(1 for line in sequence if line.strip())
                row = {
                    "path": Path(relpath(path, manifest.parent)).as_posix(),
                    "label": label,
                    "label_name": LABELS[label],
                    "num_points": num_points,
                }
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {manifest}")


if __name__ == "__main__":
    main()
