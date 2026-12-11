"""Convert box annotations to the visual-prior QA format."""

import argparse
import json
import re
from os.path import relpath
from pathlib import Path


classes = [
    "banana", "beer can", "cola can", "cucumber", "eggplant", "garlic",
    "green bell pepper", "lemon", "potato", "red bell pepper",
    "soft roller", "tomato", "water bottle"
]

visual_cues = {
    "banana": "elongated curved shape, yellow appearance",

    "beer can": "cylindrical can shape, printed label appearance",
    "cola can": "cylindrical can shape, printed label appearance",

    "cucumber": "elongated cylindrical shape, green appearance",

    "eggplant": "elongated oval shape, dark purple appearance",

    "garlic": "round lobed bulb shape, pale off-white appearance",

    "green bell pepper": "irregular lobed shape, green appearance",

    "lemon": "round or oval shape, yellow appearance",

    "potato": "irregular rounded shape, brown appearance",

    "red bell pepper": "irregular lobed shape, red appearance",

    "soft roller": "cylindrical roller-like shape, uniform surface appearance",

    "tomato": "round shape, red appearance",

    "water bottle": "transparent cylindrical bottle shape"
}

new_prefix = (
    "Extract visual priors from the image, return object class, location, and visual cues. "
    "Candidate object classes: " + " ; ".join(classes)
)

# Match one detection target:
# <loc0339><loc0249><loc0768><loc0810> banana
pattern = re.compile(r"((?:<loc\d{4}>){4})\s+(.+)$")

def write_labels(input_file, output_file, image_directory):
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with input_file.open(encoding="utf-8-sig") as source, output_file.open("w", encoding="utf-8") as output:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            objects = []
            for segment in row["suffix"].strip().split(" ; "):
                match = pattern.fullmatch(segment.strip())
                if match is None:
                    raise ValueError(f"Unrecognized box label: {segment}")
                box, object_class = match.groups()
                cue = visual_cues[object_class]
                objects.append(f"class: {object_class} ; location: {box} ; visual cues: {cue}")
            # Keep all objects in one QA answer and store paths relative to its JSONL file.
            image = Path(relpath(image_directory / row["image"], output_file.parent)).as_posix()
            label = {"image": image, "prefix": new_prefix, "suffix": " | ".join(objects)}
            output.write(json.dumps(label, ensure_ascii=False) + "\n")


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=directory / "raw")
    parser.add_argument("--images", type=Path, default=directory / "processed/images")
    parser.add_argument("--output", type=Path, default=directory / "processed")
    args = parser.parse_args()
    for split in ("train", "validation"):
        name = f"{split}.jsonl"
        write_labels(args.source / name, args.output / name, args.images)
        print(f"Wrote {args.output / name}")


if __name__ == "__main__":
    main()
