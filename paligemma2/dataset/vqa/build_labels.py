"""Build the VQA prompts and answers from the labeled GelSight trial folders."""

from __future__ import annotations

import argparse
import json
from os.path import relpath
from pathlib import Path
from typing import Dict, Tuple


visual_cues: Dict[str, str] = {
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
    "water bottle": "transparent cylindrical bottle shape",
}


tactile_surface_cues: Dict[str, str] = {
    "full_water_bottle": "smooth, no bumps, no texture",
    "empty_water_bottle": "smooth, no bumps, no texture",

    "empty_cola_can": "smooth, no bumps, no texture",
    "full_cola_can": "smooth, no bumps, no texture",

    "fake_banana": "smooth, a rising edge, no texture",
    "real_banana": "slightly rough, sparse dimples, no texture",

    "fake_cucumber": "smooth, slightly bumpy, no texture",
    "real_cucumber": "rough, uneven, a few grooves",

    "fake_eggplant": "sparse dots, uneven, no texture",
    "real_eggplant": "smooth, uniform, no texture",

    "fake_garlic": "rough, dense grooves, directional ridges",
    "real_garlic": "mostly smooth, no bumps, few small ridges",

    "fake_green_bell_pepper": "mostly smooth, a few small dimples, no texture",
    "real_green_bell_pepper": "smooth, no bumps, wrinkled texture",

    "fake_lemon": "rough, highly bumpy, many grainy dots",
    "real_lemon": "rough, evenly distributed bumps, grid-like texture",

    "fake_potato": "smooth, no bumps, no texture",
    "real_potato": "rough, small indentations, wrinkled texture",

    "fake_red_bell_pepper": "mostly smooth, no bumps, no texture",
    "real_red_bell_pepper": "smooth, a few small dots, wrinkled texture",

    "fake_tomato": "mostly smooth, uneven, a few sparse dots",
    "real_tomato": "smooth, uniform, no texture",
}


short_reason_mapping: Dict[str, str] = {
    "full_water_bottle": "smooth surface with slight deformation indicates a filled bottle",
    "empty_water_bottle": "smooth surface with irregular deformation indicates an empty bottle",

    "full_cola_can": "smooth surface with minimal deformation indicates a full can",
    "empty_cola_can": "smooth surface with irregular deformation indicates an empty can",

    "fake_banana": "smooth surface with a rising edge does not match a real banana texture",
    "real_banana": "slightly rough surface with sparse dimples matches a real banana texture",

    "fake_cucumber": "smooth surface with weak bumps does not match a real cucumber texture",
    "real_cucumber": "rough uneven surface with grooves matches a real cucumber texture",

    "fake_eggplant": "sparse dots and uneven response indicate an artificial eggplant surface",
    "real_eggplant": "smooth uniform surface matches a real eggplant surface",

    "fake_garlic": "dense grooves and directional ridges indicate an artificial garlic surface",
    "real_garlic": "mostly smooth surface with few small ridges matches real garlic",

    "fake_green_bell_pepper": "mostly smooth surface with small dimples indicates an artificial pepper",
    "real_green_bell_pepper": "smooth surface with wrinkled texture matches a real pepper",

    "fake_lemon": "highly bumpy grainy surface indicates an artificial lemon texture",
    "real_lemon": "evenly distributed bumps and grid-like texture match a real lemon",

    "fake_potato": "smooth surface without texture does not match a real potato",
    "real_potato": "rough surface with indentations matches a real potato texture",

    "fake_red_bell_pepper": "mostly smooth surface without texture indicates an artificial pepper",
    "real_red_bell_pepper": "smooth surface with small dots and wrinkles matches a real pepper",

    "fake_tomato": "uneven surface with sparse dots indicates an artificial tomato",
    "real_tomato": "smooth uniform surface matches a real tomato surface",
}


deformation_mapping: Dict[str, str] = {
    "empty": "irregular deformation",
    "full": "minimal deformation",
    "real": "minimal deformation",
    "fake": "minimal deformation",
}


CASE_NAMES = ["T_D", "T_DC", "TO_D", "TO_DC", "TOF_DC", "TOF_FULL"]


def parse_folder_name(folder_name: str) -> Tuple[str, str]:
    """
    Parse folder names such as:
      real_potato_1, fake_tomato_4, empty_cola_can_3, full_cola_can_2

    Returns:
      authenticity: real / fake / empty / full
      class_label: potato / tomato / cola can / ...
    """
    tokens = folder_name.split("_")
    if tokens and tokens[-1].isdigit():
        tokens = tokens[:-1]
    if len(tokens) < 2:
        raise ValueError(f"Invalid folder name: {folder_name}")
    authenticity = tokens[0].lower()
    class_label = " ".join(tokens[1:]).lower()
    return authenticity, class_label


def get_deformation(authenticity: str, class_label: str) -> str:
    deformation = deformation_mapping.get(authenticity, "unknown deformation")
    if authenticity == "full" and class_label == "water bottle":
        deformation = "slight deformation"
    return deformation


def final_label(authenticity: str, class_label: str) -> str:
    return f"{authenticity}_{class_label.replace(' ', '_')}"


def get_surface(authenticity: str, class_label: str) -> str:
    label = final_label(authenticity, class_label)
    return tactile_surface_cues.get(label, "unknown local surface")


def get_visual_prior(class_label: str) -> str:
    cue = visual_cues.get(class_label, "unknown visual appearance")
    return f"Visual Priors: class: {class_label} ; visual cues: {cue}"


def build_prefix_and_suffix(case: str, authenticity: str, class_label: str) -> Tuple[str, str]:
    surface = get_surface(authenticity, class_label)
    deformation = get_deformation(authenticity, class_label)
    visual_prior = get_visual_prior(class_label)
    label = final_label(authenticity, class_label)
    short_reason = short_reason_mapping.get(
        label,
        f"the tactile surface and {deformation} support the {authenticity} label",
    )

    # Each mode specifies which cues are given and which answer fields are supervised.
    if case == "T_D":
        prefix = "Given the tactile image, describe the object's local tactile surface properties."
        suffix = f"local surface: {surface}"

    elif case == "T_DC":
        prefix = "Given the tactile image, describe the object's local tactile surface properties and infer its authenticity."
        suffix = f"local surface: {surface} ; authenticity: {authenticity}"

    elif case == "TO_D":
        prefix = (
            "Given the tactile image and the visual prior, describe the object's local tactile surface properties.\n"
            f"{visual_prior}"
        )
        suffix = f"local surface: {surface}"

    elif case == "TO_DC":
        prefix = (
            "Given the tactile image and the visual prior, describe the object's local tactile surface properties and infer its authenticity.\n"
            f"{visual_prior}"
        )
        suffix = f"local surface: {surface} ; authenticity: {authenticity}"

    elif case in ("TOF_DC", "TOF_FULL"):
        prefix = (
            "Given the tactile image, the visual prior, and the force-derived deformation pattern, "
            "describe the object's local tactile surface properties and infer its authenticity.\n"
            f"{visual_prior}\n"
            f"Deformation Pattern: {deformation}"
        )
        suffix = f"local surface: {surface} ; authenticity: {authenticity}"
        if case == "TOF_FULL":
            suffix += f" ; final object label: {label} ; short reason: {short_reason}"

    else:
        raise ValueError(f"Unknown case: {case}")

    return prefix, suffix


def write_labels(images, output_file, mode, split):
    output_file.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_file.open("w", encoding="utf-8") as file:
        # The trial folders already specify the split. Frames inherit their trial label.
        for batch in ("vqa", "vqa_v2"):
            for trial in sorted((images / batch / split).iterdir()):
                if not trial.is_dir():
                    continue
                authenticity, object_class = parse_folder_name(trial.name)
                prefix, suffix = build_prefix_and_suffix(mode, authenticity, object_class)
                for image in sorted(trial.iterdir()):
                    if image.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                        continue
                    row = {
                        "image": Path(relpath(image, output_file.parent)).as_posix(),
                        "prefix": prefix,
                        "suffix": suffix,
                        "trial_id": f"{batch}/{trial.name}",
                    }
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    count += 1
    print(f"{mode} {split}: {count} examples")


def main():
    processed = Path(__file__).resolve().parent / "processed"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=processed / "images")
    parser.add_argument("--output", type=Path, default=processed)
    parser.add_argument("--mode", choices=CASE_NAMES)
    args = parser.parse_args()
    for mode in ([args.mode] if args.mode else CASE_NAMES):
        for split in ("train", "validation"):
            write_labels(args.images, args.output / mode / f"{split}.jsonl", mode, split)


if __name__ == "__main__":
    main()
