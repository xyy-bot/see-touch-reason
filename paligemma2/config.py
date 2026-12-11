"""Model defaults shared by live perception, replay and validation."""

import json
from pathlib import Path


CANDIDATE_CLASSES = [
    "banana", "beer can", "cola can", "cucumber", "eggplant", "garlic", "green bell pepper",
    "lemon", "potato", "red bell pepper", "soft roller", "tomato", "water bottle",
]
# T: tactile image, O: textual visual prior, F: deformation tag.
# D: surface description, C: state classification.
VQA_MODES = ("T_D", "T_DC", "TO_D", "TO_DC", "TOF_DC", "TOF_FULL")


def load_config(path):
    with Path(path).open(encoding="utf-8-sig") as file:
        return json.load(file)


def load_model_settings(path, adapter=None, base_model=None, force_checkpoint=None, device=None):
    path = Path(path).resolve()
    settings = load_config(path)
    # Paths in the configuration are relative to the JSON file.
    for key, override in (("adapter", adapter), ("force_checkpoint", force_checkpoint)):
        settings[key] = (Path(override) if override is not None else path.parent / settings[key]).resolve()
    if base_model is not None:
        settings["model_id"] = base_model
    if device is not None:
        settings["device"] = device
    return settings
