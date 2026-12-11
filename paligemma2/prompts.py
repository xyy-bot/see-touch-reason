"""Prompt builders for visual parsing and tactile reasoning."""

from typing import List


def build_visual_prior_prompt(candidate_classes: List[str]) -> str:
    classes = " ; ".join(candidate_classes)
    return (
        "Extract visual priors from the image, return object class, location, and visual cues. "
        "Candidate object classes: " + classes
    )


def build_tactile_reasoning_prompt(object_class: str, visual_cues: str, deformation_pattern: str) -> str:
    # The visual parser and the force classifier supply these two text fields.
    return (
        "Given the tactile image, the visual prior, and the force-derived deformation pattern, "
        "infer the object's fine-grained physical properties.\n"
        "Visual Priors: class: {cls} ; visual cues: {cues}\n"
        "Deformation Pattern: {deform}"
    ).format(cls=object_class, cues=visual_cues, deform=deformation_pattern)
