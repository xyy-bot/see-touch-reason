"""Parse the visual and tactile QA responses used in training."""

import re
from typing import List, Optional, Tuple

from .data_types import ReasoningResult, VisualPrior


LOC_RE = re.compile(r"<loc(\d{4})>")


def clean_generated_text(text: str) -> str:
    """Remove common prompt echo / assistant tags from generated text."""
    if text is None:
        return ""
    text = str(text).strip()
    # For LLaVA-style outputs that include ASSISTANT:
    if "ASSISTANT:" in text:
        text = text.split("ASSISTANT:", 1)[-1]
    # For possible lowercase variants.
    if "assistant:" in text.lower():
        idx = text.lower().rfind("assistant:")
        text = text[idx + len("assistant:") :]
    return text.strip()


def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip())


def loc_tokens_to_bbox_xyxy(
    location_text: str,
    image_size: Tuple[int, int],
    loc_order: str = "yxyx",
    loc_scale: float = 1024.0,
) -> Tuple[float, float, float, float]:
    """
    Convert four <locXXXX> tokens to a pixel-space bbox (x_min, y_min, x_max, y_max).

    Default order is PaliGemma-style y_min, x_min, y_max, x_max.
    """
    values = [int(v) for v in LOC_RE.findall(location_text)]
    if len(values) < 4:
        raise ValueError("Expected four <locXXXX> tokens, got: {}".format(location_text))
    values = values[:4]
    width, height = image_size

    if loc_order.lower() == "yxyx":
        y_min, x_min, y_max, x_max = values
    elif loc_order.lower() == "xyxy":
        x_min, y_min, x_max, y_max = values
    else:
        raise ValueError("Unsupported loc_order: {}".format(loc_order))

    # Convert the token coordinates to pixels on the original image.
    x_min = x_min / loc_scale * width
    x_max = x_max / loc_scale * width
    y_min = y_min / loc_scale * height
    y_max = y_max / loc_scale * height

    x1, x2 = sorted([x_min, x_max])
    y1, y2 = sorted([y_min, y_max])
    return float(x1), float(y1), float(x2), float(y2)


def xyxy_to_xywh(bbox_xyxy: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox_xyxy
    return float(x1), float(y1), float(x2 - x1), float(y2 - y1)


def parse_visual_priors(
    generated_text: str,
    image_size: Tuple[int, int],
    loc_order: str = "yxyx",
    loc_scale: float = 1024.0,
) -> List[VisualPrior]:
    """
    Parse outputs like:
    class: tomato ; location: <loc0440><loc0344><loc0713><loc0555> ; visual cues: round shape, red appearance

    Supports multiple objects if repeated in the same generated string.
    """
    text = clean_generated_text(generated_text)
    text = text.replace("\n", " ").strip()

    # Lookahead stops visual cues before the next class field.
    pattern = re.compile(
        r"class\s*:\s*(?P<class>.*?)\s*;\s*"
        r"location\s*:\s*(?P<loc>(?:<loc\d{4}>){4})\s*;\s*"
        r"visual\s*cues\s*:\s*(?P<cues>.*?)(?=(?:\s*;?\s*class\s*:)|$)",
        flags=re.IGNORECASE,
    )

    priors = []
    for idx, match in enumerate(pattern.finditer(text), start=1):
        obj_class = normalize_spaces(match.group("class")).lower()
        loc_text = match.group("loc").strip()
        cues = normalize_spaces(match.group("cues")).strip(" ;")
        bbox_xyxy = loc_tokens_to_bbox_xyxy(loc_text, image_size, loc_order, loc_scale)
        bbox_xywh = xyxy_to_xywh(bbox_xyxy)
        priors.append(
            VisualPrior(
                object_id="obj_{:02d}".format(idx),
                object_class=obj_class,
                location_tokens=loc_text,
                bbox_xyxy=bbox_xyxy,
                bbox_xywh=bbox_xywh,
                visual_cues=cues,
                raw_text=match.group(0).strip(),
            )
        )
    return priors


def extract_field(text: str, field: str) -> Optional[str]:
    # Stop at the next known field or end of string.
    next_fields = ["local surface", "authenticity", "final object label", "short reason"]
    stop = "|".join([re.escape(f) for f in next_fields if f != field])
    pattern = re.compile(
        re.escape(field) + r"\s*:\s*(.*?)(?=\s*;\s*(?:" + stop + r")\s*:|$)",
        flags=re.IGNORECASE,
    )
    m = pattern.search(text)
    if not m:
        return None
    return normalize_spaces(m.group(1).strip(" ;"))


def parse_local_surface(surface_text: Optional[str]) -> List[str]:
    if not surface_text:
        return []
    # The evaluation format uses three comma-separated descriptors.
    parts = [normalize_spaces(p).lower().strip(" ;") for p in surface_text.split(",")]
    return [p for p in parts if p]


def parse_reasoning_answer(prompt: str, raw_answer: str) -> ReasoningResult:
    text = clean_generated_text(raw_answer)
    local_surface_text = extract_field(text, "local surface")
    authenticity = extract_field(text, "authenticity")
    final_label = extract_field(text, "final object label")
    reason = extract_field(text, "short reason")

    if authenticity:
        authenticity = authenticity.lower().strip()
    if final_label:
        final_label = final_label.lower().strip()

    return ReasoningResult(
        prompt=prompt,
        raw_answer=text,
        local_surface=parse_local_surface(local_surface_text),
        authenticity=authenticity,
        final_object_label=final_label,
        short_reason=reason,
    )


def decide_action(authenticity: Optional[str]) -> str:
    """Map parsed authenticity to robot action label."""
    if authenticity in ["real", "full"]:
        return "keep_or_place"
    if authenticity in ["fake", "empty"]:
        return "discard_or_release"
    return "unknown_release"
