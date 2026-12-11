"""Lightweight data containers for the pipeline."""

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class VisualPrior:
    object_id: str
    object_class: str
    location_tokens: str
    # Both box formats are in RGB image pixels. robot_coord is in the robot base frame.
    bbox_xyxy: Tuple[float, float, float, float]
    bbox_xywh: Tuple[float, float, float, float]
    visual_cues: str
    raw_text: str
    robot_coord: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ReasoningResult:
    prompt: str
    raw_answer: str
    local_surface: List[str]
    # The structured fields can be missing from a generated answer.
    authenticity: Optional[str]
    final_object_label: Optional[str]
    short_reason: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
