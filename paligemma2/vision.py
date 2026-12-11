"""Visual prior extraction from RGB images."""

from PIL import ImageDraw

from .parsers import parse_visual_priors
from .prompts import build_visual_prior_prompt


class VisualPriorParser:
    def __init__(self, generator, candidate_classes, loc_order="yxyx", loc_scale=1024.0, max_new_tokens=256):
        self.generator = generator
        self.candidate_classes = candidate_classes
        self.loc_order = loc_order
        self.loc_scale = loc_scale
        self.max_new_tokens = max_new_tokens

    def run(self, rgb_image):
        prompt = build_visual_prior_prompt(self.candidate_classes)
        raw_output = self.generator.generate(
            prompt=prompt,
            image=rgb_image,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )
        # Decode location tokens using the original RGB image dimensions.
        priors = parse_visual_priors(
            raw_output,
            image_size=rgb_image.size,
            loc_order=self.loc_order,
            loc_scale=self.loc_scale,
        )
        return priors, prompt, raw_output


def annotate_visual_priors(image, visual_priors):
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    for prior in visual_priors:
        x1, y1, x2, y2 = prior.bbox_xyxy
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        label = f"{prior.object_id}: {prior.object_class}"
        draw.text((x1, max(0, y1 - 12)), label, fill="red")
    return annotated
