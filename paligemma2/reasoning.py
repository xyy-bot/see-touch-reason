"""Predict object state from a tactile image and two semantic cues."""

from .parsers import decide_action, parse_reasoning_answer
from .prompts import build_tactile_reasoning_prompt


class TactileReasoner:
    def __init__(self, generator, max_new_tokens=128):
        self.generator = generator
        self.max_new_tokens = max_new_tokens

    def run(self, tactile_image, visual_prior, deformation_pattern):
        prompt = build_tactile_reasoning_prompt(
            object_class=visual_prior.object_class,
            visual_cues=visual_prior.visual_cues,
            deformation_pattern=deformation_pattern,
        )
        raw_answer = self.generator.generate(
            prompt=prompt,
            image=tactile_image,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )
        parsed = parse_reasoning_answer(prompt, raw_answer)
        # Map the predicted state to an action label for the caller.
        action = decide_action(parsed.authenticity)
        return parsed, action
