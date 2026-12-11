"""PaliGemma with one projected continuous-force slot in the prompt prefix."""

import torch
from transformers import PaliGemmaForConditionalGeneration

FORCE_DIM = 64


class ForcePaliGemma(PaliGemmaForConditionalGeneration):
    def __init__(self, config):
        super().__init__(config)
        # Map the entire pre-quantization vector to one language-model embedding.
        self.force_projector = torch.nn.Linear(FORCE_DIM, config.text_config.hidden_size)

    def prepare_force_embeddings(self, input_ids, pixel_values, force_mask, force_features):
        """Merge image and force features into prefix embeddings for forward or generation."""
        image_mask = input_ids == self.config.image_token_index
        if force_mask.shape != input_ids.shape or (force_mask & image_mask).any():
            raise ValueError("Force slots must align to the input sequence and be separate from image slots")
        if force_features.shape != (int(force_mask.sum()), FORCE_DIM):
            raise ValueError("Force features and force slots are not aligned")

        # Start with text embeddings and replace the image and force placeholders
        # in place so the language model can attend to all three inputs.
        embeddings = self.get_input_embeddings()(input_ids.masked_fill(image_mask, 0))
        vision_parameter = next(self.vision_tower.parameters())
        image_features = self.get_image_features(pixel_values.to(vision_parameter)).to(embeddings)
        if image_features.numel() != int(image_mask.sum()) * embeddings.shape[-1]:
            raise ValueError("Image features and image slots are not aligned")
        embeddings = embeddings.masked_scatter(image_mask.unsqueeze(-1).expand_as(embeddings), image_features)
        projector_parameter = next(self.force_projector.parameters())
        force_tokens = self.force_projector(force_features.to(projector_parameter)).to(embeddings)
        return embeddings.masked_scatter(force_mask.unsqueeze(-1).expand_as(embeddings), force_tokens)

    def forward(self, input_ids=None, pixel_values=None, attention_mask=None, token_type_ids=None,
                labels=None, force_mask=None, force_features=None, **kwargs):
        if force_features is not None:
            kwargs["inputs_embeds"] = self.prepare_force_embeddings(
                input_ids, pixel_values, force_mask, force_features
            )
            input_ids = pixel_values = None
        return super().forward(input_ids=input_ids, pixel_values=pixel_values,
                               attention_mask=attention_mask, token_type_ids=token_type_ids,
                               labels=labels, **kwargs)
