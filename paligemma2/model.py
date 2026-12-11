"""The PaliGemma2 adapter shared by vision and tactile QA."""

import torch
from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor
from peft import PeftModel


class PaliGemmaPEFTGenerator:
    def __init__(self, checkpoint_path, model_id, device, torch_dtype=torch.bfloat16):
        self.checkpoint_path = str(checkpoint_path)
        self.model_id = model_id
        self.device = device
        self.torch_dtype = torch_dtype
        self.model = None
        self.processor = None

    def load(self):
        print(f"Loading PaliGemma adapter: {self.checkpoint_path}")
        base_model = PaliGemmaForConditionalGeneration.from_pretrained(
            self.model_id,
            torch_dtype=self.torch_dtype,
        )
        self.model = PeftModel.from_pretrained(base_model, self.checkpoint_path)
        self.model = self.model.to(self.device)
        self.model.eval()
        self.processor = PaliGemmaProcessor.from_pretrained(self.model_id)
        return self

    def _prepare_inputs(self, prompt, image):
        assert self.processor is not None
        inputs = self.processor(text="<image>" + prompt, images=image, return_tensors="pt")
        inputs = inputs.to(self.device)
        # Input IDs and masks keep their integer types.
        for key, value in list(inputs.items()):
            if torch.is_tensor(value) and torch.is_floating_point(value):
                inputs[key] = value.to(self.torch_dtype)
        return inputs

    def generate(self, prompt, image, max_new_tokens=128, do_sample=False):
        assert self.model is not None and self.processor is not None
        inputs = self._prepare_inputs(prompt, image)
        prefix_length = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
            )
        # Generation from input IDs returns the prompt before the answer.
        new_tokens = output_ids[0][prefix_length:]
        decoded = self.processor.decode(new_tokens, skip_special_tokens=True)
        return decoded.strip()


def load_generator(settings):
    device = settings["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    dtype = settings["dtype"]
    if dtype == "auto":
        if device.type == "cuda":
            dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
        else:
            dtype = "float32"
    return PaliGemmaPEFTGenerator(
        checkpoint_path=settings["adapter"], model_id=settings["model_id"], device=device,
        torch_dtype=getattr(torch, dtype),
    ).load()
