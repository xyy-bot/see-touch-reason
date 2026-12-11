"""Train PaliGemma2 on TVF or continuous-force TOFc inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import ConcatDataset, Dataset

HERE = Path(__file__).resolve().parent
OD = HERE.parent / "dataset/od/processed"
BASE_MODEL = "google/paligemma2-3b-pt-224"
LORA_TARGETS = ["q_proj", "o_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "down_proj"]
CASES = {"TVF": "dual", "TOFc": "force"}


class RevisionQADataset(Dataset):
    def __init__(self, path, input_kind):
        self.directory = path.parent
        self.input_kind = input_kind
        self.force_cache = {}
        with path.open(encoding="utf-8-sig") as file:
            self.rows = [json.loads(line) for line in file if line.strip()]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        # TVF lists the tactile image first and the matching RGB reference second.
        paths = row["images"] if self.input_kind == "dual" else [row["image"]]
        images = []
        for path in paths:
            with Image.open(self.directory / path) as image:
                images.append(image.convert("RGB"))

        force = None
        if self.input_kind == "force":
            # TOFc loads the 64-D force encoder output (z_e) before vector quantization.
            path = self.directory / row["force_feature"]
            if path not in self.force_cache:
                array = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
                self.force_cache[path] = torch.from_numpy(array)
            force = self.force_cache[path]
        return images, row["prefix"], row["suffix"], force


def encode_sample(processor, images, prefix, suffix=None, force=None):
    """Prepare a single sample in the same order used for training and inference."""
    # Each image gets its own block of positions. PaliGemma2 uses the same
    # vision encoder and image-to-language projector for both TVF images.
    # The prefix carries the deformation tag for TVF or the visual priors for TOFc.
    args = {"images": images, "text": ["<image>" * len(images) + prefix], "return_tensors": "pt"}
    if suffix is not None:
        args["suffix"] = [suffix]
    encoded = processor(**args)
    image_count = encoded["pixel_values"].shape[0]
    image_tokens = int((encoded["input_ids"] == processor.image_token_id).sum())
    expected_tokens = len(images) * processor.image_seq_length
    if image_count != len(images) or image_tokens != expected_tokens:
        raise ValueError(f"Image alignment error: {image_count} images, {image_tokens} tokens; "
                         f"expected {len(images)} images and {expected_tokens} tokens")
    fields = ["input_ids", "attention_mask"]
    if suffix is not None:
        fields += ["labels", "token_type_ids"]
    sample = {name: encoded[name].squeeze(0) for name in fields}
    sample["pixel_values"] = encoded["pixel_values"]
    if suffix is not None:
        sample["labels"] = sample["labels"].masked_fill(
            (sample["attention_mask"] == 0) | (sample["token_type_ids"] == 0), -100
        )
        if not (sample["labels"] != -100).any():
            raise ValueError("QA answer has no supervised tokens")

    if force is not None:
        # Put one force slot between the tactile image block and the text.
        position = expected_tokens
        if len(images) != 1 or not (sample["input_ids"][:position] == processor.image_token_id).all():
            raise ValueError("Continuous force requires a single leading tactile image block")
        # The pad ID marks the slot. The attention mask keeps it visible to the
        # model, and the label mask excludes it from the answer loss.
        slot_values = {"input_ids": processor.tokenizer.pad_token_id, "attention_mask": 1,
                       "labels": -100, "token_type_ids": 0}
        for name in fields:
            values = sample[name]
            sample[name] = torch.cat((values[:position], values.new_tensor([slot_values[name]]), values[position:]))
        sample["force_mask"] = torch.zeros_like(sample["input_ids"], dtype=torch.bool)
        sample["force_mask"][position] = True
        sample["force_features"] = force
    return sample


def collate_qa(processor, batch):
    samples = [encode_sample(processor, images, prefix, suffix, force) for images, prefix, suffix, force in batch]
    pad_values = {"input_ids": processor.tokenizer.pad_token_id, "attention_mask": 0,
                  "labels": -100, "token_type_ids": 0}
    inputs = {name: pad_sequence([row[name] for row in samples], batch_first=True, padding_value=value)
              for name, value in pad_values.items()}
    inputs["pixel_values"] = torch.cat([row["pixel_values"] for row in samples])
    force_features = [row["force_features"] for row in samples if "force_features" in row]
    if force_features:
        masks = [row.get("force_mask", torch.zeros_like(row["input_ids"], dtype=torch.bool)) for row in samples]
        inputs["force_mask"] = pad_sequence(masks, batch_first=True, padding_value=False)
        inputs["force_features"] = torch.stack(force_features)
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--dataset-root", type=Path, default=HERE / "dataset")
    parser.add_argument("--model-id", default=BASE_MODEL, help="Base checkpoint ID or a local base-model path")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=float, default=15)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--max-steps", type=int, default=-1, help="Positive value overrides epochs for a short run")
    parser.add_argument("--eval-each-epoch", action="store_true", help="Log validation loss at the end of each epoch")
    args = parser.parse_args()
    case_dir = args.dataset_root / args.case
    input_kind = CASES[args.case]
    # Both cases retain the single-image RGB localization task from TOF training.
    train = ConcatDataset([
        RevisionQADataset(case_dir / "train.jsonl", input_kind),
        RevisionQADataset(OD / "train.jsonl", "single"),
    ])
    validation = ConcatDataset([
        RevisionQADataset(case_dir / "validation.jsonl", input_kind),
        RevisionQADataset(OD / "validation.jsonl", "single"),
    ])
    print(f"{args.case}: {len(train)} training and {len(validation)} validation examples")

    output = (args.output_dir or HERE / "checkpoints" / args.case).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Choose a new --output-dir to preserve existing results: {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("PaliGemma2 training requires CUDA.")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support BF16. Choose --precision fp16 or fp32.")

    from peft import LoraConfig, get_peft_model
    from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor, Trainer, TrainingArguments, set_seed
    from transformers.training_args import OptimizerNames

    model_class = PaliGemmaForConditionalGeneration
    modules_to_save = None
    if input_kind == "force":
        from .force_model import ForcePaliGemma
        model_class = ForcePaliGemma
        # Save the learned force projection alongside the LoRA weights.
        modules_to_save = ["force_projector"]

    set_seed(args.seed)
    processor = PaliGemmaProcessor.from_pretrained(args.model_id)
    # Keep full-precision weights under FP16 AMP so the gradient scaler can unscale trainable weights.
    load_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    base = model_class.from_pretrained(args.model_id, torch_dtype=load_dtype)
    model = get_peft_model(base, LoraConfig(
        r=8, lora_alpha=8, lora_dropout=0.0, target_modules=LORA_TARGETS,
        task_type="CAUSAL_LM", modules_to_save=modules_to_save,
    ))
    if input_kind == "force" and not any(p.requires_grad for p in base.force_projector.parameters()):
        raise RuntimeError("The force projector must be trainable and included in the PEFT checkpoint")
    model.print_trainable_parameters()
    optimizer = "adamw_hf" if "adamw_hf" in {name.value for name in OptimizerNames} else "adamw_torch"
    print(f"Optimizer: {optimizer}; precision: {args.precision}; seed: {args.seed}")
    training_args = TrainingArguments(
        output_dir=str(output), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps, learning_rate=args.learning_rate,
        warmup_steps=2, weight_decay=1e-6, adam_beta2=0.999, optim=optimizer,
        bf16=args.precision == "bf16", fp16=args.precision == "fp16", seed=args.seed,
        logging_steps=50, save_strategy="steps", save_steps=1000, save_total_limit=1,
        eval_strategy="epoch" if args.eval_each_epoch else "no", prediction_loss_only=True,
        remove_unused_columns=False, label_names=["labels"], dataloader_pin_memory=False,
        ddp_find_unused_parameters=input_kind == "force", report_to=[],
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train, eval_dataset=validation,
                      data_collator=lambda batch: collate_qa(processor, batch))
    trainer.train()
    trainer.save_model()
    if trainer.is_world_process_zero():
        processor.save_pretrained(output)
        print(f"Saved {args.case} adapter and processor to {output}")


if __name__ == "__main__":
    main()
