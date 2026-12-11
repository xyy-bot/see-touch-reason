"""Joint PaliGemma2 fine-tuning for RGB visual parsing and TOF reasoning."""

import argparse
import json
import random
from pathlib import Path

from .config import VQA_MODES


MODULE = Path(__file__).resolve().parent


class JSONLDataset:
    def __init__(self, jsonl_file_path: str, image_directory_path: str):
        self.jsonl_file_path = jsonl_file_path
        self.image_directory_path = image_directory_path
        self.entries = self._load_entries()

    def _load_entries(self):
        entries = []
        with open(self.jsonl_file_path, "r", encoding="utf-8") as file:
            for line_no, line in enumerate(file, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {self.jsonl_file_path}:{line_no}: {exc}") from exc
                entries.append(data)
        return entries

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx: int):
        if idx < 0 or idx >= len(self.entries):
            raise IndexError("Index out of range")

        entry = self.entries[idx]
        image_path = Path(self.image_directory_path) / entry["image"]

        from PIL import Image

        with Image.open(image_path) as image:
            return image.convert("RGB"), entry


def build_model(config):
    from peft import LoraConfig, get_peft_model
    from transformers import PaliGemmaForConditionalGeneration

    lora_config = LoraConfig(
        r=config["lora_r"],
        target_modules=config["lora_target_modules"],
        task_type="CAUSAL_LM",
    )

    model = PaliGemmaForConditionalGeneration.from_pretrained(
        config["model_id"],
        device_map="auto",
    )

    for name in ("vision_tower", "multi_modal_projector"):
        module = getattr(model, name, None)
        if module is not None:
            module.requires_grad_(True)
        else:
            print(f"PaliGemma has no {name} module.")

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model


def augment_suffix(suffix: str) -> str:
    # Shuffle semicolon-separated answer segments when enabled in the config.
    parts = suffix.split(" ; ")
    random.shuffle(parts)
    return " ; ".join(parts)


def build_collate_fn(processor, torch_dtype, device, shuffle_suffix_parts):
    def collate_fn(batch):
        images, labels = zip(*batch)

        # The processor uses the prefix as context and the suffix as the answer target.
        prefixes = ["<image>" + label["prefix"] for label in labels]
        suffixes = [label["suffix"] for label in labels]
        if shuffle_suffix_parts:
            suffixes = [augment_suffix(suffix) for suffix in suffixes]

        return processor(
            text=prefixes,
            images=images,
            return_tensors="pt",
            suffix=suffixes,
            padding="longest",
        ).to(torch_dtype).to(device)

    return collate_fn


def build_training_args(config):
    from transformers import TrainingArguments

    return TrainingArguments(
        num_train_epochs=config["num_train_epochs"],
        remove_unused_columns=False,
        per_device_train_batch_size=config["per_device_train_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        warmup_steps=config["warmup_steps"],
        learning_rate=config["learning_rate"],
        weight_decay=config["weight_decay"],
        adam_beta2=config["adam_beta2"],
        logging_steps=config["logging_steps"],
        optim=config["optim"],
        save_strategy=config["save_strategy"],
        save_steps=config["save_steps"],
        save_total_limit=config["save_total_limit"],
        output_dir=config["output_dir"],
        overwrite_output_dir=False,
        max_steps=config["max_steps"],
        seed=config["seed"],
        bf16=config["bf16"],
        report_to=config["report_to"],
        dataloader_pin_memory=config["dataloader_pin_memory"],
        run_name=Path(config["output_dir"]).name,
    )


def train(config, processor, device, train_parts, validation_parts):
    import torch
    from transformers import Trainer

    # Train one adapter on tactile reasoning and RGB localization.
    train_dataset = torch.utils.data.ConcatDataset(train_parts)
    valid_dataset = torch.utils.data.ConcatDataset(validation_parts)
    model = build_model(config)
    collate_fn = build_collate_fn(
        processor=processor,
        torch_dtype=model.dtype,
        device=device,
        shuffle_suffix_parts=config["shuffle_suffix_parts"],
    )
    args = build_training_args(config)

    trainer = Trainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=collate_fn,
        args=args,
    )

    trainer.train()
    trainer.save_model(args.output_dir)

    print(f"Checkpoint saved to: {args.output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=MODULE / "train_config.json")
    parser.add_argument("--dataset-root", type=Path, default=MODULE / "dataset")
    parser.add_argument("--mode", choices=VQA_MODES, default="TOF_FULL")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-id", help="Base model ID or local base-model directory")
    parser.add_argument("--epochs", type=float)
    parser.add_argument("--max-steps", type=int, default=-1)
    args = parser.parse_args()
    output_dir = args.output_dir or MODULE / "checkpoints" / "trained" / args.mode
    with args.config.open(encoding="utf-8-sig") as file:
        config = json.load(file)
    config.update(output_dir=str(output_dir.resolve()), max_steps=args.max_steps)
    if args.model_id is not None:
        config["model_id"] = args.model_id
    if args.epochs is not None:
        config["num_train_epochs"] = args.epochs
    if config["num_train_epochs"] <= 0 or args.max_steps == 0 or args.max_steps < -1:
        parser.error("Use positive epochs and either positive max steps or -1.")

    splits = {}
    image_tasks = (
        (args.mode, args.dataset_root / "vqa" / "processed" / args.mode),
        ("OD", args.dataset_root / "od" / "processed"),
    )
    for split in ("train", "validation"):
        parts = []
        for source, directory in image_tasks:
            dataset = JSONLDataset(directory / (split + ".jsonl"), directory)
            if not len(dataset):
                raise ValueError(f"No records in {dataset.jsonl_file_path}")
            print(f"{split} {source}: {len(dataset)} examples")
            parts.append(dataset)
        splits[split] = parts
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(f"Choose an empty --output-dir. Existing files in {output_dir}.")

    import torch
    from transformers import PaliGemmaProcessor, set_seed

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if config["bf16"] and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        parser.error("The training configuration needs a BF16-capable CUDA device. "
                     "Use a config with bf16 disabled to run in FP32.")
    set_seed(config["seed"])
    processor = PaliGemmaProcessor.from_pretrained(config["model_id"])
    train(config, processor, device, splits["train"], splits["validation"])


if __name__ == "__main__":
    main()
