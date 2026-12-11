"""Evaluate a TVF or TOFc PaliGemma2 checkpoint."""

import argparse
from inspect import signature
import json
from pathlib import Path

from ..eval.metrics import score

HERE = Path(__file__).resolve().parent


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_model(adapter, base_id, dtype, force):
    from peft import PeftModel
    from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor

    model_class = PaliGemmaForConditionalGeneration
    if force:
        from .force_model import ForcePaliGemma

        model_class = ForcePaliGemma
    processor_path = str(adapter) if (adapter / "tokenizer_config.json").is_file() else base_id
    processor = PaliGemmaProcessor.from_pretrained(processor_path)
    base = model_class.from_pretrained(base_id, torch_dtype=dtype)
    model = PeftModel.from_pretrained(base, str(adapter)).to("cuda").eval()
    return model, processor


def predict(model, processor, sample, max_new_tokens):
    from .train import encode_sample

    images, prefix, _, force = sample
    inputs = encode_sample(processor, images, prefix, force=force)
    device = next(model.parameters()).device
    base = model.get_base_model()
    pixels = inputs["pixel_values"].to(next(base.vision_tower.parameters()))
    ids = inputs["input_ids"].unsqueeze(0).to(device)
    mask = inputs["attention_mask"].unsqueeze(0).to(device)
    if force is None:
        # TVF uses PaliGemma2's built-in image embedding path for both images.
        args = {"input_ids": ids, "pixel_values": pixels}
        prompt_length = ids.shape[-1]
    else:
        # TOFc builds the same tactile, force, and text prefix used in training.
        force_mask = inputs["force_mask"].unsqueeze(0).to(device)
        embeds = base.prepare_force_embeddings(ids, pixels, force_mask, force.unsqueeze(0))
        args = {"inputs_embeds": embeds}
        # Older PaliGemma generation needs an explicit value with the force subclass's forward signature.
        if "num_logits_to_keep" in signature(base.prepare_inputs_for_generation).parameters:
            args["num_logits_to_keep"] = 1
        prompt_length = 0  # With inputs_embeds only, generate returns only the new token IDs.
    ids = model.generate(**args, attention_mask=mask, max_new_tokens=max_new_tokens,
                         do_sample=False, return_dict_in_generate=False)
    return processor.decode(ids[0, prompt_length:], skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("TVF", "TOFc"), required=True)
    parser.add_argument("--dataset-root", type=Path, default=HERE / "dataset")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--model-id", help="Override the model ID stored in the adapter config")
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--predictions", type=Path, help="Score an existing prediction file")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--max-new-tokens and --limit must be positive.")

    if args.predictions:
        rows = read_jsonl(args.predictions)[:args.limit]
    else:
        import torch

        from .train import CASES, RevisionQADataset

        adapter = args.adapter or HERE / "checkpoints" / args.case
        config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
        base_id = args.model_id or config["base_model_name_or_path"]
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.precision]
        model, processor = load_model(adapter, base_id, dtype, args.case == "TOFc")
        dataset = RevisionQADataset(args.dataset_root / args.case / "validation.jsonl", CASES[args.case])
        rows = []
        with torch.inference_mode():
            for i, entry in enumerate(dataset.rows[:args.limit]):
                answer = predict(model, processor, dataset[i], args.max_new_tokens)
                rows.append(dict(sample_id=entry["sample_id"], prefix=entry["prefix"],
                                 gt_suffix=entry["suffix"], prediction_text=answer))

    metrics = score(rows)
    output = args.output_dir or HERE / "eval" / "results" / args.case / "latest"
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
