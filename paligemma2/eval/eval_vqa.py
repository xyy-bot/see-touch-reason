"""Evaluate a PaliGemma2 tactile QA mode."""

import argparse
import json
from pathlib import Path

from ..config import VQA_MODES, load_model_settings
from .metrics import score

MODULE = Path(__file__).resolve().parents[1]
CONFIG = MODULE.parent / "configs/pipeline.json"


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def evaluate_reasoning(dataset, settings, limit):
    from PIL import Image

    from ..model import load_generator

    rows = read_jsonl(dataset / "validation.jsonl")[:limit]
    if not rows:
        raise ValueError("No validation observations.")
    generator = load_generator(settings)
    predictions = []
    for row in rows:
        with Image.open(dataset / row["image"]) as image:
            answer = generator.generate(row["prefix"], image.convert("RGB"), settings["reasoning_tokens"])
        predictions.append(dict(image=row["image"], gt_suffix=row["suffix"], prediction_text=answer))
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=VQA_MODES, default="TOF_FULL")
    parser.add_argument("--dataset-root", type=Path, default=MODULE / "dataset/vqa/processed")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--base-model")
    parser.add_argument("--device")
    parser.add_argument("--predictions", type=Path, help="Score an existing prediction file")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    # Saved answers can be scored without loading a checkpoint.
    if args.predictions:
        predictions = read_jsonl(args.predictions)[:args.limit]
    else:
        adapter = args.adapter or MODULE / "checkpoints" / args.mode
        settings = load_model_settings(CONFIG, adapter=adapter, base_model=args.base_model, device=args.device)
        predictions = evaluate_reasoning(args.dataset_root / args.mode, settings, args.limit)

    metrics = score(predictions)
    output = args.output_dir or MODULE / "eval" / "results" / args.mode / "latest"
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for row in predictions:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
