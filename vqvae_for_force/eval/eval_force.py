"""Evaluate the VQ-VAE encoder on the force validation split."""

import argparse
import json
from pathlib import Path


MODULE = Path(__file__).resolve().parents[1]


def evaluate_force(dataset, checkpoint, device, limit):
    import torch

    from .. import DEFORMATION_LABELS, ForcePatternClassifier
    from ..data import classification_metrics, read_split

    # Reuse the robot pipeline's classifier on the processed validation traces.
    records, arrays = read_split(dataset / "validation.jsonl", limit=limit)
    if device == "cpu":
        torch.set_num_threads(4)
    model = ForcePatternClassifier(checkpoint, device, DEFORMATION_LABELS).load()
    predictions = []
    for row, array in zip(records, arrays):
        result = model.classify(torch.from_numpy(array))
        predictions.append(dict(path=row["path"], target=row["label"], prediction=result.class_id))
    return classification_metrics(
        [row["target"] for row in predictions], [row["prediction"] for row in predictions]
    ), predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=MODULE / "dataset/processed")
    parser.add_argument("--checkpoint", type=Path, default=MODULE / "checkpoints/force_vqvae_robot.pth")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=MODULE / "eval/results/latest")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    metrics, predictions = evaluate_force(args.dataset_root, args.checkpoint, args.device, args.limit)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for row in predictions:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
