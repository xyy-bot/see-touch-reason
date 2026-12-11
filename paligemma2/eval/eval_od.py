"""Evaluate PaliGemma2 RGB localization on the OD validation split."""

import argparse
import json
from pathlib import Path

from ..config import load_model_settings

MODULE = Path(__file__).resolve().parents[1]
CONFIG = MODULE.parent / "configs/pipeline.json"


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def evaluate_vision(dataset, settings, limit):
    import numpy as np
    import supervision as sv
    from PIL import Image
    from supervision.metrics import MeanAveragePrecision, MetricTarget

    from ..config import CANDIDATE_CLASSES
    from ..parsers import parse_visual_priors
    from ..model import load_generator

    # Use the category scope of the paper's visual-parser evaluation.
    classes = [name for name in CANDIDATE_CLASSES if name not in ("beer can", "soft roller")]
    class_ids = {name: index for index, name in enumerate(classes)}

    def label_rows(text, image_size):
        predictions = parse_visual_priors(text, image_size=image_size,
                                         loc_order=settings["location_token_order"],
                                         loc_scale=settings["location_scale"])
        return [prior for prior in predictions if prior.object_class.lower() in class_ids]

    def detections(priors):
        if not priors:
            return sv.Detections.empty()
        # The generated boxes have no confidence field, so use equal scores for mAP.
        return sv.Detections(
            xyxy=np.asarray([prior.bbox_xyxy for prior in priors], dtype=np.float32),
            class_id=np.asarray([class_ids[prior.object_class.lower()] for prior in priors], dtype=int),
            confidence=np.ones(len(priors), dtype=np.float32),
        )

    generator = load_generator(settings)
    metric = MeanAveragePrecision(metric_target=MetricTarget.BOXES)
    predictions, targets, responses = [], [], []
    for row in read_jsonl(dataset / "validation.jsonl"):
        with Image.open(dataset / row["image"]) as image:
            reference = label_rows(row["suffix"], image.size)
            answer = generator.generate(row["prefix"], image.convert("RGB"), settings["vision_tokens"])
            predictions.append(detections(label_rows(answer, image.size)))
        targets.append(detections(reference))
        responses.append(dict(image=row["image"], gt_suffix=row["suffix"], prediction_text=answer))
        if len(responses) == limit:
            break
    if not any(len(frame) for frame in targets):
        raise ValueError("No visual validation targets after category filtering.")
    metric.update(predictions, targets)
    result = metric.compute()
    return {key: float(getattr(result, key)) for key in ("map50_95", "map50", "map75")} | {
        "num_images": len(responses),
        "images_with_retained_targets": sum(len(frame) > 0 for frame in targets),
    }, responses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=MODULE / "dataset/od/processed")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--base-model")
    parser.add_argument("--device")
    parser.add_argument("--output-dir", type=Path, default=MODULE / "eval/results/od/latest")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    settings = load_model_settings(CONFIG, adapter=args.adapter, base_model=args.base_model, device=args.device)
    metrics, predictions = evaluate_vision(args.dataset_root, settings, args.limit)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for row in predictions:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
