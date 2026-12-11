"""Load force sequences and score deformation predictions."""

import json
from itertools import islice

import numpy as np


LABELS = ("irregular", "minimal", "slight", "uniform")


def read_split(manifest, force_divisor=100.0, limit=None):
    with manifest.open(encoding="utf-8-sig") as file:
        rows = [json.loads(line) for line in islice((line for line in file if line.strip()), limit)]
    if not rows:
        raise ValueError(f"No force sequences in {manifest}")

    arrays = []
    for row in rows:
        path = manifest.parent / row["path"]
        sequence = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32, ndmin=2)
        # These CSVs are already clipped. Scale only the force column.
        sequence[:, 1] /= force_divisor
        arrays.append(sequence)
        row["file"] = path.name
    return rows, arrays


def classification_metrics(targets, predictions):
    # Rows are reference grades and columns are predicted grades, in LABELS order.
    matrix = np.zeros((4, 4), dtype=np.int64)
    for target, pred in zip(targets, predictions):
        matrix[int(target), int(pred)] += 1
    tp = matrix.diagonal().astype(float)
    support = matrix.sum(axis=1)
    precision = np.divide(tp, matrix.sum(axis=0), out=np.zeros(4), where=matrix.sum(axis=0) != 0)
    recall = np.divide(tp, support, out=np.zeros(4), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(4), where=(precision + recall) != 0)
    return {
        "num_samples": int(matrix.sum()), "accuracy": float(tp.sum() / matrix.sum()),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()), "confusion_matrix": matrix.tolist(),
        "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                             "f1": float(f1[i]), "support": int(support[i])}
                      for i, name in enumerate(LABELS)},
    }
