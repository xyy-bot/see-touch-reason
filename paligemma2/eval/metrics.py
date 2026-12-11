"""Score the fields in tactile QA responses."""

from collections import Counter
import re


AUTH_LABELS = ("empty", "fake", "full", "real")


FIELD = re.compile(r"(?:^|;)\s*([a-z][a-z ]*)\s*:\s*(.*?)(?=;\s*[a-z][a-z ]*\s*:|$)", re.I | re.S)


def fields(text):
    return {key.lower().strip(): value.strip(" ;\n\t") for key, value in FIELD.findall(text)}


def normalize_label(value):
    return re.sub(r"[^a-z0-9_]+", "", re.sub(r"\s+", "_", value.lower().replace("-", "_"))).strip("_")


def extract_fields(text):
    values = fields(text)
    auth_text = values.get("authenticity", "").lower()
    auth = next((label for label in AUTH_LABELS if re.search(rf"\b{label}\b", auth_text)), None)
    if auth is None:
        # Recover an unambiguous state from an answer with a missing or malformed field.
        matches = [label for label in AUTH_LABELS if re.search(rf"\b{label}\b", text.lower())]
        auth = matches[0] if len(matches) == 1 else None
    final = normalize_label(values.get("final object label") or values.get("final label", ""))
    surface = values.get("local surface", "")
    if not surface and not any(field in text.lower() for field in ("authenticity", "final object", "short reason")):
        surface = text
    surface = re.sub(r"[^a-z0-9,\s-]+", " ", surface.lower().replace(";", ","))
    surface = re.sub(r"\s*,\s*", ", ", " ".join(surface.split())).strip(" ,.;")
    return {"authenticity": auth, "final_label": final or None, "surface": surface or None}


def classification_metrics(rows, field):
    pairs = [(row["reference"][field], row["prediction"][field]) for row in rows]
    # Score rows that have this target. Missing predictions count as errors.
    pairs = [(truth, pred) for truth, pred in pairs if truth is not None]
    truth_counts = Counter(truth for truth, _ in pairs)
    pred_counts = Counter(pred for _, pred in pairs)
    hits = Counter(truth for truth, pred in pairs if truth == pred)
    per_class = {
        label: {
            "support": support,
            "correct": hits[label],
            "f1": 2 * hits[label] / (support + pred_counts[label]),
        }
        for label, support in sorted(truth_counts.items())
    }
    return {
        "accuracy": sum(hits.values()) / len(pairs),
        "macro_f1": sum(row["f1"] for row in per_class.values()) / len(per_class),
        "coverage": 1 - pred_counts[None] / len(pairs),
        "per_class": per_class,
    }


def score(rows):
    # Recompute both historical and new results with the same parser and metrics.
    for row in rows:
        row["reference"] = extract_fields(row["gt_suffix"])
        row["prediction"] = extract_fields(row["prediction_text"])
    metrics = {"num_samples": len(rows)}
    for field in ("authenticity", "final_label"):
        if any(row["reference"][field] for row in rows):
            metrics[field] = classification_metrics(rows, field)
    surfaces = [row for row in rows if row["reference"]["surface"]]
    if surfaces:
        metrics["surface_exact_match"] = sum(
            row["reference"]["surface"] == row["prediction"]["surface"] for row in surfaces
        ) / len(surfaces)
    return metrics
