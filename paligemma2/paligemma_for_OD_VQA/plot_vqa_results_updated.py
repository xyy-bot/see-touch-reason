import json
import re
import numpy as np
import matplotlib.pyplot as plt
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sklearn.metrics import accuracy_score, precision_score, classification_report, confusion_matrix

# (Optional) BERTScore can be heavy; keep as-is if you already use it
from bert_score import score as bert_score

plt.rcParams.update({
    'font.size': 8,
    # 'font.family': 'Consolas'  # comment out if Consolas isn't installed on Linux
})

# ---------------------------
# Helpers
# ---------------------------

CANON_LABELS = ["fake", "empty", "real", "full"]  # canonical order used in metrics
KEYWORDS = set(CANON_LABELS)

def extract_classification(text: str):
    """
    Return one of: 'empty','full','fake','real','unknown'.
    Handles patterns like "it is/it's <label>" and whole-word keyword matches.
    """
    if text is None:
        return "unknown"
    t = text.lower()

    # strict pattern: "it is <label>" or "it's <label>"
    m = re.search(r"\bit(?:\s+is|\s*'s)\s+(empty|full|fake|real)\b", t)
    if m:
        return m.group(1)

    # whole-word keyword search (avoid substring false positives)
    for k in KEYWORDS:
        if re.search(rf"\b{k}\b", t):
            return k

    return "unknown"


def compute_metrics(results, lang_for_bertscore="en", include_unknown_in_precision=False):
    """
    Given a list of dicts with keys: 'ground_truth' and 'generated',
    compute EM, BLEU, BERTScore(F1), Accuracy, Macro Precision.
    Also returns coverage and unknown rate for transparency.
    """
    smoothie = SmoothingFunction().method4

    # Per-sample processing
    for r in results:
        gt_raw = (r.get("ground_truth") or "").strip()
        gen_raw = (r.get("generated") or "").strip()

        gt = gt_raw.lower()
        gen = gen_raw.lower()

        # Exact match (string equality)
        r["exact_match"] = (gt == gen)

        # BLEU (simple whitespace tokenization)
        reference = gt.split()
        candidate = gen.split()
        try:
            r["bleu"] = sentence_bleu([reference], candidate, smoothing_function=smoothie)
        except ZeroDivisionError:
            r["bleu"] = 0.0

        # Extract classes
        r["gt_class"]  = extract_classification(gt_raw)
        r["gen_class"] = extract_classification(gen_raw)

    n = len(results)
    exact_match_accuracy = sum(r["exact_match"] for r in results) / n if n else 0.0
    avg_bleu = sum(r["bleu"] for r in results) / n if n else 0.0

    # BERTScore over the full dataset
    refs  = [r.get("ground_truth", "") for r in results]
    cands = [r.get("generated", "") for r in results]
    if len(refs) and len(cands):
        P, R, F1 = bert_score(cands, refs, lang=lang_for_bertscore, verbose=False)
        avg_bert = F1.mean().item()
    else:
        avg_bert = 0.0

    # Classification metrics
    # Keep all samples with a valid GT among the four canonical labels;
    # map missing/none GT to skip; any missing GEN becomes 'unknown' by extractor.
    gt_labels, gen_labels = [], []
    for r in results:
        gt = r.get("gt_class", "unknown")
        gen = r.get("gen_class", "unknown")
        if gt in CANON_LABELS:          # only evaluate where GT is a canonical class
            gt_labels.append(gt)
            gen_labels.append(gen)

    if gt_labels:
        # Accuracy counts all predictions (including 'unknown')
        classification_accuracy = accuracy_score(gt_labels, gen_labels)

        # Macro precision: by default exclude 'unknown' so it doesn't skew the macro average
        eval_labels = CANON_LABELS if not include_unknown_in_precision else CANON_LABELS + ["unknown"]
        classification_precision = precision_score(
            gt_labels, gen_labels,
            average="macro",
            labels=eval_labels,
            zero_division=0
        )

        # Transparency: coverage & unknown rate
        total_with_gt = len(gt_labels)
        covered = sum(1 for g in gen_labels if g in CANON_LABELS)
        coverage = covered / total_with_gt if total_with_gt else 0.0
        unknown_rate = gen_labels.count("unknown") / total_with_gt if total_with_gt else 0.0

        # Optional: you can keep these if you want deeper diagnostics
        # report = classification_report(gt_labels, gen_labels, labels=eval_labels, zero_division=0)
        # cm = confusion_matrix(gt_labels, gen_labels, labels=eval_labels)

    else:
        classification_accuracy = 0.0
        classification_precision = 0.0
        coverage = 0.0
        unknown_rate = 0.0

    return {
        "E. M.": exact_match_accuracy,
        "BLEU": avg_bleu,
        "BERT": avg_bert,
        "Acc. ": classification_accuracy,
        "Precis. ": classification_precision,
        "Coverage": coverage,         # % of preds that landed in the 4 classes
        "Unknown%": unknown_rate      # % predicted as 'unknown' among evaluable GTs
    }


# ---------------------------
# Load your results
# ---------------------------
with open("inference_results_10epoch_manually_split.json", "r") as f:
    paligemma_results = json.load(f)

with open("inference_results_10epoch_T.json", "r") as f:
    llava_results = json.load(f)

# ---------------------------
# Compute metrics
# ---------------------------
metrics_paligemma = compute_metrics(paligemma_results, lang_for_bertscore="en")
metrics_llava     = compute_metrics(llava_results,     lang_for_bertscore="en")

print("PaliGemma2 Metrics:", metrics_paligemma)
print("LLaVA Metrics:", metrics_llava)

# ---------------------------
# Plot (grouped bars)
# ---------------------------
# choose which metrics to visualize
metric_names = ["E. M.", "BLEU", "BERT", "Acc. ", "Precis. ", "Coverage", "Unknown%"]

paligemma_values = [metrics_paligemma[m] for m in metric_names]
llava_values     = [metrics_llava[m] for m in metric_names]

x = np.arange(len(metric_names))
width = 0.36

fig, ax = plt.subplots(figsize=(4.6, 2.8))
rects1 = ax.bar(x - width/2, llava_values, width, label="LLaVA", color="gray")
rects2 = ax.bar(x + width/2, paligemma_values, width, label="PaliGemma2", color="skyblue")

ax.set_ylabel("Score")
ax.set_xticks(x)
ax.set_xticklabels(metric_names, rotation=15)
ax.set_ylim(0, 1.1)
ax.legend(loc="lower right")

def autolabel(rects, dy=0.0):
    for r in rects:
        h = r.get_height()
        ax.annotate(f"{h:.3f}", xy=(r.get_x() + r.get_width()/2, h + dy),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom")

autolabel(rects1)
autolabel(rects2)

plt.tight_layout()
plt.show()
