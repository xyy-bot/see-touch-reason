# PaliGemma2 TVF and TOFc

| Case | Inputs | Joint label accuracy |
|---|---|---:|
| TVF | GelSight image, state-matched RGB reference, deformation text | 88.98% |
| TOFc | GelSight image, visual prior text, projected force feature | 92.33% |

Both use the same four-field QA target as TOF Full. Fine-tuning uses 2,151 tactile QA examples and 317 RGB localization examples. Evaluation uses the same 626 tactile validation frames as TOF Full.

The TVF RGB reference is matched by object category and state. TOFc uses the saved 64-dimensional VQ-VAE encoder output before quantization. Its trainable linear layer maps the feature into one token after the tactile-image tokens. The adapter saves that layer with the LoRA weights.

## Train and evaluate

Run from the repository root in the PaliGemma2 CUDA environment.

```bash
python -m paligemma2.TVF_TOFc.train --case TVF
python -m paligemma2.TVF_TOFc.train --case TOFc

python -m paligemma2.TVF_TOFc.eval --case TVF
python -m paligemma2.TVF_TOFc.eval --case TOFc
```

By default, training saves the adapter under `checkpoints/<case>/` in this folder, and evaluation loads it from there. Use `--adapter` to evaluate weights saved elsewhere. The original adapters for these two runs are unavailable in this copy.

To reproduce the table from the saved model outputs without loading PaliGemma2, pass the corresponding prediction file to the evaluator.

```bash
python -m paligemma2.TVF_TOFc.eval --case TVF --predictions paligemma2/TVF_TOFc/eval/results/TVF/predictions.jsonl
python -m paligemma2.TVF_TOFc.eval --case TOFc --predictions paligemma2/TVF_TOFc/eval/results/TOFc/predictions.jsonl
```
