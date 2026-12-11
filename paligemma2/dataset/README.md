# PaliGemma2 data

- `od/raw/` contains the RGB images and box annotations. `od/processed/` contains the exported images and visual-prior QA, with 317 training and 60 validation examples.
- `vqa/raw/` contains the two batches of GelSight videos. `vqa/processed/images/` contains the selected frames. The six modes share these frames and each have 2,151 training and 626 validation examples.

Run the original label conversions from the repository root.

```bash
python paligemma2/dataset/od/build_labels.py
python paligemma2/dataset/vqa/build_labels.py
```

Paths in the JSONL records are relative to the file containing them. The tactile split is by grasp, so frames from one grasp stay in one split. The `trial_id` includes the collection batch.

| Mode | Prompt inputs | Target answer |
|---|---|---|
| `T_D` | Tactile image | Surface description |
| `T_DC` | Tactile image | Surface description and state |
| `TO_D` | Tactile image and visual prior | Surface description |
| `TO_DC` | Tactile image and visual prior | Surface description and state |
| `TOF_DC` | Tactile image, visual prior and deformation cue | Surface description and state |
| `TOF_FULL` | Tactile image, visual prior and deformation cue | Surface description, state, final label and short reason |
