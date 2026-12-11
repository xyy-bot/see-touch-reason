# Grasp-force data

`raw/` holds the original force recordings. `processed/` holds the time-force crops and fixed splits, with 48 training and 235 validation sequences. Label IDs 0–3 mean irregular, minimal, slight and uniform deformation.

Regenerate the labels for the processed sequences from the repository root.

```bash
python vqvae_for_force/dataset/build_labels.py
```
