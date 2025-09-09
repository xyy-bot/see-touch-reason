# make_vqa_json.py
import os, json, csv, random

# ========= CONFIG =========
tactile_root = "./tac_img/validation"        # your tactile folders root (e.g. empty_cola_can_0/, real_banana_1/, ...)
rgb_csv      = "rgb_class.csv"  # CSV with columns: class,label,dict  (dict like 'rgb_img/image_051.jpg')
out_json     = "dataset_valid_tvl.json"  # final VQA-style JSON (list)
seed         = 42               # for reproducibility; set to None to make it fully random

# If you want to *synthetically name* paths like images_rgb/image_106_rgb.jpg,
# turn this ON and configure the patterns. Otherwise leave False to use real paths.
use_template_names = False
rgb_template      = "images_rgb/image_{:06d}_rgb.jpg"
tactile_template  = "images_tac/image_{:06d}_tac.jpg"
# =========================

if seed is not None:
    random.seed(seed)

# --- description / prompt text (reusing your earlier logic) ---
description = {
    "full_water_bottle": "smooth, no bumps, no texture, it is full.",
    "empty_water_bottle": "smooth, no bumps, no texture, it is empty.",
    "empty_cola_can": "smooth, no bumps, no texture, it is empty.",
    "full_cola_can": "smooth, no bumps, no texture, it is full.",
    "fake_banana": "smooth, a rising edge, no texture, it is fake.",
    "real_banana": "slightly rough, sparse dimples, no texture, it is real.",
    "fake_cucumber": "smooth, slightly bumpy, no texture, it is fake.",
    "real_cucumber": "rough, uneven, a few grooves, it is real.",
    "fake_eggplant": "sparse dots, uneven, not texture, it is fake.",
    "real_eggplant": "smooth, uniform, no texture, it is real.",
    "fake_garlic": "rough, dense groove, directional ridges, it is fake.",
    "real_garlic": "mostly smooth, no bumps, few small ridges, it is real.",
    "fake_green_bell_pepper": "mostly smooth, a few small dimples, no texture, it is fake.",
    "real_green_bell_pepper": "smooth, no bumps, wrinkled texture, it is real.",
    "fake_lemon": "rough, highly bumpy, many grainy dots, it is fake.",
    "real_lemon": "rough, evenly distributed bumps, grid-like texture, it is real.",
    "fake_potato": "smooth, no bumps, no texture, it is fake.",
    "real_potato": "rough, small indentations, wrinkled texture, it is real.",
    "fake_red_bell_pepper": "mostly smooth, no bumps, no texture, it is fake.",
    "real_red_bell_pepper": "smooth, a few small dots, wrinkled texture, it is real.",
    "fake_tomato": "mostly smooth, uneven, a few sparse dots, it is fake.",
    "real_tomato": "smooth, uniform, no texture, it is real."
}
deformation_mapping = {
    "empty": "irregular deformation",
    "full": "minimal deformation",
    "real": "minimal deformation",
    "fake": "minimal deformation"
}

def parse_folder_name(folder_name: str):
    """
    'real_potato_1' -> ('real','potato')
    'empty_cola_can_0' -> ('empty','cola can')
    """
    toks = folder_name.split("_")
    if toks and toks[-1].isdigit():
        toks = toks[:-1]
    authenticity = toks[0].lower()
    class_label = " ".join(toks[1:]).lower()
    return authenticity, class_label

# --- load RGB csv into (class,label)->list of rgb paths ---
rgb_pool = {}
with open(rgb_csv, "r", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        c = row["class"].strip().lower()
        l = row["label"].strip().lower()
        p = row["dict"].strip()  # e.g. 'rgb_img/image_051.jpg'
        rgb_pool.setdefault((c, l), []).append(p)

items = []
counter = 0

for folder in sorted(os.listdir(tactile_root)):
    folder_path = os.path.join(tactile_root, folder)
    if not os.path.isdir(folder_path):
        continue

    authenticity, class_label = parse_folder_name(folder)

    # text building
    desc_key = f"{authenticity}_{class_label.replace(' ', '_')}"
    suffix_text = description.get(desc_key, "No description available.")
    deformation = deformation_mapping.get(authenticity, "unknown deformation")
    if authenticity == "full" and class_label == "water bottle":
        deformation = "slightly deformation"

    if authenticity in ["empty", "full"]:
        human_prompt = (f"<image>\nDescribe the tactile image for {class_label} regarding surface property, "
                        f"and tell me if it's full or empty. ")
    elif authenticity in ["real", "fake"]:
        human_prompt = (f"<image>\nDescribe the tactile image for {class_label} regarding surface property,  "
                        f"and tell me if it's real or fake.")
    else:
        human_prompt = (f"<image>\nDescribe the tactile image for {class_label} and tell me it's {authenticity}. ")

    # tactile jpgs in this folder
    tac_files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith(".jpg")])

    # RGB pool for this (class,label); random choose per tactile
    pool = rgb_pool.get((class_label, authenticity), None)

    for fname in tac_files:
        counter += 1
        # ids like 000000000106
        _id = f"{counter:012d}"

        # paths
        tac_rel = os.path.join(folder, fname)                       # pass-through tactile path
        rgb_rel = random.choice(pool) if pool else None             # random RGB if available

        if use_template_names:
            # synthetic naming only (does NOT move/rename files)
            image_path   = rgb_template.format(counter)
            tactile_path = tactile_template.format(counter)
        else:
            image_path   = rgb_rel
            tactile_path = tac_rel

        item = {
            "id": _id,
            "image": image_path,          # RGB path (can be None if missing)
            "tactile": f"tac_img/validation/{tactile_path}",      # tactile path
            "conversations": [
                {"from": "human", "value": human_prompt},
                {"from": "gpt",   "value": suffix_text}
            ]
        }
        items.append(item)

# write a single JSON (not jsonl)
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(items, f, ensure_ascii=False, indent=2)

print(f"✅ Wrote {len(items)} items to {out_json}")
