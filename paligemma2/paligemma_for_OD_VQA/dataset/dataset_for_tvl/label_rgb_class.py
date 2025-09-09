import csv
from pathlib import Path

root = Path("rgb_img")
output_csv = Path("rgb_class.csv")

with output_csv.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["class", "filename"])
    for class_dir in root.iterdir():
        if class_dir.is_dir():
            class_name = class_dir.name
            for img in sorted(class_dir.glob("*")):
                if img.suffix.lower() in [".jpg", ".png", ".jpeg"]:
                    writer.writerow([class_name, f"rgb_img/{img.name}"])

print(f"✅ 已生成 {output_csv}")
