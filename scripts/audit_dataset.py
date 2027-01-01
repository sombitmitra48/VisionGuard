from pathlib import Path
from collections import defaultdict
import hashlib
import csv

from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = (
    PROJECT_ROOT / "dataset" / "raw" / "mvtec_anomaly_detection"
)

REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

records = []
corrupt_images = []
hash_groups = defaultdict(list)

image_paths = []

# Collect only actual train and test images.
# ground_truth masks are intentionally excluded.
for category_dir in sorted(DATASET_ROOT.iterdir()):
    if not category_dir.is_dir():
        continue

    for split in ["train", "test"]:
        split_dir = category_dir / split

        if not split_dir.exists():
            continue

        for image_path in split_dir.rglob("*"):
            if image_path.is_file() and image_path.suffix.lower() in EXTENSIONS:
                image_paths.append((category_dir.name, image_path))

print(f"Images found: {len(image_paths)}")

for category, path in tqdm(image_paths, desc="Auditing images"):
    relative_path = path.relative_to(DATASET_ROOT)

    # Label from source folder.
    label = 0 if path.parent.name == "good" else 1
    class_name = "normal" if label == 0 else "defective"

    try:
        # Verify image can be decoded.
        with Image.open(path) as img:
            img.verify()

        # SHA256 exact-file duplicate check.
        sha256 = hashlib.sha256()

        with open(path, "rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                sha256.update(chunk)

        file_hash = sha256.hexdigest()

        record = {
            "category": category,
            "class_name": class_name,
            "label": label,
            "source_split": relative_path.parts[1],
            "image_path": str(path.resolve()),
            "sha256": file_hash,
            "status": "OK",
        }

        records.append(record)
        hash_groups[file_hash].append(str(path.resolve()))

    except Exception as error:
        corrupt_images.append({
            "image_path": str(path.resolve()),
            "error": str(error),
        })

# Save full audit manifest.
manifest_path = REPORT_DIR / "raw_image_audit.csv"

with open(manifest_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

# Save exact duplicate groups.
duplicates = [
    {"sha256": file_hash, "image_paths": " | ".join(paths)}
    for file_hash, paths in hash_groups.items()
    if len(paths) > 1
]

duplicate_path = REPORT_DIR / "duplicate_files.csv"

with open(duplicate_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=["sha256", "image_paths"]
    )
    writer.writeheader()
    writer.writerows(duplicates)

# Save corrupt image report.
corrupt_path = REPORT_DIR / "corrupt_images.csv"

with open(corrupt_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=["image_path", "error"]
    )
    writer.writeheader()
    writer.writerows(corrupt_images)

print("\n========== AUDIT SUMMARY ==========")
print("Images discovered:", len(image_paths))
print("Images successfully verified:", len(records))
print("Corrupt images:", len(corrupt_images))
print("Unique SHA256 hashes:", len(hash_groups))
print("Duplicate hash groups:", len(duplicates))
print("Duplicate files involved:", sum(
    len(paths) for paths in hash_groups.values() if len(paths) > 1
))

print("\nReports saved:")
print(manifest_path)
print(duplicate_path)
print(corrupt_path)