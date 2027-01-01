
from pathlib import Path
import shutil

import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"

AUDIT_FILE = REPORT_DIR / "raw_image_audit.csv"

RANDOM_SEED = 42

CLASS_NAMES = {
    0: "normal",
    1: "defective",
}

SPLITS = ["train", "val", "test"]


# --------------------------------------------------
# 2. LOAD AND VALIDATE AUDIT MANIFEST
# --------------------------------------------------

if not AUDIT_FILE.exists():
    raise FileNotFoundError(
        f"Audit manifest not found: {AUDIT_FILE}"
    )

df = pd.read_csv(AUDIT_FILE)

required_columns = {
    "category",
    "class_name",
    "label",
    "image_path",
    "sha256",
    "status",
}

missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing columns in audit manifest: {missing_columns}"
    )

if len(df) != 5354:
    raise ValueError(
        f"Expected 5354 images, found {len(df)}"
    )

if not (df["status"] == "OK").all():
    raise ValueError("Some images failed the integrity audit.")

if df["sha256"].duplicated().any():
    raise ValueError(
        "Duplicate images detected. Resolve duplicates before splitting."
    )

if set(df["label"].unique()) != {0, 1}:
    raise ValueError("Both binary classes must be present.")

if df["image_path"].duplicated().any():
    raise ValueError("Repeated source image paths detected.")

if not df["image_path"].map(
    lambda p: Path(p).is_file()
).all():
    raise FileNotFoundError(
        "At least one source image is missing."
    )

if not (
    df["class_name"]
    == df["label"].map(CLASS_NAMES)
).all():
    raise ValueError("Class names and labels do not match.")

if df["category"].nunique() != 15:
    raise ValueError("Expected all 15 MVTec categories.")

print("Audit manifest validation passed.")


# --------------------------------------------------
# 3. CATEGORY-AWARE STRATIFICATION
# --------------------------------------------------

# Each category/class combination becomes a stratum.
# Example: bottle_0, bottle_1, cable_0, cable_1.

df["stratum"] = (
    df["category"].astype(str)
    + "_"
    + df["label"].astype(str)
)

stratum_counts = df["stratum"].value_counts()

if (stratum_counts < 3).any():
    raise ValueError(
        "A category/class group has fewer than 3 images."
    )

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=RANDOM_SEED,
    stratify=df["stratum"],
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=RANDOM_SEED,
    stratify=temp_df["stratum"],
)

train_df = train_df.copy()
val_df = val_df.copy()
test_df = test_df.copy()

train_df["split"] = "train"
val_df["split"] = "val"
test_df["split"] = "test"

split_df = pd.concat(
    [train_df, val_df, test_df],
    ignore_index=True,
)

# Remove temporary helper column.
split_df.drop(columns=["stratum"], inplace=True)

print("\nSplit counts:")
print(split_df["split"].value_counts())


# --------------------------------------------------
# 4. VERIFY SPLIT INTEGRITY BEFORE COPYING
# --------------------------------------------------

source_sets = {
    split: set(group["image_path"])
    for split, group in split_df.groupby("split")
}

assert source_sets["train"].isdisjoint(source_sets["val"])
assert source_sets["train"].isdisjoint(source_sets["test"])
assert source_sets["val"].isdisjoint(source_sets["test"])

assert len(split_df) == len(df)
assert split_df["sha256"].nunique() == len(split_df)

for split in SPLITS:
    subset = split_df[split_df["split"] == split]

    assert set(subset["label"].unique()) == {0, 1}
    assert subset["category"].nunique() == 15

print("\nSplit integrity checks passed.")


# --------------------------------------------------
# 5. PREPARE OUTPUT DIRECTORIES
# --------------------------------------------------

# Only remove the three generated split folders.
# Raw dataset and other processed files are preserved.

for split in SPLITS:
    target_dir = PROCESSED_DIR / split

    if target_dir.exists():
        shutil.rmtree(target_dir)

    for class_name in CLASS_NAMES.values():
        (target_dir / class_name).mkdir(
            parents=True,
            exist_ok=True,
        )


# --------------------------------------------------
# 6. COPY IMAGES INTO IMAGEFOLDER STRUCTURE
# --------------------------------------------------

processed_paths = []

for row in tqdm(
    split_df.itertuples(index=False),
    total=len(split_df),
    desc="Copying dataset",
):
    source = Path(row.image_path)

    category = str(row.category)
    source_split = str(row.source_split)
    source_parent = source.parent.name

    class_name = CLASS_NAMES[int(row.label)]

    # Prefix filenames to avoid collisions between categories
    # and source folders.
    filename = (
        f"{category}__{source_split}__"
        f"{source_parent}__{source.name}"
    )

    destination = (
        PROCESSED_DIR
        / row.split
        / class_name
        / filename
    )

    shutil.copy2(source, destination)

    processed_paths.append(
        str(destination.relative_to(PROJECT_ROOT))
    )

split_df["processed_path"] = processed_paths


# --------------------------------------------------
# 7. SAVE FINAL MANIFEST
# --------------------------------------------------

manifest_path = REPORT_DIR / "dataset_manifest.csv"

split_df.to_csv(manifest_path, index=False)


# --------------------------------------------------
# 8. SAVE DISTRIBUTION SUMMARIES
# --------------------------------------------------

summary = (
    split_df.groupby(["split", "class_name", "label"])
    .size()
    .reset_index(name="image_count")
)

summary_path = REPORT_DIR / "dataset_split_summary.csv"
summary.to_csv(summary_path, index=False)

category_summary = (
    split_df.groupby(
        ["split", "category", "class_name"]
    )
    .size()
    .unstack(fill_value=0)
    .reset_index()
)

category_summary_path = (
    REPORT_DIR / "category_split_summary.csv"
)

category_summary.to_csv(
    category_summary_path,
    index=False,
)


# --------------------------------------------------
# 9. FINAL VERIFICATION
# --------------------------------------------------

missing_processed = [
    path for path in processed_paths
    if not (PROJECT_ROOT / path).is_file()
]

assert not missing_processed, (
    f"{len(missing_processed)} processed images are missing."
)

print("\n========== FINAL DATASET SUMMARY ==========")

print("Total images:", len(split_df))

for split in SPLITS:
    subset = split_df[split_df["split"] == split]

    normal_count = int((subset["label"] == 0).sum())
    defective_count = int((subset["label"] == 1).sum())

    print(f"\n{split.upper()}")
    print("Total:", len(subset))
    print("Normal:", normal_count)
    print("Defective:", defective_count)
    print("Categories:", subset["category"].nunique())

print("\nAll processed files verified.")
print("Category-aware split completed successfully.")

print("\nReports generated:")
print(manifest_path)
print(summary_path)
print(category_summary_path)