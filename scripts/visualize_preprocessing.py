
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image

from src.dataset import (
    DATASET_DIR,
    train_transforms,
    eval_transforms,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


# ==========================================
# 1. OUTPUT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "plots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "preprocessing_examples.png"


# ==========================================
# 2. DENORMALIZATION FUNCTION
# ==========================================

def denormalize(image_tensor):

    mean = torch.tensor(
        IMAGENET_MEAN
    ).view(3, 1, 1)

    std = torch.tensor(
        IMAGENET_STD
    ).view(3, 1, 1)

    image_tensor = image_tensor * std + mean

    image_tensor = image_tensor.clamp(0, 1)

    return image_tensor.permute(1, 2, 0).numpy()


# ==========================================
# 3. GET SAMPLE IMAGES
# ==========================================

normal_dir = DATASET_DIR / "train" / "normal"

defective_dir = DATASET_DIR / "train" / "defective"

normal_images = sorted(normal_dir.glob("*"))

defective_images = sorted(defective_dir.glob("*"))

if not normal_images or not defective_images:

    raise FileNotFoundError(
        "Normal or defective sample images not found."
    )

samples = [
    ("Normal", normal_images[0]),
    ("Defective", defective_images[0])
]


# ==========================================
# 4. GENERATE VISUALIZATION
# ==========================================

fig, axes = plt.subplots(
    2,
    4,
    figsize=(14, 7)
)

for row, (class_name, image_path) in enumerate(samples):

    with Image.open(image_path) as image:

        image = image.convert("RGB")

        # Evaluation preprocessing
        evaluation_image = eval_transforms(image)

        # Two independently augmented versions
        augmented_image_1 = train_transforms(image)
        augmented_image_2 = train_transforms(image)

    images = [
        evaluation_image,
        augmented_image_1,
        augmented_image_2
    ]

    titles = [
        "Resized + Normalized",
        "Training Augmentation 1",
        "Training Augmentation 2"
    ]

    axes[row, 0].imshow(image.resize((224, 224)))

    axes[row, 0].set_title("Original RGB")

    for col, (tensor, title) in enumerate(
        zip(images, titles),
        start=1
    ):

        axes[row, col].imshow(
            denormalize(tensor)
        )

        axes[row, col].set_title(title)

    for col in range(4):

        axes[row, col].axis("off")

    axes[row, 0].set_ylabel(
        class_name,
        fontsize=12
    )


fig.suptitle(
    "VisionGuard - Image Preprocessing Examples",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    OUTPUT_FILE,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("Preprocessing visualization generated.")
print("Saved at:", OUTPUT_FILE)