
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "dataset" / "processed"

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 0

RANDOM_SEED = 42


# ==================================================
# 2. CLASS LABEL CONFIGURATION
# ==================================================

# Our project-wide label convention:
# Normal = 0
# Defective = 1

CLASS_TO_LABEL = {
    "normal": 0,
    "defective": 1,
}

LABEL_TO_CLASS = {
    0: "normal",
    1: "defective",
}


# ==================================================
# 3. IMAGENET NORMALIZATION
# ==================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]

IMAGENET_STD = [0.229, 0.224, 0.225]


# ==================================================
# 4. TRAINING TRANSFORMATIONS
# ==================================================

train_transforms = transforms.Compose([

    # Resize image to 224 x 224
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    # Small rotation
    transforms.RandomRotation(
        degrees=5,
        fill=(255, 255, 255)
    ),

    # Mild brightness and contrast variation
    transforms.ColorJitter(
        brightness=0.10,
        contrast=0.10
    ),

    # Convert image to PyTorch tensor
    transforms.ToTensor(),

    # Apply ImageNet normalization
    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )

])


# ==================================================
# 5. VALIDATION AND TEST TRANSFORMATIONS
# ==================================================

eval_transforms = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )

])

def get_eval_transform():
    """
    Return the evaluation transformation pipeline
    for single-image inference.
    """
    return eval_transforms

# ==================================================
# 6. CUSTOM DATASET CLASS
# ==================================================

class VisionGuardDataset(Dataset):

    def __init__(self, root_dir, transform=None):

        self.root_dir = Path(root_dir)

        self.transform = transform

        if not self.root_dir.exists():

            raise FileNotFoundError(
                f"Dataset directory not found: {self.root_dir}"
            )

        # ImageFolder automatically loads images
        # and assigns alphabetical class indices.

        self.dataset = datasets.ImageFolder(
            root=str(self.root_dir)
        )

        expected_classes = {"normal", "defective"}

        if set(self.dataset.classes) != expected_classes:

            raise ValueError(
                f"Unexpected classes: {self.dataset.classes}"
            )

        # ImageFolder sorts alphabetically:
        # defective = 0
        # normal = 1

        self.original_class_mapping = (
            self.dataset.class_to_idx
        )

        # Remap labels to our project convention.
        self.targets = []

        for _, original_label in self.dataset.samples:

            class_name = self.dataset.classes[
                original_label
            ]

            project_label = CLASS_TO_LABEL[class_name]

            self.targets.append(project_label)

    def __len__(self):

        return len(self.dataset)

    def __getitem__(self, index):

        image, original_label = self.dataset[index]

        # Recover the original class name.
        class_name = self.dataset.classes[
            original_label
        ]

        # Convert ImageFolder label to project label.
        label = CLASS_TO_LABEL[class_name]

        # Ensure RGB format.
        image = image.convert("RGB")

        # Apply the selected transformations.
        if self.transform is not None:

            image = self.transform(image)

        return image, label


# ==================================================
# 7. CREATE DATASETS
# ==================================================

def create_datasets():

    train_dataset = VisionGuardDataset(
        root_dir=DATASET_DIR / "train",
        transform=train_transforms
    )

    val_dataset = VisionGuardDataset(
        root_dir=DATASET_DIR / "val",
        transform=eval_transforms
    )

    test_dataset = VisionGuardDataset(
        root_dir=DATASET_DIR / "test",
        transform=eval_transforms
    )

    return (
        train_dataset,
        val_dataset,
        test_dataset
    )


# ==================================================
# 8. CREATE DATALOADERS
# ==================================================

def create_dataloaders():

    train_dataset, val_dataset, test_dataset = (
        create_datasets()
    )

    # Reproducible training shuffle.
    generator = torch.Generator()

    generator.manual_seed(RANDOM_SEED)

    # Enable pinned memory when CUDA is available.
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        drop_last=False,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        drop_last=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        drop_last=False
    )

    return (
        train_loader,
        val_loader,
        test_loader
    )