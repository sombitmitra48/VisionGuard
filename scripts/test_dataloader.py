
import torch

from src.dataset import (
    create_datasets,
    create_dataloaders,
    CLASS_TO_LABEL,
    IMAGE_SIZE,
    BATCH_SIZE,
)


def main():

    print("\n========== VISIONGUARD DAY 2 TEST ==========")

    # ------------------------------------------
    # 1. CREATE DATASETS
    # ------------------------------------------

    train_dataset, val_dataset, test_dataset = (
        create_datasets()
    )

    print("\n1. DATASET SIZES")

    print("Training:", len(train_dataset))
    print("Validation:", len(val_dataset))
    print("Testing:", len(test_dataset))

    assert len(train_dataset) == 3747
    assert len(val_dataset) == 803
    assert len(test_dataset) == 804

    print("Dataset size verification: PASSED")


    # ------------------------------------------
    # 2. VERIFY LABEL MAPPING
    # ------------------------------------------

    print("\n2. CLASS MAPPING")

    print(CLASS_TO_LABEL)

    assert CLASS_TO_LABEL["normal"] == 0
    assert CLASS_TO_LABEL["defective"] == 1

    print("Label mapping verification: PASSED")


    # ------------------------------------------
    # 3. VERIFY CLASS DISTRIBUTION
    # ------------------------------------------

    print("\n3. CLASS DISTRIBUTION")

    expected_counts = {
        "Train": {0: 2867, 1: 880},
        "Validation": {0: 611, 1: 192},
        "Test": {0: 618, 1: 186},
    }

    datasets_to_check = {
        "Train": train_dataset,
        "Validation": val_dataset,
        "Test": test_dataset,
    }

    for name, dataset in datasets_to_check.items():

        counts = {
            0: dataset.targets.count(0),
            1: dataset.targets.count(1)
        }

        print(f"\n{name}")
        print("Normal:", counts[0])
        print("Defective:", counts[1])

        assert counts == expected_counts[name]

    print("\nClass distribution verification: PASSED")


    # ------------------------------------------
    # 4. CREATE DATALOADERS
    # ------------------------------------------

    print("\n4. CREATING DATALOADERS")

    train_loader, val_loader, test_loader = (
        create_dataloaders()
    )

    print("Train batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Test batches:", len(test_loader))

    assert len(train_loader) == 118
    assert len(val_loader) == 26
    assert len(test_loader) == 26

    print("DataLoader creation: PASSED")


    # ------------------------------------------
    # 5. VERIFY BATCH SHAPE AND DATA TYPES
    # ------------------------------------------

    print("\n5. VERIFYING TRAINING BATCH")

    images, labels = next(iter(train_loader))

    print("Image shape:", images.shape)
    print("Label shape:", labels.shape)
    print("Image dtype:", images.dtype)
    print("Label dtype:", labels.dtype)

    assert images.shape == (
        BATCH_SIZE,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    assert labels.shape == (BATCH_SIZE,)

    assert images.dtype == torch.float32
    assert labels.dtype == torch.int64

    assert torch.isfinite(images).all()

    assert set(labels.tolist()).issubset({0, 1})

    print("Training batch verification: PASSED")


    # ------------------------------------------
    # 6. VERIFY VALIDATION AND TEST BATCHES
    # ------------------------------------------

    print("\n6. VERIFYING EVALUATION BATCHES")

    for name, loader in [
        ("Validation", val_loader),
        ("Test", test_loader)
    ]:

        batch_images, batch_labels = next(iter(loader))

        print(f"\n{name}")
        print("Image shape:", batch_images.shape)
        print("Label shape:", batch_labels.shape)

        assert batch_images.shape[1:] == (
            3,
            IMAGE_SIZE,
            IMAGE_SIZE
        )

        assert batch_images.dtype == torch.float32
        assert batch_labels.dtype == torch.int64

        assert torch.isfinite(batch_images).all()

    print("\nEvaluation batch verification: PASSED")


    # ------------------------------------------
    # 7. FINAL RESULT
    # ------------------------------------------

    print("\n============================================")
    print("ALL DAY 2 DATALOADER TESTS PASSED")
    print("============================================")


if __name__ == "__main__":

    main()