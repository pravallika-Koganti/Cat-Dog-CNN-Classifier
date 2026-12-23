from pathlib import Path
from PIL import Image, UnidentifiedImageError
import random
import shutil
import tensorflow as tf

# Original dataset location
SOURCE_DIR = Path("dataset/raw/PetImages")

# Processed dataset location
OUTPUT_DIR = Path("dataset/processed")

CATEGORIES = ["Cat", "Dog"]

# Reproducible random splitting
RANDOM_SEED = 42


def prepare_dataset():

    random.seed(RANDOM_SEED)

    total_valid = 0
    total_invalid = 0

    # Create train, validation and test folders
    for split in ["train", "validation", "test"]:
        for category in CATEGORIES:
            (OUTPUT_DIR / split / category).mkdir(
                parents=True, exist_ok=True
            )

    for category in CATEGORIES:

        source_folder = SOURCE_DIR / category

        valid_images = []

        print(f"\nProcessing {category} images...")

        # Identify valid images
        for image_path in source_folder.iterdir():

            if not image_path.is_file():
                continue

            try:
                with Image.open(image_path) as img:
                    img.verify()

                with Image.open(image_path) as img:
                    img.convert("RGB").load()

                valid_images.append(image_path)

            except (UnidentifiedImageError, OSError, ValueError):
                total_invalid += 1
                print("Skipping invalid file:", image_path.name)

        random.shuffle(valid_images)

        total_valid += len(valid_images)

        # Calculate split sizes
        total = len(valid_images)

        train_end = int(total * 0.70)
        validation_end = train_end + int(total * 0.15)

        splits = {
            "train": valid_images[:train_end],
            "validation": valid_images[train_end:validation_end],
            "test": valid_images[validation_end:]
        }

        # Copy images into respective folders
        for split_name, images in splits.items():

            destination = OUTPUT_DIR / split_name / category

            for image_path in images:
                shutil.copy2(
                    image_path,
                    destination / image_path.name
                )

            print(f"{split_name}: {len(images)} images")

    print("\n========== DATASET SUMMARY ==========")
    print("Total valid images:", total_valid)
    print("Invalid files skipped:", total_invalid)

    print("\nDataset preparation completed!")

if __name__ == "__main__":
    prepare_dataset()
    import tensorflow as tf
    from pathlib import Path

# Dataset configuration
DATA_DIR = Path("dataset/processed_clean")

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42


def load_datasets():

    # Load training images
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "train",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        seed=SEED
    )

    # Load validation images
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "validation",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        shuffle=False
    )

    # Load testing images
    test_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "test",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        shuffle=False
    )

    return train_ds, val_ds, test_ds


if __name__ == "__main__":

    train_ds, val_ds, test_ds = load_datasets()

    print("\nDataset loading successful!")

    print("Class names:", train_ds.class_names)

    for images, labels in train_ds.take(1):

        print("Image batch shape:", images.shape)
        print("Label batch shape:", labels.shape)