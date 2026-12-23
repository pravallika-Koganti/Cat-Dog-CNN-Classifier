from pathlib import Path
from PIL import Image

SOURCE_DIR = Path("dataset/processed")
OUTPUT_DIR = Path("dataset/processed_clean")

SPLITS = ["train", "validation", "test"]
CATEGORIES = ["Cat", "Dog"]


def clean_dataset():

    converted = 0
    skipped = 0

    for split in SPLITS:
        for category in CATEGORIES:

            source_folder = SOURCE_DIR / split / category
            output_folder = OUTPUT_DIR / split / category

            output_folder.mkdir(parents=True, exist_ok=True)

            print(f"\nChecking {split}/{category}...")

            for image_path in source_folder.iterdir():

                if not image_path.is_file():
                    continue

                output_path = output_folder / (
                    image_path.stem + ".jpg"
                )

                try:
                    with Image.open(image_path) as img:
                        img.load()
                        clean_image = img.convert("RGB")

                        clean_image.save(
                            output_path,
                            format="JPEG",
                            quality=95
                        )

                    converted += 1

                except Exception as error:

                    if output_path.exists():
                        output_path.unlink()

                    skipped += 1
                    print("Skipping:", image_path.name)

    print("\n========== CLEANING SUMMARY ==========")
    print("Images converted:", converted)
    print("Images skipped:", skipped)
    print("Clean dataset location:", OUTPUT_DIR)


if __name__ == "__main__":
    clean_dataset()