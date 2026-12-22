
from pathlib import Path
import random
import shutil

BASE = Path(__file__).resolve().parent
RAW = BASE / "dataset" / "raw"
OUTPUT = BASE / "dataset" / "images"

random.seed(42)

CLASSES = {
    "Au": "real",
    "Tp": "fake"
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif"}

for source_name, label in CLASSES.items():

    source = RAW / source_name

    if not source.exists():
        raise FileNotFoundError(
            f"Missing folder: {source}"
        )

    files = [
        f for f in source.rglob("*")
        if f.is_file() and f.suffix.lower() in EXTENSIONS
    ]

    random.shuffle(files)

    total = len(files)
    train_end = int(total * 0.70)
    val_end = int(total * 0.85)

    splits = {
        "train": files[:train_end],
        "val": files[train_end:val_end],
        "test": files[val_end:]
    }

    for split_name, split_files in splits.items():

        destination = OUTPUT / split_name / label
        destination.mkdir(parents=True, exist_ok=True)

        for index, file in enumerate(split_files):

            new_name = f"{source_name}_{index}_{file.name}"

            shutil.copy2(
                file,
                destination / new_name
            )

        print(
            f"{split_name} | {label}: "
            f"{len(split_files)} images"
        )

print("\nDataset splitting completed!")
