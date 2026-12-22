
from pathlib import Path
import csv

# Main dataset directory
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

# Supported file extensions
SUPPORTED_FORMATS = {
    "images": [".jpg", ".jpeg", ".png", ".webp"],
    "videos": [".mp4", ".avi", ".mov", ".mkv"],
    "audio": [".wav", ".mp3", ".flac", ".m4a"]
}

# Create dataset directories
for category, extensions in SUPPORTED_FORMATS.items():
    for label in ["real", "fake"]:
        folder = DATASET_DIR / category / label
        folder.mkdir(parents=True, exist_ok=True)

# Manifest file
metadata_dir = DATASET_DIR / "metadata"
metadata_dir.mkdir(parents=True, exist_ok=True)

manifest_path = metadata_dir / "manifest.csv"

records = []

# Scan dataset folders
for category, extensions in SUPPORTED_FORMATS.items():

    for label in ["real", "fake"]:

        folder = DATASET_DIR / category / label

        for file_path in folder.iterdir():

            if file_path.is_file():

                if file_path.suffix.lower() in extensions:

                    records.append({
                        "modality": category,
                        "filename": file_path.name,
                        "filepath": str(file_path.relative_to(BASE_DIR)),
                        "label": label,
                        "extension": file_path.suffix.lower(),
                        "size_bytes": file_path.stat().st_size
                    })

# Save CSV manifest
fieldnames = [
    "modality",
    "filename",
    "filepath",
    "label",
    "extension",
    "size_bytes"
]

with open(manifest_path, "w", newline="", encoding="utf-8") as csvfile:

    writer = csv.DictWriter(
        csvfile,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(records)

# Display summary
print("\n========== DEEPGUARD AI ==========")
print("       DATASET PREPARATION")
print("==================================")

for category in SUPPORTED_FORMATS:

    real_count = sum(
        1 for item in records
        if item["modality"] == category
        and item["label"] == "real"
    )

    fake_count = sum(
        1 for item in records
        if item["modality"] == category
        and item["label"] == "fake"
    )

    print(f"\n{category.upper()}")
    print(f"Real files : {real_count}")
    print(f"Fake files : {fake_count}")

print("\nTotal files:", len(records))
print("Manifest saved:", manifest_path)
print("\nDataset preparation completed!")
