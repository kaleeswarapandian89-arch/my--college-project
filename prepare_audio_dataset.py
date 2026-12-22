
from pathlib import Path
import csv

BASE = Path(__file__).resolve().parent

DATA_DIR = BASE / "dataset" / "raw_audio" / "LA"
OUTPUT_DIR = BASE / "dataset" / "metadata"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PARTITIONS = {
    "train": {
        "audio_folder": "ASVspoof2019_LA_train",
        "protocol": "ASVspoof2019.LA.cm.train.trn.txt"
    },
    "val": {
        "audio_folder": "ASVspoof2019_LA_dev",
        "protocol": "ASVspoof2019.LA.cm.dev.trl.txt"
    }
}

records = []

for split, config in PARTITIONS.items():

    audio_dir = (
        DATA_DIR / config["audio_folder"] / "flac"
    )

    protocol_path = (
        DATA_DIR / "ASVspoof2019_LA_cm_protocols"
        / config["protocol"]
    )

    if not audio_dir.exists():
        raise FileNotFoundError(
            f"Audio folder missing: {audio_dir}"
        )

    if not protocol_path.exists():
        raise FileNotFoundError(
            f"Protocol file missing: {protocol_path}"
        )

    found = 0
    missing = 0

    with open(protocol_path, "r") as file:

        for line in file:

            parts = line.strip().split()

            if len(parts) < 5:
                continue

            speaker_id = parts[0]
            filename = parts[1]
            key = parts[-1].lower()

            if key == "bonafide":
                label = "real"

            elif key == "spoof":
                label = "fake"

            else:
                continue

            audio_path = audio_dir / filename

            if not audio_path.exists():
                missing += 1
                continue

            records.append({
                "split": split,
                "speaker_id": speaker_id,
                "filename": filename,
                "filepath": str(audio_path.resolve()),
                "label": label
            })

            found += 1

    print(f"\n{split.upper()} DATASET")
    print("Found:", found)
    print("Missing:", missing)

manifest = OUTPUT_DIR / "audio_manifest.csv"

with open(
    manifest, "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "split",
            "speaker_id",
            "filename",
            "filepath",
            "label"
        ]
    )

    writer.writeheader()
    writer.writerows(records)

print("\n==============================")
print("DEEPGUARD AUDIO DATASET")
print("==============================")
print("Total audio files:", len(records))
print("Manifest:", manifest)
print("Dataset preparation completed!")
