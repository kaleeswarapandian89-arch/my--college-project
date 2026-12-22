
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)

from preprocessing.audio_processing import process_audio


# -----------------------------
# 1. Configuration
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "dataset" / "metadata" / "audio_manifest.csv"
MODEL_DIR = BASE_DIR / "models" / "audio_model"
MODEL_PATH = MODEL_DIR / "best_audio_model.pth"

BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("Using device:", DEVICE)


# -----------------------------
# 2. Dataset
# -----------------------------

class AudioDataset(Dataset):

    def __init__(self, dataframe):
        self.data = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        audio_path = row["filepath"]
        label = 0 if row["label"] == "real" else 1

        mel = process_audio(audio_path)

        # Add channel dimension
        mel = torch.tensor(
            mel,
            dtype=torch.float32
        ).unsqueeze(0)

        return mel, torch.tensor(label, dtype=torch.long)


# -----------------------------
# 3. CNN Architecture
# -----------------------------

class AudioCNN(nn.Module):

    def __init__(self):
        super(AudioCNN, self).__init__()

        self.features = nn.Sequential(

            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# -----------------------------
# 4. Load manifest
# -----------------------------

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Manifest not found: {CSV_PATH}"
    )

df = pd.read_csv(CSV_PATH)

required_columns = {
    "split", "filepath", "label"
}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"CSV must contain columns: {required_columns}"
    )

df["label"] = df["label"].str.lower().str.strip()

df = df[
    df["label"].isin(["real", "fake"])
].copy()

train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"] == "val"].copy()

train_df = train_df[
    train_df["filepath"].apply(lambda path: Path(path).is_file())
]

val_df = val_df[
    val_df["filepath"].apply(lambda path: Path(path).is_file())
]

if train_df.empty or val_df.empty:
    raise ValueError(
        "Training or validation data is empty. "
        "Check your CSV paths and split names."
    )

print("\nTraining samples:", len(train_df))
print("Validation samples:", len(val_df))

print("\nTraining class counts:")
print(train_df["label"].value_counts())


# -----------------------------
# 5. Create DataLoaders
# -----------------------------

train_dataset = AudioDataset(train_df)
val_dataset = AudioDataset(val_df)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# -----------------------------
# 6. Handle class imbalance
# -----------------------------

class_counts = train_df["label"].value_counts()

if len(class_counts) != 2:
    raise ValueError(
        "Training data must contain both real and fake classes."
    )

weights = torch.tensor(
    [
        len(train_df) / (2 * class_counts["real"]),
        len(train_df) / (2 * class_counts["fake"])
    ],
    dtype=torch.float32,
    device=DEVICE
)


# -----------------------------
# 7. Initialize model
# -----------------------------

model = AudioCNN().to(DEVICE)

criterion = nn.CrossEntropyLoss(
    weight=weights
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# -----------------------------
# 8. Training loop
# -----------------------------

best_f1 = -1.0

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for features, labels in train_loader:

        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(features)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    train_accuracy = 100 * correct / total
    average_loss = total_loss / len(train_loader)


    # -------------------------
    # Validation
    # -------------------------

    model.eval()

    actual = []
    predicted = []
    val_loss = 0.0

    with torch.no_grad():

        for features, labels in val_loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(features)

            loss = criterion(outputs, labels)
            val_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            actual.extend(labels.cpu().numpy())
            predicted.extend(predictions.cpu().numpy())

    val_f1 = f1_score(
        actual,
        predicted,
        average="macro",
        zero_division=0
    )

    val_accuracy = (
        100 * np.mean(
            np.array(actual) == np.array(predicted)
        )
    )

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Training Loss: {average_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss / len(val_loader):.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")
    print(f"Validation Macro F1: {val_f1:.4f}")


    # Save best model based on validation F1

    if val_f1 > best_f1:

        best_f1 = val_f1

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_to_idx": {
                    "real": 0,
                    "fake": 1
                },
                "sample_rate": 16000,
                "duration": 4
            },
            MODEL_PATH
        )

        print("Best model saved!")


# -----------------------------
# 9. Final validation report
# -----------------------------

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

actual = []
predicted = []

with torch.no_grad():

    for features, labels in val_loader:

        outputs = model(features.to(DEVICE))

        predictions = outputs.argmax(dim=1)

        actual.extend(labels.numpy())
        predicted.extend(predictions.cpu().numpy())

print("\nFinal Validation Report")

print(
    classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["Real", "Fake"],
        zero_division=0
    )
)

print("Confusion Matrix:")
print(confusion_matrix(actual, predicted))

print("\nAudio model training completed.")
print("Saved model:", MODEL_PATH)
