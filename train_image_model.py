import argparse
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.datasets import ImageFolder


BASE_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224


def build_transforms():
    normalize = transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    )
    return {
        "train": transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]),
        "val": transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            normalize,
        ]),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train the DeepGuard image classifier."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=BASE_DIR / "dataset" / "images",
        help="Folder containing train/real, train/fake, val/real, and val/fake.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Initialize ResNet18 with torchvision weights (downloads weights if needed).",
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs and batch-size must be positive; learning-rate must be greater than zero.")

    transforms_by_split = build_transforms()
    datasets = {
        split: ImageFolder(
            args.data_dir / split,
            transform=transforms_by_split[split],
        )
        for split in ("train", "val")
    }
    test_dir = args.data_dir / "test"
    if test_dir.is_dir():
        datasets["test"] = ImageFolder(
            test_dir,
            transform=transforms_by_split["val"],
        )
    expected_classes = {"fake", "real"}
    for split, dataset in datasets.items():
        if set(dataset.classes) != expected_classes:
            raise ValueError(
                f"{args.data_dir / split} must contain exactly the 'fake' and 'real' class folders."
            )
    if datasets["train"].class_to_idx != datasets["val"].class_to_idx:
        raise ValueError("Training and validation folders must use the same class mapping.")
    if "test" in datasets and datasets["train"].class_to_idx != datasets["test"].class_to_idx:
        raise ValueError("Training and test folders must use the same class mapping.")

    train_loader = DataLoader(
        datasets["train"],
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        datasets["val"],
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = (
        DataLoader(
            datasets["test"],
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        )
        if "test" in datasets
        else None
    )

    weights = models.ResNet18_Weights.DEFAULT if args.pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(datasets["train"].classes))
    model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    model_path = BASE_DIR / "models" / "image_model" / "best_image_model.pth"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0

    print(f"Using device: {DEVICE}")
    print(f"Class mapping: {datasets['train'].class_to_idx}")
    print(f"Training images: {len(datasets['train'])}")
    print(f"Validation images: {len(datasets['val'])}")

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        actual = []
        predicted = []
        with torch.no_grad():
            for images, labels in val_loader:
                outputs = model(images.to(DEVICE))
                predicted.extend(outputs.argmax(dim=1).cpu().tolist())
                actual.extend(labels.tolist())

        val_f1 = f1_score(actual, predicted, average="macro", zero_division=0)
        val_accuracy = sum(
            actual_label == predicted_label
            for actual_label, predicted_label in zip(actual, predicted)
        ) / len(actual)
        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"train loss {train_loss / len(train_loader):.4f} | "
            f"val accuracy {val_accuracy:.4f} | val macro F1 {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_to_idx": datasets["train"].class_to_idx,
                },
                model_path,
            )
            print(f"Saved best checkpoint: {model_path}")

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    evaluation_loader = test_loader if test_loader is not None else val_loader
    evaluation_name = "test" if test_loader is not None else "validation"
    actual = []
    predicted = []
    with torch.inference_mode():
        for images, labels in evaluation_loader:
            outputs = model(images.to(DEVICE))
            predicted.extend(outputs.argmax(dim=1).cpu().tolist())
            actual.extend(labels.tolist())

    class_to_idx = datasets["train"].class_to_idx
    class_order = [class_to_idx["fake"], class_to_idx["real"]]
    print(f"\nFinal {evaluation_name} metrics for best checkpoint:")
    print(
        classification_report(
            actual,
            predicted,
            labels=class_order,
            target_names=["fake", "real"],
            zero_division=0,
        )
    )
    print("Confusion matrix (rows=true, columns=predicted; fake, real):")
    print(confusion_matrix(actual, predicted, labels=class_order))
    if test_loader is None:
        print(
            "No held-out test split was found; these metrics are validation "
            "metrics, not independent test results."
        )


if __name__ == "__main__":
    main()
