from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from transformers import AutoImageProcessor, SiglipForImageClassification

from model_store import MODEL_CONFIGS, has_custom_model, has_pretrained_model


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = MODEL_CONFIGS["image"]["checkpoint"]
PRETRAINED_MODEL_DIR = MODEL_CONFIGS["image"]["directory"]
MIN_CLASS_SCORE = 65.0

CUSTOM_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
])


def extract_largest_face(image):
    classifier = getattr(cv2, "CascadeClassifier", None)
    if classifier is None:
        return image.convert("RGB"), False

    rgb_image = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    cascade_path = str(
        Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    )
    detector = classifier(cascade_path)
    if detector.empty():
        raise RuntimeError("The local face detector could not be loaded.")

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(48, 48),
    )
    if len(faces) == 0:
        raise ValueError(
            "No face was detected. This baseline is designed for face imagery."
        )

    x, y, width, height = max(faces, key=lambda face: face[2] * face[3])
    margin_x = int(width * 0.18)
    margin_y = int(height * 0.18)
    left = max(0, x - margin_x)
    top = max(0, y - margin_y)
    right = min(rgb_image.shape[1], x + width + margin_x)
    bottom = min(rgb_image.shape[0], y + height + margin_y)
    return Image.fromarray(rgb_image[top:bottom, left:right]), True


@lru_cache(maxsize=1)
def load_model():
    if has_custom_model("image"):
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        idx_to_class = {
            index: label.casefold()
            for label, index in checkpoint["class_to_idx"].items()
        }
        if set(idx_to_class) != {0, 1} or set(idx_to_class.values()) != {
            "real",
            "fake",
        }:
            raise RuntimeError(
                "The custom image checkpoint must map exactly two classes: "
                "'real' and 'fake'."
            )
        model.to(DEVICE)
        model.eval()
        return "custom", model, None, idx_to_class

    if not has_pretrained_model("image"):
        raise FileNotFoundError(
            "The image model is not installed. Run 'python download_models.py'."
        )

    processor = AutoImageProcessor.from_pretrained(
        PRETRAINED_MODEL_DIR,
        local_files_only=True,
        use_fast=False,
    )
    model = SiglipForImageClassification.from_pretrained(
        PRETRAINED_MODEL_DIR,
        local_files_only=True,
        use_safetensors=True,
    )
    model.to(DEVICE)
    model.eval()
    idx_to_class = {
        int(index): label.casefold()
        for index, label in model.config.id2label.items()
    }
    if set(idx_to_class.values()) != {"real", "fake"}:
        raise RuntimeError("The installed image model has an unsupported label map.")
    return "pretrained", model, processor, idx_to_class


def predict_pil_image(image):
    model_type, model, processor, idx_to_class = load_model()
    image = image.convert("RGB")
    face_cropped = False

    if model_type == "custom":
        inputs = CUSTOM_TRANSFORM(image).unsqueeze(0).to(DEVICE)
        with torch.inference_mode():
            logits = model(inputs)
    else:
        inputs = processor(images=image, return_tensors="pt")
        inputs = {
            name: tensor.to(DEVICE)
            for name, tensor in inputs.items()
        }
        with torch.inference_mode():
            logits = model(**inputs).logits

    probabilities = torch.softmax(logits, dim=1)[0]
    predicted_index = int(probabilities.argmax().item())
    top_score = probabilities[predicted_index].item() * 100
    prediction = (
        idx_to_class[predicted_index]
        if top_score >= MIN_CLASS_SCORE
        else "uncertain"
    )
    if model_type == "pretrained":
        note = (
            "Public synthetic/deepfake image baseline analyzed the full image "
            "using its bundled image processor; performance outside its "
            "training domain is uncertain."
        )
    else:
        note = "Custom image model estimate; not proof of authenticity."
    if top_score < MIN_CLASS_SCORE:
        note += (
            f" Top-class score is below the {MIN_CLASS_SCORE:.0f}% abstention "
            "threshold, so this result is unverified."
        )
    return {
        "prediction": prediction,
        "scores": {
            idx_to_class[index]: round(
                probabilities[index].item() * 100, 2
            )
            for index in range(len(probabilities))
        },
        "confidence": round(top_score, 2),
        "face_cropped": face_cropped,
        "note": note,
    }


def predict_image(image_path):
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    with Image.open(image_path) as image:
        return predict_pil_image(image)


if __name__ == "__main__":
    image_path = input("Enter image path: ").strip().strip('"')
    try:
        result = predict_image(image_path)
        print("Prediction:", result["prediction"].upper())
        for label, score in result["scores"].items():
            print(f"{label.upper()}: {score}%")
        print(result["note"])
    except Exception as error:
        print("Prediction failed:", error)
