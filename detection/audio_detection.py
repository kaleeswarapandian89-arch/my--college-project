from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification

from model_store import MODEL_CONFIGS, has_custom_model, has_pretrained_model
from preprocessing.audio_processing import process_audio


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = MODEL_CONFIGS["audio"]["checkpoint"]
PRETRAINED_MODEL_DIR = MODEL_CONFIGS["audio"]["directory"]
SAMPLE_RATE = 16000
WINDOW_SECONDS = 4
MAX_AUDIO_SECONDS = 20
MIN_CLASS_SCORE = 0.65


class AudioCNN(nn.Module):
    def __init__(self):
        super().__init__()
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
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    def forward(self, inputs):
        return self.classifier(self.features(inputs))


@lru_cache(maxsize=1)
def load_audio_model():
    if has_custom_model("audio"):
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True,
        )
        class_to_idx = checkpoint.get("class_to_idx")
        if class_to_idx != {"real": 0, "fake": 1}:
            raise RuntimeError(
                "The custom audio checkpoint must map 'real' to 0 and "
                "'fake' to 1."
            )
        model = AudioCNN().to(DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        return "custom", model, None

    if not has_pretrained_model("audio"):
        raise FileNotFoundError(
            "The audio model is not installed. Run 'python download_models.py'."
        )

    feature_extractor = AutoFeatureExtractor.from_pretrained(
        PRETRAINED_MODEL_DIR,
        local_files_only=True,
    )
    model = Wav2Vec2ForSequenceClassification.from_pretrained(
        PRETRAINED_MODEL_DIR,
        local_files_only=True,
        use_safetensors=False,
        weights_only=True,
    )
    model.to(DEVICE)
    model.eval()
    return "pretrained", model, feature_extractor


def _class_indices(model):
    labels = {
        int(index): str(label).casefold().replace("_", " ")
        for index, label in model.config.id2label.items()
    }
    real_index = next(
        (
            index
            for index, label in labels.items()
            if label in {"real", "bonafide", "bona fide"}
        ),
        None,
    )
    fake_index = next(
        (
            index
            for index, label in labels.items()
            if label in {"fake", "spoof"}
        ),
        None,
    )
    if real_index is None or fake_index is None:
        raise RuntimeError("The installed audio model has an unsupported label map.")
    return real_index, fake_index


def _predict_custom_audio(audio_path, model):
    features = process_audio(audio_path)
    tensor = torch.tensor(
        features,
        dtype=torch.float32,
        device=DEVICE,
    ).unsqueeze(0).unsqueeze(0)
    with torch.inference_mode():
        probabilities = F.softmax(model(tensor), dim=1)[0]
    return probabilities[0].item(), probabilities[1].item()


def _predict_pretrained_audio(audio, model, feature_extractor):
    window_samples = SAMPLE_RATE * WINDOW_SECONDS
    if len(audio) < window_samples:
        audio = np.pad(audio, (0, window_samples - len(audio)))

    real_index, fake_index = _class_indices(model)
    real_scores = []
    fake_scores = []
    for start in range(0, len(audio), window_samples):
        window = audio[start : start + window_samples]
        if len(window) < window_samples:
            window = np.pad(window, (0, window_samples - len(window)))
        inputs = feature_extractor(
            window,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
        )
        input_values = inputs.input_values.to(DEVICE)
        with torch.inference_mode():
            probabilities = torch.softmax(
                model(input_values=input_values).logits,
                dim=1,
            )[0]
        real_scores.append(probabilities[real_index].item())
        fake_scores.append(probabilities[fake_index].item())

    return float(np.mean(real_scores)), float(np.mean(fake_scores))


def predict_audio(audio_path):
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    model_type, model, feature_extractor = load_audio_model()
    if model_type == "custom":
        real_score, fake_score = _predict_custom_audio(audio_path, model)
        note = "Custom audio model estimate, not proof of authenticity."
    else:
        audio, _ = librosa.load(
            audio_path,
            sr=SAMPLE_RATE,
            mono=True,
            duration=MAX_AUDIO_SECONDS,
        )
        if len(audio) == 0:
            raise ValueError("The audio file contains no decodable samples.")
        real_score, fake_score = _predict_pretrained_audio(
            audio,
            model,
            feature_extractor,
        )
        note = (
            "Public ASVspoof2019 audio baseline; analyzes up to the first "
            f"{MAX_AUDIO_SECONDS} seconds. Performance on other languages "
            "and spoofing methods is not established."
        )

    confidence = max(real_score, fake_score)
    if confidence < MIN_CLASS_SCORE:
        prediction = "uncertain"
    else:
        prediction = "real" if real_score >= fake_score else "fake"
    if prediction == "uncertain":
        note += (
            f" Top-class score is below the {MIN_CLASS_SCORE:.0%} abstention "
            "threshold, so this result is unverified."
        )
    return {
        "prediction": prediction,
        "real_score": round(real_score * 100, 2),
        "fake_score": round(fake_score * 100, 2),
        "confidence": round(confidence * 100, 2),
        "note": note,
    }


if __name__ == "__main__":
    audio_file = input("Enter the audio file path: ").strip().strip('"')
    try:
        result = predict_audio(audio_file)
        print("Prediction:", result["prediction"])
        print("Real score:", f"{result['real_score']}%")
        print("Fake score:", f"{result['fake_score']}%")
        print("Note:", result["note"])
    except Exception as error:
        print("Prediction failed:", error)
