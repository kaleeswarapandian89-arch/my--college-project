from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

MODEL_CONFIGS = {
    "image": {
        "repo_id": "prithivMLmods/deepfake-detector-model-v1",
        "revision": "c5cb24c6a159dd2b57ca15c6a1065bd0ce8fa380",
        "directory": BASE_DIR / "models" / "pretrained" / "image",
        "checkpoint": BASE_DIR
        / "models"
        / "image_model"
        / "best_image_model.pth",
        "required_files": (
            "config.json",
            "preprocessor_config.json",
            "model.safetensors",
        ),
    },
    "audio": {
        "repo_id": "WWWxp/wav2vec2_spoof_dection1",
        "revision": "a9842068108fb680a114a2b4aa73efbe17c2a212",
        "directory": BASE_DIR / "models" / "pretrained" / "audio",
        "checkpoint": BASE_DIR
        / "models"
        / "audio_model"
        / "best_audio_model.pth",
        "required_files": (
            "config.json",
            "preprocessor_config.json",
            "pytorch_model.bin",
        ),
    },
}


def has_pretrained_model(modality):
    model = MODEL_CONFIGS[modality]
    return all((model["directory"] / name).is_file() for name in model["required_files"])


def has_custom_model(modality):
    return MODEL_CONFIGS[modality]["checkpoint"].is_file()


def has_model(modality):
    return has_custom_model(modality) or has_pretrained_model(modality)
