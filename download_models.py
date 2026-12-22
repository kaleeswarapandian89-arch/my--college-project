from huggingface_hub import snapshot_download

from model_store import MODEL_CONFIGS


MODEL_FILES = [
    "config.json",
    "preprocessor_config.json",
    "model.safetensors",
    "pytorch_model.bin",
    "README.md",
    "LICENSE",
]


def main():
    for modality, model in MODEL_CONFIGS.items():
        target = model["directory"]
        target.mkdir(parents=True, exist_ok=True)
        print(f"Downloading the {modality} model to {target}")
        snapshot_download(
            repo_id=model["repo_id"],
            revision=model["revision"],
            local_dir=str(target),
            allow_patterns=MODEL_FILES,
        )

    print("Pretrained model downloads complete.")


if __name__ == "__main__":
    main()
