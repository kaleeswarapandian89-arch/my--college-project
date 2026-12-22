import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen


BASE_DIR = Path(__file__).resolve().parent
STALL_DIR = BASE_DIR / "models" / "pretrained" / "stall"
STALL_COMMIT = "f6dbb617a08d522f42ac02341028da8c58e669d1"
STALL_FILES = (
    ("src/stall.py", STALL_DIR / "src" / "stall.py"),
    (
        "precomputed/stall_params_vatex_dino_v3.npz",
        STALL_DIR / "precomputed" / "stall_params_vatex_dino_v3.npz",
    ),
    ("LICENSE.txt", STALL_DIR / "LICENSE.txt"),
)


def _download_file(relative_path, destination):
    url = (
        "https://raw.githubusercontent.com/OmerBenHayun/STALL/"
        f"{STALL_COMMIT}/{relative_path}"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=destination.name,
            suffix=".download",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            with urlopen(url, timeout=60) as response:
                shutil.copyfileobj(response, temporary_file)
        if temporary_path.stat().st_size == 0:
            raise OSError(f"The download was empty: {url}")
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    print(f"Downloaded {relative_path} to {destination}")


def main():
    for relative_path, destination in STALL_FILES:
        _download_file(relative_path, destination)
    print(
        "STALL files installed. DINOv3 code and gated weights must be obtained "
        "separately; see README.md."
    )


if __name__ == "__main__":
    main()
