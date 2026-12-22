import importlib.util
from pathlib import Path

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
STALL_DIR = BASE_DIR / "models" / "pretrained" / "stall"
STALL_SOURCE = STALL_DIR / "src" / "stall.py"
STALL_PARAMETERS = (
    STALL_DIR / "precomputed" / "stall_params_vatex_dino_v3.npz"
)
DINO_REPO = BASE_DIR / "models" / "pretrained" / "dinov3"
DINO_WEIGHTS = (
    DINO_REPO
    / "weights"
    / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
)

_detector = None


def stall_model_status():
    missing = []
    if not STALL_SOURCE.is_file() or not STALL_PARAMETERS.is_file():
        missing.append(
            "Run 'python download_stall.py' for STALL and its calibration data."
        )
    if not (DINO_REPO / "dinov3" / "hub" / "backbones.py").is_file():
        missing.append(
            "Clone the DINOv3 repository into "
            "'models/pretrained/dinov3'."
        )
    if not DINO_WEIGHTS.is_file():
        missing.append(
            "Download the gated DINOv3 ViT-L/16 weights from Meta and place "
            f"them at '{DINO_WEIGHTS}'."
        )
    return {
        "ready": not missing,
        "detail": (
            " ".join(missing) if missing else "STALL is ready for video analysis."
        ),
    }


def _load_detector():
    global _detector
    if _detector is not None:
        return _detector

    status = stall_model_status()
    if not status["ready"]:
        raise FileNotFoundError(status["detail"])

    spec = importlib.util.spec_from_file_location(
        "deepguard_stall", STALL_SOURCE
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load the STALL module from {STALL_SOURCE}.")
    stall_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stall_module)

    import torch

    with np.load(STALL_PARAMETERS, allow_pickle=False) as parameters:
        data_dict = {key: parameters[key] for key in parameters.files}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _detector = stall_module.STALL(
        device=device,
        data_dict=data_dict,
        dino_repo=str(DINO_REPO),
        dino_weights=str(DINO_WEIGHTS),
    )
    return _detector


def _sample_frame_indices(video_path, fps_sample=8, window_seconds=2):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("STALL could not open the video file.")

    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    capture.release()
    if fps <= 0 or frame_count <= 0:
        raise ValueError("STALL could not read valid video frame information.")

    duration = frame_count / fps
    timestamps = np.arange(
        0,
        min(duration, window_seconds),
        1 / fps_sample,
        dtype=np.float64,
    )
    indices = np.unique(np.rint(timestamps * fps).astype(np.int64))
    indices = indices[(indices >= 0) & (indices < int(frame_count))]
    if indices.size < 2:
        raise ValueError(
            "STALL needs at least two sampled video frames; this clip is too short."
        )
    return indices.tolist()


def analyse_video_with_stall(video_path):
    frame_indices = _sample_frame_indices(video_path)
    result = _load_detector().inference(
        str(video_path),
        frame_indices=frame_indices,
    )
    scores = np.asarray(result.get("final_score"), dtype=np.float64).reshape(-1)
    if scores.size != 1 or not np.isfinite(scores[0]) or not 0 <= scores[0] <= 1:
        raise ValueError("STALL returned an invalid real-likeness score.")

    real_likeness = float(scores[0])
    prediction = "real" if real_likeness >= 0.5 else "fake"
    return {
        "prediction": prediction,
        "real_likeness_percentile": round(real_likeness * 100, 2),
        "frames_analysed": len(frame_indices),
    }
