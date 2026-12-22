import math
from pathlib import Path
from uuid import uuid4

from flask import Flask, render_template, request

from model_store import has_custom_model, has_model
from stall_video_detection import stall_model_status


app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {
    "image": {".jpg", ".jpeg", ".png", ".webp", ".bmp"},
    "audio": {".wav", ".mp3", ".flac", ".m4a", ".ogg"},
    "video": {".mp4", ".avi", ".mov", ".mkv", ".webm"},
}
MAX_FILES = 10
MAX_UPLOAD_BYTES = 100 * 1024 * 1024

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


def _model_status():
    statuses = []
    for modality, name, detail in (
        (
            "image",
            "Image frame baseline",
            "Synthetic-image classifier; videos use sampled full frames and "
            "remain unverified without STALL.",
        ),
        (
            "audio",
            "Audio",
            "The public audio baseline was trained on ASVspoof2019 LA.",
        ),
    ):
        ready = has_model(modality)
        if has_custom_model(modality):
            state = "CUSTOM MODEL"
        elif ready:
            state = "PRETRAINED MODEL"
        else:
            state = "DOWNLOAD REQUIRED"
        statuses.append(
            {"name": name, "ready": ready, "state": state, "detail": detail}
        )
    stall_status = stall_model_status()
    statuses.append(
        {
            "name": "Video second opinion (STALL)",
            "ready": stall_status["ready"],
            "state": "READY" if stall_status["ready"] else "OPTIONAL SETUP",
            "detail": (
                "Spatial-temporal video detector; its score is not a probability."
            ),
        }
    )
    return statuses


def _run_inference(modality, file_path):
    model_key = "image" if modality in {"image", "video"} else "audio"
    if not has_model(model_key):
        raise FileNotFoundError(
            f"The {model_key} model is not installed. Run "
            "'python download_models.py' to download the public pretrained models."
        )

    if modality == "image":
        from predict_image import predict_image

        return predict_image(file_path)
    if modality == "audio":
        from detection.audio_detection import predict_audio

        return predict_audio(file_path)

    from preprocessing.detection.video_detection import analyse_video

    return analyse_video(file_path)


def _percentage(value, label):
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"The model returned an invalid {label} score.") from exc
    if not math.isfinite(score) or not 0 <= score <= 100:
        raise ValueError(f"The model returned an invalid {label} score.")
    return round(score, 2)


def _format_report(modality, result):
    if not isinstance(result, dict):
        raise ValueError("The model returned an invalid analysis report.")

    if modality == "image":
        raw_scores = result.get("scores")
        if not isinstance(raw_scores, dict):
            raise ValueError("The image model did not return class scores.")
        scores = {
            str(label).casefold(): value
            for label, value in raw_scores.items()
        }
        if "real" not in scores or "fake" not in scores:
            raise ValueError("The image model must return real and fake scores.")
        prediction = str(result.get("prediction", "")).casefold()
        if prediction not in {"real", "fake", "uncertain"}:
            raise ValueError("The image model returned an invalid prediction.")
        report = {
            "title": prediction.upper(),
            "decision": (
                "AI-GENERATED IMAGE" if prediction == "fake"
                else "REAL IMAGE" if prediction == "real"
                else "UNVERIFIED IMAGE"
            ),
            "real_score": _percentage(scores["real"], "real"),
            "fake_score": _percentage(scores["fake"], "fake"),
            "confidence": _percentage(
                result.get("confidence", max(scores["real"], scores["fake"])),
                "confidence",
            ),
            "frames_analysed": None,
            "flagged_frames": [],
        }
    elif modality == "audio":
        prediction = str(result.get("prediction", "")).casefold()
        if prediction not in {"real", "fake", "uncertain"}:
            raise ValueError("The audio model returned an invalid prediction.")
        report = {
            "title": prediction.upper(),
            "decision": (
                "AI-GENERATED AUDIO" if prediction == "fake"
                else "REAL AUDIO" if prediction == "real"
                else "UNVERIFIED AUDIO"
            ),
            "real_score": _percentage(result.get("real_score"), "real"),
            "fake_score": _percentage(result.get("fake_score"), "fake"),
            "confidence": _percentage(
                result.get(
                    "confidence",
                    max(result.get("real_score", 0), result.get("fake_score", 0)),
                ),
                "confidence",
            ),
            "frames_analysed": None,
            "flagged_frames": [],
        }
    else:
        raw_frames = result.get("flagged_frames", [])
        if not isinstance(raw_frames, list):
            raise ValueError("The video model returned invalid frame results.")
        if any(
            not isinstance(frame, dict)
            or "timestamp" not in frame
            or "fake_score" not in frame
            for frame in raw_frames
        ):
            raise ValueError("The video model returned invalid flagged frames.")
        try:
            frames_analysed = int(result.get("frames_analysed", 0))
        except (TypeError, ValueError) as exc:
            raise ValueError("The video model returned an invalid frame count.") from exc
        report = {
            "title": str(result.get("assessment", "Review recommended")),
            "prediction": str(result.get("prediction", "")).casefold(),
            "real_score": _percentage(
                result.get("average_real_score"), "real"
            ),
            "fake_score": _percentage(
                result.get("average_fake_score"), "fake"
            ),
            "confidence": _percentage(
                result.get(
                    "confidence",
                    max(
                        result.get("average_real_score", 0),
                        result.get("average_fake_score", 0),
                    ),
                ),
                "confidence",
            ),
            "frames_analysed": frames_analysed,
            "flagged_frames": raw_frames,
        }
        if report["frames_analysed"] < 1:
            raise ValueError("The video model did not analyze any frames.")
        primary_decision = (
            "AI-GENERATED VIDEO"
            if report["prediction"] == "fake"
            else "REAL VIDEO"
            if report["prediction"] == "real"
            else "UNVERIFIED VIDEO"
        )
        if report["prediction"] not in {"real", "fake", "uncertain"}:
            raise ValueError("The video model returned an invalid prediction.")
        report["primary_decision"] = primary_decision
        raw_second_opinion = result.get("second_opinion")
        if raw_second_opinion is not None:
            if not isinstance(raw_second_opinion, dict):
                raise ValueError("The STALL model returned an invalid report.")
            second_prediction = str(
                raw_second_opinion.get("prediction", "")
            ).casefold()
            if second_prediction not in {"real", "fake"}:
                raise ValueError("The STALL model returned an invalid prediction.")
            try:
                second_frames = int(
                    raw_second_opinion.get("frames_analysed", 0)
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "The STALL model returned an invalid frame count."
                ) from exc
            if second_frames < 2:
                raise ValueError("The STALL model analyzed too few frames.")
            report["second_opinion"] = {
                "model": "STALL",
                "decision": (
                    "AI-GENERATED VIDEO"
                    if second_prediction == "fake"
                    else "REAL VIDEO"
                ),
                "real_likeness_percentile": _percentage(
                    raw_second_opinion.get("real_likeness_percentile"),
                    "STALL real-likeness percentile",
                ),
                "frames_analysed": second_frames,
                "agrees_with_primary": (
                    second_prediction
                    == report["prediction"]
                    and report["prediction"] in {"real", "fake"}
                ),
            }
            report["decision"] = (
                primary_decision
                if report["second_opinion"]["agrees_with_primary"]
                else "UNVERIFIED VIDEO"
            )
        else:
            report["decision"] = "UNVERIFIED VIDEO"

    report["note"] = str(
        result.get("note")
        or "Experimental model estimates, not proof of authenticity."
    )
    report["disclaimer"] = (
        "This is the model's predicted class, not verified fact. Verify "
        "important media using its source and context."
    )
    report["warning"] = (
        "Model uncertainty is high or the required video-model agreement is "
        "unavailable. Do not treat this file as verified real or synthetic."
        if report["decision"].startswith("UNVERIFIED")
        else None
    )
    return report


def _analysis_error(error):
    if getattr(error, "winerror", None) == 4551 or "WinError 4551" in str(error):
        return (
            "Windows Application Control blocked the PyTorch runtime. "
            "Ask your device administrator to review the policy."
        )
    return str(error)


def _render_page(
    modality="image",
    results=None,
    form_error=None,
    history_entries=None,
    status=200,
):
    results = results or []
    report_summary = {
        "ai_generated": [],
        "real": [],
        "unverified": [],
        "unclassified": [],
    }
    for item in results:
        report = item.get("report")
        if not report:
            report_summary["unclassified"].append(item["filename"])
        elif report["decision"].startswith("UNVERIFIED"):
            report_summary["unverified"].append(item["filename"])
        elif report["decision"].startswith("AI-GENERATED"):
            report_summary["ai_generated"].append(item["filename"])
        elif report["decision"].startswith("REAL "):
            report_summary["real"].append(item["filename"])
        else:
            report_summary["unclassified"].append(item["filename"])

    return (
        render_template(
            "index.html",
            modality=modality,
            results=results,
            report_summary=report_summary,
            form_error=form_error,
            model_status=_model_status(),
            allowed_extensions={
                key: sorted(values) for key, values in ALLOWED_EXTENSIONS.items()
            },
            max_files=MAX_FILES,
            max_upload_mb=MAX_UPLOAD_BYTES // (1024 * 1024),
            history_entries=history_entries or [],
        ),
        status,
    )


@app.errorhandler(413)
def request_entity_too_large(error):
    app.logger.warning("Rejected oversized upload request: %s", error)
    return _render_page(
        form_error="The combined upload exceeds the 100 MiB request limit.",
        status=413,
    )


@app.route("/", methods=["GET", "POST"])
def home():
    modality = request.form.get("modality", "image")
    results = []
    history_entries = []
    form_error = None

    if request.method == "POST":
        if modality not in ALLOWED_EXTENSIONS:
            form_error = "Choose image, audio, or video analysis."
        else:
            uploaded_files = [
                uploaded_file
                for uploaded_file in request.files.getlist("media")
                if uploaded_file and uploaded_file.filename
            ]
            if not uploaded_files:
                form_error = "Choose at least one file to analyze."
            elif len(uploaded_files) > MAX_FILES:
                form_error = f"Choose no more than {MAX_FILES} files per batch."
            else:
                for uploaded_file in uploaded_files:
                    filename = uploaded_file.filename.replace("\\", "/").rsplit(
                        "/", 1
                    )[-1]
                    extension = Path(filename).suffix.lower()
                    item = {
                        "filename": filename or "Uploaded file",
                        "modality": modality,
                        "report": None,
                        "error": None,
                        "setup_needed": False,
                        "analysis_id": None,
                    }

                    if extension not in ALLOWED_EXTENSIONS[modality]:
                        item["error"] = (
                            f"That file type is not supported for {modality}."
                        )
                        results.append(item)
                        continue

                    saved_path = UPLOAD_FOLDER / f"{uuid4().hex}{extension}"
                    try:
                        uploaded_file.save(saved_path)
                        raw_result = _run_inference(modality, saved_path)
                        item["report"] = _format_report(modality, raw_result)
                        item["analysis_id"] = uuid4().hex
                        history_entries.append(
                            {
                                "id": item["analysis_id"],
                                "filename": item["filename"],
                                "modality": modality,
                                "title": item["report"]["decision"],
                                "fake_score": item["report"]["fake_score"],
                                "stall_agreement": item["report"].get(
                                    "second_opinion", {}
                                ).get("agrees_with_primary", False),
                            }
                        )
                    except (
                        FileNotFoundError,
                        ImportError,
                        ValueError,
                        OSError,
                        RuntimeError,
                    ) as exc:
                        item["error"] = _analysis_error(exc)
                        item["setup_needed"] = isinstance(exc, FileNotFoundError)
                    finally:
                        if saved_path.is_file():
                            saved_path.unlink()
                    results.append(item)

    return _render_page(
        modality=modality,
        results=results,
        form_error=form_error,
        history_entries=history_entries,
    )


if __name__ == "__main__":
    app.run(debug=False)
