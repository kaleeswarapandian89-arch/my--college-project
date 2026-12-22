from PIL import Image

from predict_image import predict_pil_image
from preprocessing.video_processing import extract_video_frames
from stall_video_detection import analyse_video_with_stall, stall_model_status

MIN_FRAME_SCORE = 65


def analyse_video(video_path):
    video_data = extract_video_frames(
        video_path,
        interval_seconds=1,
        max_frames=60,
    )
    results = []
    for item in video_data["sampled_frames"]:
        prediction = predict_pil_image(Image.fromarray(item["frame"]))
        results.append(
            {
                "timestamp": item["timestamp"],
                "prediction": prediction["prediction"],
                "real_score": prediction["scores"]["real"],
                "fake_score": prediction["scores"]["fake"],
                "confidence": prediction["confidence"],
                "face_cropped": prediction["face_cropped"],
            }
        )

    if not results:
        raise ValueError(
            "No video frames were available for model analysis."
        )

    average_fake = sum(item["fake_score"] for item in results) / len(results)
    average_real = sum(item["real_score"] for item in results) / len(results)
    fake_votes = sum(
        item["fake_score"] >= MIN_FRAME_SCORE
        for item in results
    )
    real_votes = sum(
        item["real_score"] >= MIN_FRAME_SCORE
        for item in results
    )
    if len(results) < 2:
        prediction = "uncertain"
    elif fake_votes > len(results) / 2:
        prediction = "fake"
    elif real_votes > len(results) / 2:
        prediction = "real"
    else:
        prediction = "uncertain"
    frame_consensus = (
        max(fake_votes, real_votes) / len(results) * 100
        if len(results) >= 2
        else 0
    )
    flagged_frames = [
        item for item in results if item["fake_score"] >= 70
    ]

    if prediction == "fake":
        assessment = "POTENTIALLY MANIPULATED"
    elif prediction == "uncertain":
        assessment = "INCONCLUSIVE"
    else:
        assessment = "MORE CONSISTENT WITH REAL"

    second_opinion = None
    stall_status = stall_model_status()
    second_opinion_error = None
    if stall_status["ready"]:
        try:
            second_opinion = analyse_video_with_stall(video_path)
        except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as error:
            second_opinion_error = str(error)
    else:
        second_opinion_error = stall_status["detail"]

    note = (
        "The full image in each sampled frame is analyzed, with a video "
        "prediction requiring a majority of confident frame votes. Samples "
        "are distributed across the clip. This is an image classifier, not "
        "a dedicated temporal video detector; audio and synchronization are "
        "not analyzed."
    )
    if second_opinion is None:
        note += (
            " No dedicated video model is available, so the overall video "
            f"verdict remains unverified. STALL second opinion unavailable: "
            f"{second_opinion_error}"
        )
    else:
        note += (
            " STALL is a separate spatial-temporal research detector; its "
            "real-likeness percentile is not a probability. A video-level "
            "binary verdict is shown only when STALL and the frame estimate "
            "agree."
        )

    return {
        "prediction": prediction,
        "assessment": assessment,
        "average_fake_score": round(average_fake, 2),
        "average_real_score": round(average_real, 2),
        "confidence": round(frame_consensus, 2),
        "duration": video_data["duration"],
        "frames_analysed": len(results),
        "flagged_frames": flagged_frames,
        "frame_results": results,
        "second_opinion": second_opinion,
        "note": note,
    }


if __name__ == "__main__":
    video_path = input("Enter video path: ").strip().strip('"')
    try:
        report = analyse_video(video_path)
        print("Assessment:", report["assessment"])
        print("Average fake score:", report["average_fake_score"], "%")
        print("Frames analyzed:", report["frames_analysed"])
        print("Flagged frames:", report["flagged_frames"])
    except Exception as error:
        print("Error:", error)
