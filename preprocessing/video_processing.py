
import math

import cv2
import numpy as np


def extract_video_frames(
    video_path,
    interval_seconds=1,
    max_frames=60
):
    if interval_seconds <= 0 or max_frames < 1:
        raise ValueError("Frame interval and maximum frame count must be positive.")

    video_path = str(video_path)

    capture = cv2.VideoCapture(video_path)

    if not capture.isOpened():
        raise ValueError("Unable to open video file.")

    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)

    if fps <= 0 or total_frames <= 0:
        capture.release()
        raise ValueError("Invalid video information.")

    duration = total_frames / fps

    sample_count = min(
        int(total_frames),
        max_frames,
        max(2, math.ceil(duration / interval_seconds)),
    )
    frame_indices = sorted(
        set(
            int(index)
            for index in np.linspace(
                0,
                int(total_frames) - 1,
                num=sample_count,
            )
        )
    )
    frames = []
    for frame_number in frame_indices:
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number):
            capture.release()
            raise ValueError(
                f"Unable to seek to representative frame {frame_number}."
            )
        success, frame = capture.read()
        if not success:
            continue

        timestamp = frame_number / fps
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append({
            "timestamp": round(timestamp, 2),
            "frame": frame_rgb
        })

    capture.release()

    if not frames:
        raise ValueError("No frames extracted.")

    return {
        "duration": round(duration, 2),
        "fps": round(fps, 2),
        "total_frames": int(total_frames),
        "sampled_frames": frames
    }


if __name__ == "__main__":

    path = input("Enter video path: ").strip().strip('"')

    result = extract_video_frames(path)

    print("\nVIDEO INFORMATION")
    print("-----------------")
    print("Duration:", result["duration"], "seconds")
    print("FPS:", result["fps"])
    print("Total frames:", result["total_frames"])
    print("Extracted frames:", len(result["sampled_frames"]))
