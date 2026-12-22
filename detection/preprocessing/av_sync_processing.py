
import json
import subprocess


def get_media_information(file_path):

    command = [
        "ffprobe",
        "-v", "error",
        "-show_streams",
        "-show_format",
        "-of", "json",
        file_path
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True
    )

    return json.loads(result.stdout)


def analyze_av_sync(file_path):

    information = get_media_information(file_path)

    audio_stream = None
    video_stream = None

    for stream in information.get("streams", []):

        if stream.get("codec_type") == "audio":
            audio_stream = stream

        elif stream.get("codec_type") == "video":
            video_stream = stream

    if audio_stream is None or video_stream is None:
        raise ValueError(
            "The file must contain both audio and video streams."
        )

    audio_start = float(
        audio_stream.get("start_time", 0)
    )

    video_start = float(
        video_stream.get("start_time", 0)
    )

    audio_duration = float(
        audio_stream.get(
            "duration",
            information["format"].get("duration", 0)
        )
    )

    video_duration = float(
        video_stream.get(
            "duration",
            information["format"].get("duration", 0)
        )
    )

    start_difference = abs(
        audio_start - video_start
    )

    duration_difference = abs(
        audio_duration - video_duration
    )

    # These are provisional review thresholds,
    # not scientifically validated manipulation limits.
    possible_timing_issue = (
        start_difference > 0.10 or
        duration_difference > 0.50
    )

    return {
        "audio_start_seconds": round(audio_start, 3),
        "video_start_seconds": round(video_start, 3),
        "audio_duration_seconds": round(audio_duration, 3),
        "video_duration_seconds": round(video_duration, 3),
        "start_difference_seconds": round(start_difference, 3),
        "duration_difference_seconds": round(duration_difference, 3),
        "timing_status": (
            "Possible timing mismatch"
            if possible_timing_issue
            else "No significant metadata timing mismatch detected"
        ),
        "warning": (
            "This checks stream metadata only. "
            "It does not verify lip-sync or prove manipulation."
        )
    }


if __name__ == "__main__":

    video_path = input(
        "Enter the audio-video file path: "
    ).strip().strip('"')

    try:

        result = analyze_av_sync(video_path)

        print("\n----- DEEPGUARD AV SYNC REPORT -----")

        for key, value in result.items():
            print(f"{key}: {value}")

    except FileNotFoundError:
        print("File or FFprobe not found. Check the file path and FFmpeg installation.")

    except subprocess.CalledProcessError:
        print("FFprobe could not read this media file.")

    except Exception as error:
        print("Analysis failed:", error)
