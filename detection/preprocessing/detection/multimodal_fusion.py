
def multimodal_fusion(
    image_fake_score=None,
    video_fake_score=None,
    audio_fake_score=None,
    sync_issue=None
):
    """
    Combine available modality scores.

    Scores must be between 0 and 100.
    Missing modalities are excluded and weights
    are normalized over the available modalities.
    """

    weights = {
        "image": 0.25,
        "video": 0.30,
        "audio": 0.30,
        "sync": 0.15
    }

    scores = {}

    if image_fake_score is not None:
        scores["image"] = float(image_fake_score)

    if video_fake_score is not None:
        scores["video"] = float(video_fake_score)

    if audio_fake_score is not None:
        scores["audio"] = float(audio_fake_score)

    for name, score in scores.items():
        if not 0 <= score <= 100:
            raise ValueError(
                f"{name} score must be between 0 and 100"
            )

    if sync_issue is not None and not isinstance(sync_issue, bool):
        raise ValueError("sync_issue must be a boolean when provided.")

    if not scores and sync_issue is None:
        raise ValueError("No analysis results were provided.")

    if sync_issue is not None:
        scores["sync"] = 100.0 if sync_issue else 0.0

    active_weights = {
        name: weights[name]
        for name in scores
    }

    total_weight = sum(active_weights.values())

    if total_weight == 0:
        raise ValueError("No valid modality weights.")

    normalized_score = sum(
        scores[name] * active_weights[name]
        for name in scores
    ) / total_weight

    # Provisional review bands, not validated thresholds.
    if normalized_score >= 70:
        assessment = "Possible manipulation detected"
    elif normalized_score <= 30:
        assessment = "No strong manipulation signal detected"
    else:
        assessment = "Inconclusive - further review recommended"

    return {
        "assessment": assessment,
        "combined_fake_score": round(normalized_score, 2),
        "available_modalities": list(scores.keys()),
        "individual_scores": scores,
        "warning": (
            "Experimental weighted score, not a calibrated "
            "probability or proof of authenticity."
        )
    }


if __name__ == "__main__":

    result = multimodal_fusion(
        image_fake_score=25,
        video_fake_score=65,
        audio_fake_score=80,
        sync_issue=False
    )

    print("\n===== DEEPGUARD MULTIMODAL REPORT =====")

    for key, value in result.items():
        print(f"{key}: {value}")
