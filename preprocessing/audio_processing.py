
import librosa
import numpy as np

SAMPLE_RATE = 16000
DURATION = 4
SAMPLES = SAMPLE_RATE * DURATION


def process_audio(audio_path):

    audio, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True,
        duration=DURATION
    )

    # Pad shorter recordings
    if len(audio) < SAMPLES:
        audio = np.pad(
            audio,
            (0, SAMPLES - len(audio))
        )

    # Ensure fixed length
    audio = audio[:SAMPLES]

    # Generate Mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_mels=128,
        n_fft=1024,
        hop_length=256
    )

    # Convert to decibel scale
    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    # Normalise
    mel_db = (
        mel_db - mel_db.mean()
    ) / (mel_db.std() + 1e-6)

    return mel_db.astype(np.float32)


if __name__ == "__main__":

    path = input("Enter audio file path: ").strip().strip('"')

    try:
        result = process_audio(path)

        print("\nAudio preprocessing successful!")
        print("Mel spectrogram shape:", result.shape)
        print("Data type:", result.dtype)

    except Exception as error:
        print("Error:", error)
