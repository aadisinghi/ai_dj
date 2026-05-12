import librosa
import numpy as np

HOP_LENGTH = 512


def analyze_beats(y: np.ndarray, sr: int) -> dict:
    """
    Estimate tempo, beat grid, downbeats, and onset envelope.
    Returns a dict with: tempo, beat_times, downbeats, onset_env, beat_period, hop_length.
    """
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=HOP_LENGTH, units="frames")
    tempo      = float(np.atleast_1d(tempo)[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=HOP_LENGTH).astype(np.float32)
    onset_env  = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP_LENGTH).astype(np.float32)

    return {
        "tempo":       tempo,
        "beat_times":  beat_times,
        "downbeats":   beat_times[::4] if len(beat_times) >= 4 else beat_times.copy(),
        "onset_env":   onset_env,
        "beat_period": 60.0 / tempo if tempo > 0 else 0.5,
        "hop_length":  HOP_LENGTH,
    }
