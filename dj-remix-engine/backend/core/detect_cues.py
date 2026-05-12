import numpy as np


def _snap_to_beats(t: float, beat_times: np.ndarray) -> float:
    if len(beat_times) == 0:
        return t
    return float(beat_times[int(np.argmin(np.abs(beat_times - t)))])


def detect_cue_zones(
    beat_times: np.ndarray,
    downbeats: np.ndarray,
    onset_env: np.ndarray,
    vocal_rms: np.ndarray,
    drum_rms: np.ndarray,
    bass_rms: np.ndarray,
    frame_times: np.ndarray,
    track_duration: float,
) -> dict:
    """
    Find transition cue points from frame-level stem RMS arrays.
    All returned times are in seconds, snapped to the nearest beat.

    Track A keys: safe_exit, drum_outro, low_vocal
    Track B keys: groove_start, vocal_entry
    """
    eps = 1e-8
    v_norm = vocal_rms / (np.max(vocal_rms) + eps)
    d_norm = drum_rms  / (np.max(drum_rms)  + eps)

    # Track A — search in the 40%–75% window
    a_lo, a_hi = 0.40 * track_duration, 0.75 * track_duration
    a_mask = (frame_times >= a_lo) & (frame_times <= a_hi)

    if a_mask.sum() > 0:
        low_vocal_time  = float(frame_times[int(np.argmin(np.where(a_mask, v_norm, 1.0)))])
        drum_outro_time = float(frame_times[int(np.argmax(np.where(a_mask, d_norm, 0.0)))])

        # Prefer a downbeat with low vocal activity as the safe exit point
        best_score, safe_exit_time = -1.0, low_vocal_time
        for db_t in downbeats:
            if not (a_lo <= db_t <= a_hi):
                continue
            fi = int(np.argmin(np.abs(frame_times - db_t)))
            fi_lo, fi_hi = max(0, fi - 4), min(len(v_norm) - 1, fi + 4)
            score = (1.0 - float(np.mean(v_norm[fi_lo:fi_hi + 1]))) * 0.65 \
                  + float(np.mean(d_norm[fi_lo:fi_hi + 1])) * 0.35
            if score > best_score:
                best_score, safe_exit_time = score, db_t
    else:
        safe_exit_time = low_vocal_time = drum_outro_time = 0.60 * track_duration

    # Track B — search in the 5%–30% window
    b_lo, b_hi = 0.05 * track_duration, 0.30 * track_duration
    b_mask = (frame_times >= b_lo) & (frame_times <= b_hi)

    if b_mask.sum() > 0:
        groove_start_time = float(frame_times[int(np.argmax(np.where(b_mask, d_norm, 0.0)))])
        vocal_active = np.where((np.where(b_mask, v_norm, 0.0) > 0.15) & b_mask)[0]
        vocal_entry_time = float(frame_times[vocal_active[0]]) if len(vocal_active) > 0 else b_hi
    else:
        groove_start_time = b_lo
        vocal_entry_time  = b_hi

    return {
        "safe_exit":    _snap_to_beats(safe_exit_time,    beat_times),
        "drum_outro":   _snap_to_beats(drum_outro_time,   beat_times),
        "low_vocal":    _snap_to_beats(low_vocal_time,    beat_times),
        "groove_start": _snap_to_beats(groove_start_time, beat_times),
        "vocal_entry":  _snap_to_beats(vocal_entry_time,  beat_times),
    }
