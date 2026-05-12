import numpy as np
from core.analyze_harmony import chroma_similarity


def _vocal_clash_score(
    vocal_rms_a: np.ndarray, frame_times_a: np.ndarray,
    vocal_rms_b: np.ndarray, frame_times_b: np.ndarray,
    exit_time_a: float, entry_time_b: float,
    transition_length: float = 32.0,
) -> float:
    """Estimate vocal overlap risk in the transition window (0 = none, 1 = severe)."""
    zone_a = (frame_times_a >= exit_time_a)  & (frame_times_a <= exit_time_a + transition_length)
    zone_b = (frame_times_b >= entry_time_b) & (frame_times_b <= entry_time_b + transition_length)
    if not zone_a.any() or not zone_b.any():
        return 0.0

    va = vocal_rms_a[zone_a].astype(np.float64); va /= np.max(va) + 1e-8
    vb = vocal_rms_b[zone_b].astype(np.float64); vb /= np.max(vb) + 1e-8

    t  = np.linspace(0, 1, 200)
    va = np.interp(t, np.linspace(0, 1, len(va)), va)
    vb = np.interp(t, np.linspace(0, 1, len(vb)), vb)
    return float(np.clip(np.mean(va * vb), 0.0, 1.0))


def generate_transition_candidates(
    track_a: dict, track_b: dict,
    cues_a: dict,  cues_b: dict,
    vocal_rms_a: np.ndarray, vocal_rms_b: np.ndarray,
    frame_times_a: np.ndarray, frame_times_b: np.ndarray,
    transition_length: float = 32.0,
) -> list:
    """
    Build the three MVP transition candidates: bass_swap, drum_bridge, echo_out.
    Each dict contains all fields needed for scoring and rendering.
    """
    bpm_a = float(track_a["tempo"])
    bpm_b = float(track_b["tempo"])
    stretch_ratio = bpm_a / bpm_b if bpm_b > 0 else 1.0
    harm_score    = chroma_similarity(track_a["chroma"], track_b["chroma"])

    def make(strategy: str, exit_t: float, entry_t: float) -> dict:
        return {
            "strategy":          strategy,
            "track_a_exit":      round(float(exit_t), 3),
            "track_b_entry":     round(float(entry_t), 3),
            "transition_length": transition_length,
            "bpm_a":             round(bpm_a, 2),
            "bpm_b_original":    round(bpm_b, 2),
            "bpm_b_stretched":   round(bpm_a, 2),
            "stretch_ratio":     round(stretch_ratio, 6),
            "stretch_pct":       round(abs(stretch_ratio - 1.0) * 100.0, 2),
            "key_a":             track_a["key"],
            "key_b":             track_b["key"],
            "harmonic_score":    round(harm_score, 4),
            "vocal_clash_score": round(_vocal_clash_score(
                vocal_rms_a, frame_times_a, vocal_rms_b, frame_times_b,
                exit_t, entry_t, transition_length,
            ), 4),
            "bass_conflict_score": 0.0,
            "score": 0.0,
        }

    return [
        make("bass_swap",   cues_a["safe_exit"],  cues_b["groove_start"]),
        make("drum_bridge", cues_a["drum_outro"],  cues_b["groove_start"]),
        make("echo_out",    cues_a["low_vocal"],   cues_b["groove_start"]),
    ]
