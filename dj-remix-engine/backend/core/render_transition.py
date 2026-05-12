import numpy as np
import soundfile as sf
import librosa
from pathlib import Path
from pedalboard import Pedalboard, HighpassFilter, Limiter, Reverb, Compressor


# --- Automation curve builders ---

def _piecewise(n: int, points: list) -> np.ndarray:
    """Linearly interpolate between (t_fraction, value) breakpoints over n samples."""
    t = np.linspace(0.0, 1.0, n)
    out = np.empty(n, dtype=np.float32)
    out[:] = points[0][1]
    for i in range(len(points) - 1):
        t0, v0 = points[i]
        t1, v1 = points[i + 1]
        mask = (t >= t0) & (t <= t1)
        out[mask] = (v0 + (v1 - v0) * (t[mask] - t0) / (t1 - t0)).astype(np.float32)
    out[t > points[-1][0]] = points[-1][1]
    return out


def _sigmoid_fade(n: int, from_val: float, to_val: float) -> np.ndarray:
    """S-curve fade — smoother than linear for bass/drum ownership handovers."""
    x = np.linspace(-6.0, 6.0, n)
    s = (1.0 / (1.0 + np.exp(-x))).astype(np.float32)
    return from_val + (to_val - from_val) * s


def _build_curves(strategy: str, n: int) -> tuple:
    """
    Return (curves_a, curves_b): per-stem gain envelopes for the transition window.

    bass_swap   — bass ownership crosses via sigmoid; A fully silent by t=0.80
    drum_bridge — A drums hold until t=0.62 then exit by t=0.80; B bass enters early
    echo_out    — A fades with reverb; B drops in cleanly at the midpoint
    """
    if strategy == "bass_swap":
        ca = {
            "drums":  _piecewise(n, [(0, 1.00), (0.50, 0.75), (0.80, 0.00), (1.0, 0.00)]),
            "bass":   _sigmoid_fade(n, 1.0, 0.0),
            "vocals": _piecewise(n, [(0, 1.00), (0.30, 0.55), (0.60, 0.00), (1.0, 0.00)]),
            "other":  _piecewise(n, [(0, 0.90), (0.60, 0.15), (0.80, 0.00), (1.0, 0.00)]),
        }
        cb = {
            "drums":  _piecewise(n, [(0, 0.15), (0.25, 0.40), (0.65, 0.90), (1.0, 1.00)]),
            "bass":   _sigmoid_fade(n, 0.0, 1.0),
            "vocals": _piecewise(n, [(0, 0.00), (0.38, 0.00), (0.62, 0.80), (1.0, 1.00)]),
            "other":  _piecewise(n, [(0, 0.00), (0.18, 0.30), (0.55, 0.80), (1.0, 1.00)]),
        }

    elif strategy == "drum_bridge":
        ca = {
            # Gentle slope from the start — by t=0.55 (~17.6s) drums are at 50%,
            # fully silent by t=0.75 (~24s). Prevents any loud drum hit in A
            # feeling like a "resume" after B has established itself.
            "drums":  _piecewise(n, [(0, 1.00), (0.30, 0.95), (0.55, 0.50), (0.72, 0.05), (0.78, 0.00), (1.0, 0.00)]),
            "bass":   _piecewise(n, [(0, 1.00), (0.28, 0.00), (1.0, 0.00)]),
            "vocals": _piecewise(n, [(0, 1.00), (0.32, 0.22), (0.48, 0.00), (1.0, 0.00)]),
            "other":  _piecewise(n, [(0, 0.80), (0.38, 0.35), (0.60, 0.00), (1.0, 0.00)]),
        }
        cb = {
            "drums":  _piecewise(n, [(0, 0.00), (0.45, 0.00), (0.65, 0.85), (1.0, 1.00)]),
            "bass":   _piecewise(n, [(0, 0.00), (0.22, 0.00), (0.48, 1.00), (1.0, 1.00)]),
            "vocals": _piecewise(n, [(0, 0.00), (0.48, 0.00), (0.68, 0.85), (1.0, 1.00)]),
            "other":  _piecewise(n, [(0, 0.10), (0.18, 0.38), (0.48, 0.72), (1.0, 1.00)]),
        }

    elif strategy == "echo_out":
        ca = {
            "drums":  _piecewise(n, [(0, 1.00), (0.32, 0.70), (0.52, 0.22), (0.75, 0.00), (1.0, 0.00)]),
            "bass":   _piecewise(n, [(0, 1.00), (0.28, 0.05), (0.48, 0.00), (1.0, 0.00)]),
            "vocals": _piecewise(n, [(0, 1.00), (0.22, 0.20), (0.38, 0.00), (1.0, 0.00)]),
            "other":  _piecewise(n, [(0, 0.90), (0.38, 0.50), (0.62, 0.12), (0.82, 0.00), (1.0, 0.00)]),
        }
        cb = {
            "drums":  _piecewise(n, [(0, 0.00), (0.44, 0.00), (0.54, 0.92), (1.0, 1.00)]),
            "bass":   _piecewise(n, [(0, 0.00), (0.44, 0.00), (0.50, 1.00), (1.0, 1.00)]),
            "vocals": _piecewise(n, [(0, 0.00), (0.48, 0.00), (0.58, 0.90), (1.0, 1.00)]),
            "other":  _piecewise(n, [(0, 0.00), (0.38, 0.00), (0.52, 1.00), (1.0, 1.00)]),
        }

    else:
        ca = {s: _piecewise(n, [(0, 1.0), (1.0, 0.0)]) for s in ("drums", "bass", "vocals", "other")}
        cb = {s: _piecewise(n, [(0, 0.0), (1.0, 1.0)]) for s in ("drums", "bass", "vocals", "other")}

    return ca, cb


# --- Audio utilities ---

def _extract_section(stems: dict, start_sample: int, n_samples: int) -> dict:
    """Slice n_samples from each stem starting at start_sample, zero-padding if needed."""
    out = {}
    for name, audio in stems.items():
        if audio.ndim == 1:
            audio = np.stack([audio, audio])
        n_total = audio.shape[1]
        end = start_sample + n_samples
        if start_sample >= n_total:
            chunk = np.zeros((2, n_samples), dtype=np.float32)
        elif end <= n_total:
            chunk = audio[:, start_sample:end].astype(np.float32)
        else:
            part = audio[:, start_sample:].astype(np.float32)
            pad = np.zeros((2, n_samples - part.shape[1]), dtype=np.float32)
            chunk = np.concatenate([part, pad], axis=1)
        out[name] = chunk
    return out


def _trim_pad(arr: np.ndarray, target: int) -> np.ndarray:
    """Trim or zero-pad a (2, N) array to exactly (2, target) samples."""
    n = arr.shape[1]
    if n >= target:
        return arr[:, :target]
    return np.concatenate([arr, np.zeros((2, target - n), dtype=np.float32)], axis=1)


def _time_stretch_stems(stems: dict, rate: float, target_samples: int) -> dict:
    """Time-stretch all stems by rate; trim/pad to target_samples. librosa requires 1-D per channel."""
    out = {}
    for name, audio in stems.items():
        channels = [
            librosa.effects.time_stretch(audio[ch].astype(np.float64), rate=rate).astype(np.float32)
            for ch in range(audio.shape[0])
        ]
        min_len = min(len(c) for c in channels)
        out[name] = _trim_pad(np.stack([c[:min_len] for c in channels]), target_samples)
    return out


def _apply_fx(
    a_mix: np.ndarray, b_mix: np.ndarray, strategy: str, sr: int,
    vocal_clash_score: float = 1.0,
) -> tuple:
    """Apply strategy-specific effects to the separated A and B stem mixes.

    When vocal_clash_score < 0.35 the beats are overlaying cleanly, so we skip
    the HPF sweep on B — no need to artificially thin out the incoming track.
    """
    n = b_mix.shape[1]
    clean_overlay = vocal_clash_score < 0.35

    if strategy == "echo_out":
        board = Pedalboard([
            Reverb(room_size=0.55, damping=0.50, wet_level=0.28, dry_level=0.72),
            Compressor(threshold_db=-18.0, ratio=2.5, attack_ms=10.0, release_ms=200.0),
        ])
        a_mix = _trim_pad(board.process(a_mix.astype(np.float32), sr), n)

    elif strategy == "drum_bridge":
        if not clean_overlay:
            # HPF the incoming B mix until its bass enters (~t=0.48), then blend to full.
            # Only needed when there is vocal/bass clash risk.
            b_hpf = _trim_pad(
                Pedalboard([HighpassFilter(cutoff_frequency_hz=50.0)]).process(b_mix.astype(np.float32), sr),
                n,
            )
            blend = np.clip((np.linspace(0.0, 1.0, n, dtype=np.float32) - 0.28) / 0.22, 0.0, 1.0)
            b_mix = b_hpf * (1.0 - blend) + b_mix * blend

    elif strategy == "bass_swap":
        board = Pedalboard([HighpassFilter(cutoff_frequency_hz=28.0)])
        a_mix = _trim_pad(board.process(a_mix.astype(np.float32), sr), n)

    return a_mix, b_mix


# --- Public API ---

def render_transition(
    stems_a: dict,
    stems_b: dict,
    candidate: dict,
    track_a_info: dict,
    track_b_info: dict,
    sr: int,
    out_path,
    transition_length: float = 32.0,
) -> Path:
    """Render a 32-second stem-level DJ transition and write stereo float32 WAV to out_path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    strategy = candidate["strategy"]
    T = int(transition_length * sr)
    stretch_ratio = float(candidate.get("stretch_ratio", 1.0))

    # Snap cue times to the nearest detected beat boundary
    exit_t  = float(candidate["track_a_exit"])
    entry_t = float(candidate["track_b_entry"])
    bt_a = track_a_info.get("beat_times", np.array([]))
    bt_b = track_b_info.get("beat_times", np.array([]))
    if len(bt_a) > 0:
        exit_t  = float(bt_a[int(np.argmin(np.abs(bt_a - exit_t)))])
    if len(bt_b) > 0:
        entry_t = float(bt_b[int(np.argmin(np.abs(bt_b - entry_t)))])

    exit_samp  = int(exit_t  * sr)
    entry_samp = int(entry_t * sr)

    print(f"[render] {strategy}  |  A exit {exit_t:.2f}s  |  B entry {entry_t:.2f}s  |  stretch {stretch_ratio:.4f}")

    # Extract transition windows (grab extra B audio to account for stretch)
    b_src_samples = int(np.ceil(transition_length * stretch_ratio * sr)) + sr
    a_sec = _extract_section(stems_a, exit_samp,  T)
    b_sec = _extract_section(stems_b, entry_samp, b_src_samples)

    # Time-stretch track B to match track A's tempo
    if abs(stretch_ratio - 1.0) > 0.005:
        print(f"[render] Time-stretching track B ...")
        b_sec = _time_stretch_stems(b_sec, stretch_ratio, T)
    else:
        b_sec = {k: _trim_pad(v, T) for k, v in b_sec.items()}

    # Build and apply per-stem gain automation curves
    ca, cb = _build_curves(strategy, T)

    # Adaptive B fade-in: when A's drums and B's drums are both active (beat overlay),
    # hold B at its current level rather than continuing to ramp up — B should feel
    # stable during the handover, not chasing A's declining energy.
    # Once A's drums fully exit, snap B to full over 800ms.
    a_drums = ca["drums"]
    b_drums_base = cb["drums"]
    vocal_clash = float(candidate.get("vocal_clash_score", 1.0))
    # Overlay = both A's drums meaningfully present AND B's drums at a listenable level
    overlay_mask = (a_drums > 0.20) & (b_drums_base > 0.30)
    overlay_start = int(np.argmax(overlay_mask)) if overlay_mask.any() else 0
    if overlay_mask.any():
        a_tail = a_drums[overlay_start:]
        a_gone_local = np.where(a_tail < 0.05)[0]
        a_gone_idx = overlay_start + int(a_gone_local[0]) if len(a_gone_local) > 0 else T
        if a_gone_idx > overlay_start:
            for stem in ("drums", "bass", "vocals", "other"):
                hold_val = float(cb[stem][overlay_start])
                # Freeze B at the overlay-start level until A's drums exit
                cb[stem][overlay_start:a_gone_idx] = hold_val
                # Then ramp B to full over 800ms
                ramp_n = min(int(sr * 0.8), T - a_gone_idx)
                if ramp_n > 0:
                    cb[stem][a_gone_idx:a_gone_idx + ramp_n] = np.linspace(
                        hold_val, 1.0, ramp_n, dtype=np.float32
                    )
                if a_gone_idx + ramp_n < T:
                    cb[stem][a_gone_idx + ramp_n:] = 1.0

    # When vocal clash is low the beats are already overlaying cleanly — bring B's
    # full sound in quickly at the overlay point instead of slow-filtering it in.
    # This avoids the "thin/filtered anticipation" effect the listener hears as an
    # unnecessary filter sweep when the transition is already sounding good.
    if vocal_clash < 0.35 and overlay_mask.any():
        quick_ramp_n = min(int(sr * 1.5), T - overlay_start)
        for stem in ("bass", "vocals", "other"):
            start_val = float(cb[stem][overlay_start])
            if quick_ramp_n > 0:
                cb[stem][overlay_start:overlay_start + quick_ramp_n] = np.linspace(
                    start_val, 1.0, quick_ramp_n, dtype=np.float32
                )
            if overlay_start + quick_ramp_n < T:
                cb[stem][overlay_start + quick_ramp_n:] = 1.0

    a_mix = np.zeros((2, T), dtype=np.float32)
    b_mix = np.zeros((2, T), dtype=np.float32)
    for stem in ("drums", "bass", "vocals", "other"):
        a_mix += a_sec[stem] * ca[stem][np.newaxis, :]
        b_mix += b_sec[stem] * cb[stem][np.newaxis, :]

    # Scale down before effects (4 stems summed per track)
    a_mix *= 0.45
    b_mix *= 0.45

    # Strategy FX, then sum
    a_mix, b_mix = _apply_fx(a_mix, b_mix, strategy, sr, vocal_clash)
    mix = _trim_pad(a_mix, T) + _trim_pad(b_mix, T)

    # 12ms micro-fades at edit boundaries to prevent clicks
    fade_n = min(int(0.012 * sr), T // 20)
    mix[:, :fade_n]  *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    mix[:, -fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    # Master compressor + limiter
    mix_out = _trim_pad(
        Pedalboard([
            Compressor(threshold_db=-12.0, ratio=3.0, attack_ms=5.0, release_ms=150.0),
            Limiter(threshold_db=-1.0, release_ms=100.0),
        ]).process(mix.astype(np.float32), sr),
        T,
    )

    # Safety peak normalization
    peak = float(np.max(np.abs(mix_out)))
    if peak > 0.99:
        mix_out = mix_out * (0.98 / peak)

    sf.write(str(out_path), mix_out.T.astype(np.float32), sr, subtype="FLOAT")
    print(f"[render] Written: {out_path}  (peak={peak:.3f})")
    return out_path
