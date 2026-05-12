import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import itertools
import numpy as np
import librosa

from core.load_audio import load_and_normalize_audio
from core.separate_stems import run_demucs
from core.analyze_beats import analyze_beats
from core.analyze_harmony import estimate_key_chroma, chroma_similarity
from core.detect_cues import detect_cue_zones
from core.generate_candidates import generate_transition_candidates
from core.score_candidates import score_candidates
from core.render_transition import render_transition
from core.export_metadata import export_metadata

_BACKEND    = Path(__file__).parent.resolve()
RAW_DIR     = (_BACKEND / "../../raw").resolve()
DATA_DIR    = (_BACKEND / "../data").resolve()
STEMS_DIR   = DATA_DIR / "stems"
RENDERS_DIR = DATA_DIR / "renders"
META_DIR    = DATA_DIR / "metadata"

HOP_LENGTH = 512  # must match analyze_beats.py


def find_audio_files(raw_dir: Path) -> list:
    exclude = ("remix", "transition", "_mix", "_into_")
    return sorted(
        f for f in raw_dir.iterdir()
        if f.suffix.lower() in (".wav", ".mp3", ".flac", ".m4a")
        and not any(kw in f.stem.lower() for kw in exclude)
    )


def compute_stem_rms(y_stereo: np.ndarray, sr: int) -> tuple:
    """Per-hop-frame RMS envelope for a stereo stem, used by detect_cue_zones."""
    y_mono = librosa.to_mono(y_stereo) if y_stereo.ndim == 2 else y_stereo
    rms = librosa.feature.rms(y=y_mono.astype(np.float32), hop_length=HOP_LENGTH)[0]
    frame_times = librosa.times_like(rms, sr=sr, hop_length=HOP_LENGTH)
    return rms.astype(np.float32), frame_times.astype(np.float32)


def analyze_track(filepath: Path) -> dict:
    print(f"[analyze] {filepath.name}")
    y_stereo, y_mono, sr = load_and_normalize_audio(filepath)
    duration  = y_stereo.shape[1] / sr
    beat_info = analyze_beats(y_mono, sr)
    key, chroma = estimate_key_chroma(y_mono, sr)
    print(f"         {duration:.1f}s  |  {beat_info['tempo']:.1f} BPM  |  key={key}")
    return {
        "path":        filepath,
        "y_stereo":    y_stereo,
        "y_mono":      y_mono,
        "sr":          sr,
        "duration":    duration,
        "tempo":       beat_info["tempo"],
        "beat_times":  beat_info["beat_times"],
        "downbeats":   beat_info["downbeats"],
        "onset_env":   beat_info["onset_env"],
        "beat_period": beat_info["beat_period"],
        "key":         key,
        "chroma":      chroma,
    }


def select_best_pair(tracks: list, anchor: dict = None) -> tuple:
    """
    Pick the pair with the best combined BPM + harmonic compatibility (max 15% BPM spread).
    If anchor is provided, it is fixed as one side and the best match is found from tracks.
    """
    best_pair, best_score = None, -1.0
    pairs = (
        [(anchor, b) for b in tracks]
        if anchor else
        list(itertools.combinations(tracks, 2))
    )
    for a, b in pairs:
        bpm_diff_pct = abs(a["tempo"] - b["tempo"]) / max(a["tempo"], b["tempo"]) * 100.0
        if bpm_diff_pct > 15.0:
            continue
        score = max(0.0, 1.0 - bpm_diff_pct / 10.0) * 0.60 + chroma_similarity(a["chroma"], b["chroma"]) * 0.40
        if score > best_score:
            best_score, best_pair = score, (a, b)
    if best_pair is None:
        by_tempo = sorted(tracks, key=lambda t: t["tempo"])
        best_pair = (anchor, by_tempo[0]) if anchor else (by_tempo[0], by_tempo[1])
    return best_pair


def load_stems(stem_dir: Path, sr: int) -> dict:
    """Load the four Demucs stems as unnormalised stereo arrays (preserves relative levels)."""
    stems = {}
    for name in ("drums", "bass", "vocals", "other"):
        fpath = stem_dir / f"{name}.wav"
        if not fpath.exists():
            raise FileNotFoundError(f"Missing stem: {fpath}")
        y_stereo, _, _ = load_and_normalize_audio(fpath, normalize=False)
        stems[name] = y_stereo
    return stems


def main(force_a: str = None, force_b: str = None, force_exit_a: float = None, force_exit_b: float = None):
    for d in (STEMS_DIR, RENDERS_DIR, META_DIR):
        d.mkdir(parents=True, exist_ok=True)

    audio_files = find_audio_files(RAW_DIR)
    print(f"RAW_DIR : {RAW_DIR}")
    print(f"Files   : {[f.name for f in audio_files]}\n")
    if len(audio_files) < 2:
        print("ERROR: need at least 2 audio files in raw/")
        return

    # 1. Feature extraction
    print("=== 1. Feature extraction ===")
    tracks = [analyze_track(f) for f in audio_files]

    # 2. Pair selection
    print("\n=== 2. Select pair ===")
    by_stem = {t["path"].stem.lower(): t for t in tracks}
    if force_a and force_b:
        track_a = by_stem.get(force_a.lower())
        track_b = by_stem.get(force_b.lower())
        if not track_a or not track_b:
            print(f"ERROR: could not find '{force_a}' or '{force_b}'. Available: {list(by_stem)}")
            return
    elif force_a:
        track_a = by_stem.get(force_a.lower())
        if not track_a:
            print(f"ERROR: could not find '{force_a}'. Available: {list(by_stem)}")
            return
        _, track_b = select_best_pair([t for t in tracks if t is not track_a], anchor=track_a)
    elif force_b:
        track_b = by_stem.get(force_b.lower())
        if not track_b:
            print(f"ERROR: could not find '{force_b}'. Available: {list(by_stem)}")
            return
        track_a, _ = select_best_pair([t for t in tracks if t is not track_b], anchor=track_b)
    else:
        track_a, track_b = select_best_pair(tracks)
    print(f"  A: {track_a['path'].name}  ({track_a['tempo']:.1f} BPM, {track_a['key']})")
    print(f"  B: {track_b['path'].name}  ({track_b['tempo']:.1f} BPM, {track_b['key']})")

    # 3. Stem separation
    print("\n=== 3. Stem separation ===")
    stems_a = load_stems(run_demucs(track_a["path"], STEMS_DIR), track_a["sr"])
    stems_b = load_stems(run_demucs(track_b["path"], STEMS_DIR), track_b["sr"])

    # 4. Stem activity (frame-level RMS per stem, used for cue detection)
    print("\n=== 4. Stem activity ===")
    vocal_rms_a, frame_times_a = compute_stem_rms(stems_a["vocals"], track_a["sr"])
    drum_rms_a,  _             = compute_stem_rms(stems_a["drums"],  track_a["sr"])
    bass_rms_a,  _             = compute_stem_rms(stems_a["bass"],   track_a["sr"])
    vocal_rms_b, frame_times_b = compute_stem_rms(stems_b["vocals"], track_b["sr"])
    drum_rms_b,  _             = compute_stem_rms(stems_b["drums"],  track_b["sr"])
    bass_rms_b,  _             = compute_stem_rms(stems_b["bass"],   track_b["sr"])

    # 5. Cue detection
    print("\n=== 5. Cue detection ===")
    cues_a = detect_cue_zones(
        track_a["beat_times"], track_a["downbeats"], track_a["onset_env"],
        vocal_rms_a, drum_rms_a, bass_rms_a, frame_times_a, track_a["duration"],
    )
    cues_b = detect_cue_zones(
        track_b["beat_times"], track_b["downbeats"], track_b["onset_env"],
        vocal_rms_b, drum_rms_b, bass_rms_b, frame_times_b, track_b["duration"],
    )
    print(f"  A  safe_exit={cues_a['safe_exit']:.1f}s  drum_outro={cues_a['drum_outro']:.1f}s  low_vocal={cues_a['low_vocal']:.1f}s")
    print(f"  B  groove_start={cues_b['groove_start']:.1f}s  vocal_entry={cues_b['vocal_entry']:.1f}s")

    # Manual cue overrides (--exit-a / --exit-b)
    if force_exit_a is not None:
        for key in ("safe_exit", "drum_outro", "low_vocal"):
            cues_a[key] = force_exit_a
        print(f"  [override] Track A exit forced to {force_exit_a:.1f}s")
    if force_exit_b is not None:
        for key in ("groove_start", "vocal_entry"):
            cues_b[key] = force_exit_b
        print(f"  [override] Track B entry forced to {force_exit_b:.1f}s")

    # 6. Candidate generation + scoring
    print("\n=== 6. Candidates ===")
    candidates = score_candidates(generate_transition_candidates(
        track_a, track_b, cues_a, cues_b,
        vocal_rms_a, vocal_rms_b, frame_times_a, frame_times_b,
    ))
    for c in candidates:
        print(f"  [{c['score']:.3f}] {c['strategy']:12s}  stretch={c['stretch_pct']:.1f}%  "
              f"harmonic={c['harmonic_score']:.2f}  vocal_clash={c['vocal_clash_score']:.2f}")
    best = candidates[0]
    print(f"  → {best['strategy']}  (score={best['score']:.3f})")

    # 7. Render
    print("\n=== 7. Render ===")
    name = f"{track_a['path'].stem}_into_{track_b['path'].stem}_{best['strategy']}"
    out_wav = RENDERS_DIR / f"{name}.wav"
    render_transition(stems_a, stems_b, best, track_a, track_b, track_a["sr"], out_wav)

    export_metadata(best, META_DIR / f"{name}.json")
    print(f"\nAudio    : {out_wav}")
    print(f"Metadata : {META_DIR / f'{name}.json'}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="DJ transition engine")
    p.add_argument("--track-a", default=None, help="Force Track A (auto-selects best B if --track-b omitted)")
    p.add_argument("--track-b", default=None, help="Force Track B (auto-selects best A if --track-a omitted)")
    p.add_argument("--exit-a",  type=float, default=None, help="Override Track A exit cue point in seconds")
    p.add_argument("--exit-b",  type=float, default=None, help="Override Track B entry cue point in seconds")
    args = p.parse_args()
    main(force_a=args.track_a, force_b=args.track_b, force_exit_a=args.exit_a, force_exit_b=args.exit_b)
