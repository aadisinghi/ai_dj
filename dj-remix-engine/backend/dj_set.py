"""
DJ Set builder: orders N songs, renders transitions between each adjacent pair,
and assembles a single continuous mix WAV.

Usage:
    python dj_set.py [--songs A B C D] [--total 240] [--transition 32] [--n 4]

Options:
    --songs      Force a specific song order (by filename stem, space-separated).
                 If omitted, AI picks the order — logged in the decision JSON.
    --total      Total target duration in seconds  (default 240 = 4 minutes)
    --transition Duration of each transition window (default 32s)
    --n          Number of songs to include         (default 4)
    --exit-times Comma-separated exit cues in seconds, one per transition
                 e.g. --exit-times 56,120,88  (overrides AI cue detection)

Every AI decision is recorded in data/renders/<set_name>_log.json.
"""

import sys, json, datetime, itertools, re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import soundfile as sf
import librosa

from core.load_audio import load_and_normalize_audio
from core.separate_stems import run_demucs
from core.analyze_beats import analyze_beats, HOP_LENGTH
from core.analyze_harmony import estimate_key_chroma, chroma_similarity
from core.detect_cues import detect_cue_zones
from core.generate_candidates import generate_transition_candidates
from core.score_candidates import score_candidates
from core.render_transition import render_transition

# CUE-DETR is available as an optional tool — import lazily when needed
# from core.detect_cues_detr import detect_cue_points

_BACKEND    = Path(__file__).parent.resolve()
RAW_DIR     = (_BACKEND / "../../raw").resolve()
DATA_DIR    = (_BACKEND / "../data").resolve()
STEMS_DIR   = DATA_DIR / "stems"
RENDERS_DIR = DATA_DIR / "renders"
META_DIR    = DATA_DIR / "metadata"


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

def _extract(y_stereo: np.ndarray, start_s: float, end_s: float, sr: int) -> np.ndarray:
    """Slice a stereo (2, N) array between start_s and end_s, zero-padding if needed."""
    s = max(0, int(start_s * sr))
    e = int(end_s * sr)
    n = e - s
    total = y_stereo.shape[1]
    if s >= total:
        return np.zeros((2, n), dtype=np.float32)
    chunk = y_stereo[:, s:min(e, total)].astype(np.float32)
    if chunk.shape[1] < n:
        chunk = np.concatenate([chunk, np.zeros((2, n - chunk.shape[1]), dtype=np.float32)], axis=1)
    return chunk


def _crossfade(a: np.ndarray, b: np.ndarray, sr: int, fade_ms: int = 80) -> np.ndarray:
    """
    Overlap-add join: fade out end of `a`, fade in start of `b`.
    The overlap region is mixed — total length = len(a) + len(b) - fade_n.
    """
    fade_n = min(int(fade_ms * sr / 1000), a.shape[1], b.shape[1])
    env_out = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
    env_in  = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    overlap = a[:, -fade_n:] * env_out + b[:, :fade_n] * env_in
    return np.concatenate([a[:, :-fade_n], overlap, b[:, fade_n:]], axis=1)


def _normalise(y: np.ndarray, target_peak: float = 0.92) -> np.ndarray:
    peak = float(np.max(np.abs(y)))
    return y * (target_peak / peak) if peak > 1e-6 else y


def _canonical_title(stem: str) -> str:
    """Strip version/format/quality tags so duplicate versions of the same song collapse."""
    s = stem
    # Remove parenthetical tags: (Official Video), (2012 Remaster), (Audio), etc.
    s = re.sub(r'\s*\([^)]*\)', '', s)
    # Remove bracketed tags: [Official Video], [4K], etc.
    s = re.sub(r'\s*\[[^\]]*\]', '', s)
    # Drop everything after YouTube-style separators: "_ Channel", "| Label"
    s = re.sub(r'\s*[_|]\s*.+$', '', s)
    # Drop leading "Artist - " prefix so "MJ - Billie Jean" and "Billie Jean" match
    s = re.sub(r'^[^-]+-\s*', '', s)
    return re.sub(r'\s+', ' ', s).strip().lower()


def _dedup(audio_files: list) -> list:
    """One file per canonical title — keeps the first occurrence encountered."""
    seen, out = {}, []
    for f in audio_files:
        key = _canonical_title(f.stem)
        if key not in seen:
            seen[key] = f
            out.append(f)
    return out


# ---------------------------------------------------------------------------
# Feature extraction (reuses existing core modules)
# ---------------------------------------------------------------------------

def _analyse(filepath: Path) -> dict:
    print(f"  [analyse] {filepath.name}")
    y_stereo, y_mono, sr = load_and_normalize_audio(filepath)
    beat_info = analyze_beats(y_mono, sr)
    key, chroma = estimate_key_chroma(y_mono, sr)
    return {
        "path": filepath, "y_stereo": y_stereo, "y_mono": y_mono, "sr": sr,
        "duration": y_stereo.shape[1] / sr,
        "tempo": beat_info["tempo"], "beat_times": beat_info["beat_times"],
        "downbeats": beat_info["downbeats"], "onset_env": beat_info["onset_env"],
        "key": key, "chroma": chroma,
    }


def _stem_rms(y_stereo: np.ndarray, sr: int) -> tuple:
    y_mono = librosa.to_mono(y_stereo)
    rms    = librosa.feature.rms(y=y_mono.astype(np.float32), hop_length=HOP_LENGTH)[0]
    times  = librosa.times_like(rms, sr=sr, hop_length=HOP_LENGTH)
    return rms.astype(np.float32), times.astype(np.float32)


def _load_stems(stem_dir: Path, sr: int) -> dict:
    stems = {}
    for name in ("drums", "bass", "vocals", "other"):
        y, _, _ = load_and_normalize_audio(stem_dir / f"{name}.wav", normalize=False)
        stems[name] = y
    return stems


# ---------------------------------------------------------------------------
# Song ordering
# ---------------------------------------------------------------------------

def _pair_score(a: dict, b: dict) -> float:
    bpm_diff_pct = abs(a["tempo"] - b["tempo"]) / max(a["tempo"], b["tempo"]) * 100.0
    if bpm_diff_pct > 15.0:
        return 0.0
    return max(0.0, 1.0 - bpm_diff_pct / 10.0) * 0.60 + chroma_similarity(a["chroma"], b["chroma"]) * 0.40


def order_songs_greedy(tracks: list, n: int, ai_log: list, pinned_start=None) -> list:
    """
    Greedy nearest-neighbour ordering maximising pairwise BPM + harmonic score.

    If pinned_start is given (a track dict), that track is forced as position 1
    and the algorithm greedily fills the remaining n-1 slots from there.
    Otherwise the algorithm picks its own starting track.
    """
    pool = tracks[:]

    # Full compatibility matrix
    matrix = {}
    for a in pool:
        for b in pool:
            if a is not b:
                matrix[(a["path"].stem, b["path"].stem)] = round(_pair_score(a, b), 4)

    avg = {t["path"].stem: np.mean([matrix.get((t["path"].stem, o["path"].stem), 0)
                                     for o in pool if o is not t])
           for t in pool}

    if pinned_start is not None:
        start = pinned_start
        user_pinned = True
    else:
        start = max(pool, key=lambda t: avg[t["path"].stem])
        user_pinned = False

    ordered = [start]
    remaining = [t for t in pool if t is not start]
    while len(ordered) < n and remaining:
        last = ordered[-1]
        nxt  = max(remaining, key=lambda t: matrix.get((last["path"].stem, t["path"].stem), 0))
        ordered.append(nxt)
        remaining.remove(nxt)

    ai_log.append({
        "step": "song_ordering",
        "ai_made_decision": not user_pinned,
        "method": "greedy_pairwise_compatibility",
        "rationale": (
            ("First song pinned by user; " if user_pinned else "")
            + "Each subsequent song chosen to maximise BPM+harmonic score with the preceding one."
        ),
        "pinned_first_track": start["path"].stem if user_pinned else None,
        "starting_track": start["path"].stem,
        "average_scores": {k: round(v, 4) for k, v in avg.items()},
        "compatibility_matrix": {f"{a}→{b}": v for (a, b), v in matrix.items()},
        "result": [t["path"].stem for t in ordered],
    })
    return ordered


# ---------------------------------------------------------------------------
# Cue-point helpers
# ---------------------------------------------------------------------------

def _find_exit_cue(
    track: dict, stems: dict, target_s: float,
    window_s: float = 20.0, vocal_threshold: float = 0.25,
) -> float:
    """
    Find the best exit cue near target_s using vocal and drum stem analysis.

    Scores each beat in a ±window_s window around target_s by:
      low vocal activity (55%) + drum presence (25%) + proximity to target (20%).
    Hard-rejects any beat where vocal RMS ≥ vocal_threshold (no mid-phrase cuts).
    Expands the window progressively if no qualifying beat is found.
    """
    sr       = track["sr"]
    bt       = track["beat_times"]
    duration = track["duration"]

    vocal_rms, frame_times = _stem_rms(stems["vocals"], sr)
    drum_rms,  _           = _stem_rms(stems["drums"],  sr)
    v_norm = vocal_rms / (np.max(vocal_rms) + 1e-8)
    d_norm = drum_rms  / (np.max(drum_rms)  + 1e-8)

    def _search(lo, hi):
        candidates = []
        for db_t in bt:
            if not (lo <= db_t <= hi):
                continue
            fi     = int(np.argmin(np.abs(frame_times - db_t)))
            fi_lo  = max(0, fi - 4)
            fi_hi  = min(len(v_norm) - 1, fi + 4)
            local_v = float(np.mean(v_norm[fi_lo:fi_hi + 1]))
            if local_v >= vocal_threshold:
                continue
            local_d   = float(np.mean(d_norm[fi_lo:fi_hi + 1]))
            proximity = 1.0 - abs(db_t - target_s) / (max(hi - lo, 1.0))
            score     = (1.0 - local_v) * 0.55 + local_d * 0.25 + proximity * 0.20
            candidates.append((score, db_t))
        return max(candidates, key=lambda x: x[0]) if candidates else None

    lo = max(5.0, target_s - window_s)
    hi = min(duration - 5.0, target_s + window_s)
    result = _search(lo, hi)

    for expanded in (window_s * 2, window_s * 3, duration):
        if result:
            break
        lo = max(5.0, target_s - expanded)
        hi = min(duration - 5.0, target_s + expanded)
        result = _search(lo, hi)

    if result:
        return float(result[1])
    return float(bt[int(np.argmin(np.abs(bt - target_s)))])


def _find_entry_cue(track: dict, stems: dict) -> float:
    """
    Return the first detected beat at or after 2s — the musical beginning of the track.
    """
    bt = track["beat_times"]
    if len(bt) == 0:
        return 0.0
    candidates = bt[bt >= 2.0]
    return float(candidates[0]) if len(candidates) > 0 else float(bt[0])


def _load_or_detect_detr_cues(filepath: Path) -> list:
    """
    Optional utility: load CUE-DETR cue points from a cached JSON next to the audio
    file, or run the detector if no cache exists. Not used in the default pipeline —
    call explicitly to experiment with model-driven cue selection.
    """
    from core.detect_cues_detr import detect_cue_points
    cache = filepath.parent / f"{filepath.stem}_cue_points.json"
    if cache.exists():
        data = json.loads(cache.read_text())
        cues = data.get("cue_points_s", [])
        print(f"  [cue-detr] {filepath.stem[:40]}: {len(cues)} cue points (cached)")
        return cues
    print(f"  [cue-detr] Running detector on {filepath.name} ...")
    cues = detect_cue_points(filepath)
    cache.write_text(json.dumps({"file": str(filepath), "cue_points_s": cues}, indent=2))
    return cues


# ---------------------------------------------------------------------------
# Transition rendering wrapper (adds decision logging)
# ---------------------------------------------------------------------------

def _render_one_transition(
    track_a: dict, track_b: dict,
    stems_a: dict, stems_b: dict,
    exit_cue_a: float, entry_cue_b: float,
    transition_length: float,
    out_path: Path,
    ai_log: list,
) -> tuple:
    """Generate candidates, pick best, render, log everything.

    Returns (audio_array, stretch_ratio, actual_entry_t) so the caller can
    correctly compute where song B's playhead is after the stretched transition.
    actual_entry_t is the beat-snapped entry time render_transition uses internally.
    """
    sr = track_a["sr"]

    vocal_rms_a, ft_a = _stem_rms(stems_a["vocals"], sr)
    drum_rms_a,  _    = _stem_rms(stems_a["drums"],  sr)
    bass_rms_a,  _    = _stem_rms(stems_a["bass"],   sr)
    vocal_rms_b, ft_b = _stem_rms(stems_b["vocals"], sr)
    drum_rms_b,  _    = _stem_rms(stems_b["drums"],  sr)
    bass_rms_b,  _    = _stem_rms(stems_b["bass"],   sr)

    # Each strategy gets its own cue time: safe_exit / drum_outro / low_vocal for A,
    # groove_start / vocal_entry for B — all derived from stem RMS analysis.
    cues_a = detect_cue_zones(
        track_a["beat_times"], track_a["downbeats"], track_a["onset_env"],
        vocal_rms_a, drum_rms_a, bass_rms_a, ft_a, track_a["duration"],
    )
    cues_b = detect_cue_zones(
        track_b["beat_times"], track_b["downbeats"], track_b["onset_env"],
        vocal_rms_b, drum_rms_b, bass_rms_b, ft_b, track_b["duration"],
    )

    candidates = score_candidates(generate_transition_candidates(
        track_a, track_b, cues_a, cues_b,
        vocal_rms_a, vocal_rms_b, ft_a, ft_b,
        transition_length=transition_length,
    ))
    best = candidates[0]
    stretch_ratio = float(best.get("stretch_ratio", 1.0))

    # Compute the beat-snapped entry time that render_transition will use internally,
    # so the caller can place song B's standalone segment at the correct position.
    actual_entry_t = float(best["track_b_entry"])
    bt_b = track_b.get("beat_times", np.array([]))
    if len(bt_b) > 0:
        actual_entry_t = float(bt_b[int(np.argmin(np.abs(bt_b - actual_entry_t)))])

    ai_log.append({
        "step": f"transition_{track_a['path'].stem}_to_{track_b['path'].stem}",
        "ai_made_decision": False,
        "method": "rule_based_scoring",
        "rule": "deterministic hard-rule scorer: BPM stretch %, harmonic similarity, vocal clash, length",
        "exit_cue_a_s":    round(exit_cue_a, 3),
        "entry_cue_b_s":   round(entry_cue_b, 3),
        "stretch_ratio":   round(stretch_ratio, 6),
        "selected_strategy": best["strategy"],
        "selected_score":    best["score"],
        "all_candidates": [
            {"strategy": c["strategy"], "score": c["score"],
             "harmonic": c["harmonic_score"], "vocal_clash": c["vocal_clash_score"],
             "stretch_pct": c["stretch_pct"]}
            for c in candidates
        ],
    })

    render_transition(stems_a, stems_b, best, track_a, track_b, sr, out_path,
                      transition_length=transition_length)

    y, _ = sf.read(str(out_path), dtype="float32", always_2d=True)
    out_path.unlink()   # intermediate file — delete after reading into memory
    return y.T, stretch_ratio, actual_entry_t  # (2, N), stretch_ratio, actual_entry_t


# ---------------------------------------------------------------------------
# Set assembly
# ---------------------------------------------------------------------------

def build_set(
    ordered_tracks: list,
    stems_map: dict,
    total_duration: float,
    transition_length: float,
    forced_exit_times: list,
    ai_log: list,
) -> tuple:
    """
    Assemble the full continuous mix.

    Returns (mix_audio, timeline) where timeline is a list of dicts
    describing what plays when.
    """
    n         = len(ordered_tracks)
    n_trans   = n - 1
    standalone = (total_duration - n_trans * transition_length) / n
    sr        = ordered_tracks[0]["sr"]

    print(f"\n  Standalone per song : {standalone:.1f}s")
    print(f"  Transitions         : {n_trans} × {transition_length:.0f}s")
    print(f"  Target total        : {total_duration:.0f}s\n")

    segments   = []   # list of (2, N) float32 arrays in assembly order
    timeline   = []
    t_cursor   = 0.0  # running time pointer for the timeline

    # --- Song 1: intro segment (always starts from the top) ------------------
    t1 = ordered_tracks[0]
    stems1 = stems_map[t1["path"].stem]

    intro_start = 0.0   # first song always plays from the beginning
    intro_end_target = intro_start + standalone

    if forced_exit_times and len(forced_exit_times) >= 1:
        exit1 = forced_exit_times[0]
        ai_log.append({
            "step": f"exit_cue_{t1['path'].stem}",
            "ai_made_decision": False,
            "method": "user_override",
            "chosen_s": round(exit1, 2),
        })
    else:
        exit1 = _find_exit_cue(t1, stems1, intro_end_target)
        ai_log.append({
            "step": f"exit_cue_{t1['path'].stem}",
            "ai_made_decision": False,
            "method": "vocal_drum_stem_analysis",
            "description": "Beat scored by vocal quietness (55%), drum presence (25%), proximity to target (20%). Hard reject if vocal RMS >= 0.25.",
            "target_s": round(intro_end_target, 2),
            "chosen_s": round(exit1, 2),
        })

    seg = _extract(t1["y_stereo"], intro_start, exit1, sr)
    segments.append(seg)
    play_dur = exit1 - intro_start
    timeline.append({"song": t1["path"].stem, "from_s": round(intro_start, 2),
                     "to_s": round(exit1, 2), "play_duration_s": round(play_dur, 2),
                     "set_time_s": round(t_cursor, 2)})
    t_cursor += play_dur
    print(f"  [{t1['path'].stem}] intro  {intro_start:.1f}s → {exit1:.1f}s  ({play_dur:.1f}s)")

    # --- Transitions + middle/outro segments ----------------------------------
    # standalone_ends tracks the exact audio position where each song's standalone
    # segment ends. Used as the exit cue for the next transition so there is never
    # a position jump between a standalone segment and the transition that follows it.
    standalone_ends = {t1["path"].stem: exit1}

    for i in range(n_trans):
        ta = ordered_tracks[i]
        tb = ordered_tracks[i + 1]
        stems_a = stems_map[ta["path"].stem]
        stems_b = stems_map[tb["path"].stem]

        # Entry cue for track B
        entry_b = _find_entry_cue(tb, stems_b)
        ai_log.append({
            "step": f"entry_cue_{tb['path'].stem}",
            "ai_made_decision": False,
            "method": "first_beat_after_2s",
            "description": "First detected beat at or after 2s — places entry at the actual musical beginning of the track.",
            "chosen_s": round(entry_b, 2),
        })

        # Exit cue for track A.
        # For i=0 the exit was already computed as exit1 above.
        # For middle tracks, target the standalone segment end (accounts for stretch)
        # and search near that position using vocal/drum analysis.
        if forced_exit_times and len(forced_exit_times) > i:
            exit_a = forced_exit_times[i]
            ai_log.append({
                "step": f"exit_cue_{ta['path'].stem}",
                "ai_made_decision": False,
                "method": "user_override",
                "chosen_s": round(exit_a, 2),
            })
        elif i == 0:
            exit_a = exit1
        else:
            exit_target = standalone_ends[ta["path"].stem]
            exit_a = _find_exit_cue(ta, stems_a, exit_target)
            ai_log.append({
                "step": f"exit_cue_{ta['path'].stem}",
                "ai_made_decision": False,
                "method": "vocal_drum_stem_analysis",
                "description": "Beat scored by vocal quietness (55%), drum presence (25%), proximity to target (20%). Hard reject if vocal RMS >= 0.25.",
                "target_s": round(exit_target, 2),
                "chosen_s": round(exit_a, 2),
            })

        # Render transition; get stretch_ratio so we can place B's playhead correctly
        trans_path = RENDERS_DIR / f"_set_trans_{i+1}_{ta['path'].stem}_to_{tb['path'].stem}.wav"
        print(f"  [transition {i+1}] {ta['path'].stem} → {tb['path'].stem}  "
              f"(exit {exit_a:.1f}s, entry {entry_b:.1f}s)")
        trans_audio, stretch_ratio, actual_entry_b = _render_one_transition(
            ta, tb, stems_a, stems_b,
            exit_a, entry_b, transition_length, trans_path, ai_log
        )

        timeline.append({
            "transition": f"{ta['path'].stem} → {tb['path'].stem}",
            "exit_cue_a_s": round(exit_a, 2), "entry_cue_b_s": round(entry_b, 2),
            "duration_s": round(transition_length, 2),
            "set_time_s": round(t_cursor, 2),
        })
        segments.append(trans_audio)
        t_cursor += transition_length

        # Standalone segment of track B (middle or outro).
        # Use actual_entry_b (the beat-snapped cue that render_transition used) not
        # entry_b (first-beat-after-2s) so the standalone continues from exactly where
        # the transition left off in song B's audio — no backward/forward jump.
        play_start_b = actual_entry_b + transition_length * stretch_ratio
        is_last      = (i == n_trans - 1)
        play_end_b   = play_start_b + standalone

        # Record where B's standalone ends so the next transition can exit cleanly
        standalone_ends[tb["path"].stem] = play_end_b

        seg_b = _extract(tb["y_stereo"], play_start_b, play_end_b, sr)
        segments.append(seg_b)
        play_dur_b = play_end_b - play_start_b
        label = "outro" if is_last else "middle"
        timeline.append({
            "song": tb["path"].stem, "label": label,
            "from_s": round(play_start_b, 2), "to_s": round(play_end_b, 2),
            "play_duration_s": round(play_dur_b, 2), "set_time_s": round(t_cursor, 2),
        })
        t_cursor += play_dur_b
        print(f"  [{tb['path'].stem}] {label}  {play_start_b:.1f}s → {play_end_b:.1f}s  ({play_dur_b:.1f}s)")

    # --- Assemble with crossfades --------------------------------------------
    print("\n  Assembling segments ...")
    mix = segments[0]
    for seg in segments[1:]:
        mix = _crossfade(mix, seg, sr, fade_ms=80)

    mix = _normalise(mix)
    return mix, timeline, sr


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(
    forced_songs: list  = None,
    first_song: str     = None,
    total_duration: float = 240.0,
    transition_length: float = 32.0,
    n_songs: int          = 4,
    forced_exit_times: list = None,
    raw_dirs: list = None,
):
    dirs = [Path(d) for d in raw_dirs] if raw_dirs else [RAW_DIR]
    stems_dir   = DATA_DIR / "stems"
    renders_dir = DATA_DIR / "renders"
    meta_dir    = DATA_DIR / "metadata"
    for d in (stems_dir, renders_dir, meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    global STEMS_DIR, RENDERS_DIR, META_DIR
    STEMS_DIR, RENDERS_DIR, META_DIR = stems_dir, renders_dir, meta_dir

    exclude = ("remix", "transition", "_mix", "_into_", "_set_")
    audio_files = sorted(
        f
        for raw_dir in dirs
        for f in raw_dir.iterdir()
        if f.suffix.lower() in (".wav", ".mp3", ".flac", ".m4a")
        and not any(kw in f.stem.lower() for kw in exclude)
    )
    before = len(audio_files)
    if not forced_songs:
        audio_files = _dedup(audio_files)
    print(f"Found {before} tracks across {len(dirs)} director{'y' if len(dirs)==1 else 'ies'}"
          + (f" → {len(audio_files)} after deduplication" if not forced_songs else "")
          + "\n")

    # 1. Feature extraction
    print("=== 1. Feature extraction ===")
    all_tracks = [_analyse(f) for f in audio_files]

    ai_log = []
    user_ordered = bool(forced_songs)

    # 2. Song ordering
    print("\n=== 2. Song ordering ===")
    if forced_songs:
        by_stem = {t["path"].stem.lower(): t for t in all_tracks}
        ordered = [by_stem[s.lower()] for s in forced_songs if s.lower() in by_stem]
        if len(ordered) != len(forced_songs):
            missing = [s for s in forced_songs if s.lower() not in by_stem]
            print(f"ERROR: could not find {missing}")
            return
        ai_log.append({
            "step": "song_ordering",
            "ai_made_decision": False,
            "note": "User specified song order explicitly.",
            "result": [t["path"].stem for t in ordered],
        })
    else:
        by_stem = {t["path"].stem.lower(): t for t in all_tracks}
        pinned = by_stem.get(first_song.lower()) if first_song else None
        if first_song and pinned is None:
            print(f"ERROR: --first-song '{first_song}' not found in library")
            return
        ordered = order_songs_greedy(all_tracks, n_songs, ai_log, pinned_start=pinned)

    ordered = ordered[:n_songs]
    print("  Order:", " → ".join(t["path"].stem[:25] for t in ordered))
    for t in ordered:
        print(f"    {t['path'].stem[:46]:<46}  {t['tempo']:.1f} BPM  key={t['key']}")

    # 3. Stem separation
    print("\n=== 3. Stem separation ===")
    stems_map = {}
    for t in ordered:
        stem_dir = run_demucs(t["path"], STEMS_DIR)
        stems_map[t["path"].stem] = _load_stems(stem_dir, t["sr"])

    # 4. Build set
    print("\n=== 4. Building set ===")
    mix, timeline, sr = build_set(
        ordered, stems_map,
        total_duration, transition_length,
        forced_exit_times or [], ai_log,
    )

    actual_duration = mix.shape[1] / sr
    print(f"\n  Actual duration: {actual_duration:.1f}s  ({actual_duration/60:.2f} min)")

    # 5. Export
    # Truncate each song name to 18 chars to avoid OS filename limits
    def _short(name):
        return "".join(c for c in name if c.isalnum() or c in "_-")[:18]
    set_name = "_".join(_short(t["path"].stem) for t in ordered)
    out_wav  = RENDERS_DIR / f"SET_{set_name}.wav"
    sf.write(str(out_wav), mix.T.astype(np.float32), sr, subtype="FLOAT")
    print(f"\n=== Done ===")
    print(f"  Mix   : {out_wav}")

    # 6. Decision log
    log = {
        "ai_used": True,
        "description": (
            "AI was used to order songs (unless user-specified), select transition cue points, "
            "and choose transition strategies. See 'decisions' for step-by-step rationale."
        ),
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "parameters": {
            "total_duration_s":    total_duration,
            "n_songs":             n_songs,
            "transition_length_s": transition_length,
            "standalone_per_song_s": round((total_duration - (n_songs - 1) * transition_length) / n_songs, 2),
            "user_specified_order": user_ordered,
        },
        "song_order": [t["path"].stem for t in ordered],
        "decisions":  ai_log,
        "set_timeline": timeline,
        "output": {
            "file": str(out_wav),
            "actual_duration_s": round(actual_duration, 2),
            "actual_duration_min": round(actual_duration / 60, 2),
        },
    }
    log_path = RENDERS_DIR / f"SET_{set_name}_log.json"
    log["output"]["file"] = str(out_wav)
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2, default=str)
    print(f"  Log   : {log_path}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="DJ Set builder")
    p.add_argument("--songs",       nargs="+", default=None,
                   help="Force song order (filename stems, space-separated)")
    p.add_argument("--first-song",  type=str,   default=None,
                   help="Pin the first song (filename stem); algorithm picks the rest")
    p.add_argument("--total",       type=float, default=240.0,
                   help="Total set duration in seconds (default 240)")
    p.add_argument("--transition",  type=float, default=32.0,
                   help="Each transition window length in seconds (default 32)")
    p.add_argument("--n",           type=int,   default=4,
                   help="Number of songs in the set (default 4)")
    p.add_argument("--exit-times",  type=str,   default=None,
                   help="Comma-separated exit cues in seconds, one per transition "
                        "e.g. '56,120,88'")
    p.add_argument("--raw-dir",    nargs="+",  default=None,
                   help="One or more source directories (space-separated)")
    args = p.parse_args()

    exit_times = [float(x) for x in args.exit_times.split(",")] if args.exit_times else None
    main(
        forced_songs=args.songs,
        first_song=args.first_song,
        total_duration=args.total,
        transition_length=args.transition,
        n_songs=args.n,
        forced_exit_times=exit_times,
        raw_dirs=args.raw_dir,
    )
