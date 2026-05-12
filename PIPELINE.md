# DJ Remix Engine — End-to-End Pipeline

---

## Step 1 · Raw WAV Input

Every track starts as a WAV file sitting in `Raw_Wavs/`. The directory currently holds ~182 files at 44.1 kHz stereo, sourced from YouTube downloads. File names are unstructured (e.g. `Michael Jackson - Rock With You (Official Video - Upscaled).wav`) and there are often multiple copies of the same song under different names. No metadata beyond the filename exists at this stage — no BPM tag, no key tag, no cue markers.

**Pros:** WAV is lossless and unambiguous — no codec artefacts, no variable bit-rate surprises, no decoding overhead during analysis. **Cons:** YouTube-ripped files have inconsistent loudness, stereo width, and EQ treatment; some are mono-summed to stereo; the intro/outro silence lengths vary wildly between uploads; and duplicate versions of the same track (official video vs. audio-only vs. remaster) pollute the library without any programmatic way to know which is higher quality.

**Improvements:** Normalise and tag the library once with a dedicated tool (e.g. beets + ReplayGain). Store canonical source quality (bit depth, sample rate, origin) in a sidecar JSON so downstream steps can rank duplicates instead of keeping whichever appears first alphabetically.

---

## Step 2 · Library Scan & Deduplication

`main()` in `dj_set.py` lists all `.wav/.mp3/.flac/.m4a` files in the configured raw directory, then calls `_dedup()` to collapse duplicates. Deduplication works by stripping parenthetical suffixes (`(Official Video)`, `(2012 Remaster)`, `[4K]`), dropping YouTube-style `_ Channel` or `| Label` separators, and removing the leading `Artist – ` prefix so `MJ – Billie Jean` and `Billie Jean` reduce to the same canonical key. Only the first occurrence (alphabetically) survives.

**Pros:** Simple and fast; handles the most common YouTube naming patterns without any external database. **Cons:** The regex stripping is brittle — `Beat It | State of Shock (Immortal Version)` and `Beat It` both reduce to `beat it` and the better-quality file might be discarded. The dedup is also skipped entirely when `--songs` is passed, so manual runs can accidentally include two versions of the same track.

**Improvements:** Score duplicates by audio quality (sample rate × bit depth) rather than alphabetical order. Add MusicBrainz or AcoustID fingerprinting so the same song under completely different filenames is still caught.

---

## Step 3 · Audio Loading & Normalization

`load_and_normalize_audio()` uses librosa to resample every file to a fixed 44 100 Hz, producing a `(2, N)` stereo float32 array for rendering and a `(N,)` mono float32 array for analysis. If `normalize=True`, both arrays are peak-normalised so the loudest sample is at ±1.0. This normalisation is applied to every track independently before any comparison or mix happens.

**Pros:** Fixed sample rate eliminates all downstream resampling complexity; peak normalisation ensures loud tracks don't dominate soft ones during mixing. **Cons:** Peak normalisation is the wrong loudness standard for DJ use — a heavily compressed EDM track and a dynamic live recording can both peak at 1.0 but sound wildly different in perceived loudness. The stereo image is also silently mono-summed if librosa loads a mono file, which loses the original pan information.

**Improvements:** Replace peak normalisation with EBU R128 / LUFS loudness matching. Detect and preserve true stereo vs. mono files separately. Load at the Demucs native sample rate (44 100 Hz — currently consistent, but would break if the model changes).

---

## Step 4 · Beat Analysis

`analyze_beats()` calls `librosa.beat.beat_track()` on the mono signal at hop length 512, which returns an estimated BPM and an array of beat frame indices. These are converted to timestamps. Every fourth beat is labelled a downbeat (a fixed-period approximation). An onset strength envelope is also computed and stored for use in cue detection.

**Pros:** Fast and dependency-free; librosa's beat tracker handles most 4/4 house, pop, and disco reliably. **Cons:** The tracker struggles with tracks that have a rubato intro, a half-time feel, or a double-time section — it will report the wrong global BPM and misalign every subsequent decision. The `[::4]` downbeat approximation is not real downbeat detection; it's just every fourth beat from wherever the tracker started, which can be offset by one or two beats. For tracks like Rasputin that have irregular rhythmic phrases this is particularly unreliable.

**Improvements:** Use Madmom's DBN beat tracker for more accurate downbeat estimation. Cache the beat grid per-file so it is not recomputed every run. Add a confidence/stability score so the ordering algorithm can penalise tracks with unstable tempos.

---

## Step 5 · Harmonic Analysis

`estimate_key_chroma()` computes a constant-Q chroma feature (`chroma_cqt`) from the mono signal and returns the key as the pitch class with the highest mean chroma energy, plus the raw chroma matrix for pairwise comparison. `chroma_similarity()` computes cosine similarity between the mean chroma vectors of two tracks — this number drives 40 % of the pairwise compatibility score in ordering.

**Pros:** CQT chroma is robust to timbre differences and works well across genres. Cosine similarity is a sensible distance for pitch-class distributions. **Cons:** The key estimator uses only the strongest mean pitch class, ignoring whether the track is major or minor — two tracks in C major and C minor score identically on key but will sound dissonant together. The mean chroma vector also smears the entire song into one vector, so a track that modulates halfway through appears as a blended key.

**Improvements:** Use the Krumhansl-Kessler or Temperley–de Clercq–Temperley profiles for proper major/minor key distinction. Apply the Camelot Wheel (harmonic mixing wheel) to penalise incompatible key pairs rather than relying on raw cosine similarity. Segment the chroma by structural section and use the outro section's chroma for exit scoring.

---

## Step 6 · Song Ordering

`order_songs_greedy()` builds a full pairwise compatibility matrix where each score is `0.60 × (1 − BPM_diff_pct / 10) + 0.40 × chroma_similarity`, with any pair whose BPM differs by more than 15 % scoring zero. The algorithm starts from the track with the highest mean outgoing score (or a user-pinned track) and greedily appends the highest-scoring remaining track at each step. `--first-song` lets the user pin song 1 while the algorithm fills the rest.

**Pros:** The greedy approach is O(n²) in the matrix build and O(n) in the traversal — fast even on a 182-track library. The BPM + harmonic dual metric captures the two most important DJ compatibility factors. **Cons:** Greedy nearest-neighbour is provably suboptimal — it can paint itself into a corner where the best local choice leads to a terrible last transition. The 60/40 BPM/harmonic split is hardcoded and not tuned to any listening data. The algorithm has no concept of energy arc (build → peak → cooldown) or genre flow, so it will happily sequence a house banger into a slow ballad if their BPM and chroma happen to align.

**Improvements:** Replace greedy with a beam search or dynamic programming solver (feasible for n ≤ 20). Add an energy/danceability feature (e.g. from Essentia) and include it in the score. Model a desired energy arc (e.g. low → high → low) as a constraint. Learn the weights from human-rated DJ sets rather than hard-coding them.

---

## Step 7 · CUE-DETR Cue Point Detection

`detect_cue_points()` converts each selected track's audio to a mel-spectrogram, renders it as a viridis-coloured RGB image, and runs a sliding-window (75 % overlap, 355 px wide) DETR object-detection model (`disco-eth/cue-detr` from HuggingFace) on the image. Raw detections — often 100–170 tightly clustered bounding boxes — are peak-filtered and then clustered with a 3-second gap threshold; the median of each cluster becomes one cue point. Results are cached in `<stem>_cue_points.json` next to the audio file.

**Pros:** The model was trained on real DJ annotations and finds genuine structural boundaries (drops, breakdowns, bridges) that no purely signal-based heuristic would find. Caching means the expensive inference runs only once per track. **Cons:** The model was trained on EDM; it misfires on tracks with very different spectral profiles (Rasputin, live recordings). The clustering gap of 3 s is a fixed magic number — on a 126 BPM track one bar is ~0.48 s so the cluster window spans ~6 bars, which is too coarse to distinguish a 4-bar drop from an 8-bar drop. The entry cue is currently just the first detected cue after 2 s, which for many tracks will land on a loud chorus rather than the quiet intro beat the listener should hear first.

**Improvements:** Fine-tune the model on Bollywood and live-recording spectrograms. Use beat-aligned snapping (round each cue to the nearest downbeat) so cues always land on a phrase boundary. Expose `start`, `body_start`, `body_end`, `end` per cue zone (as seen in the existing label JSON format) rather than a single timestamp, so the transition renderer can use the zone boundaries directly.

---

## Step 8 · Stem Separation (Demucs)

`run_demucs()` passes each selected track through the `htdemucs` model using the Demucs Python API, producing four stems — `drums`, `bass`, `vocals`, `other` — as separate 44.1 kHz WAV files. If the stems already exist on disk they are skipped. The model runs on MPS (Apple Silicon GPU) when available, falling back to CPU. Stems are stored under `data/stems/htdemucs/<song_stem>/`.

**Pros:** htdemucs is state-of-the-art for music source separation; its drum and bass stems are clean enough to drive stem-level gain automation during transitions. Skipping on cache means a 4-song set only pays this cost once per song. **Cons:** Separation is not perfect — bleed between the vocals and "other" stem is common on dense mixes, and the drums stem on compressed EDM (like FISHER) can contain significant melodic bleed. The model runs on CPU on machines without MPS/CUDA, which takes 3–8× real time. Stems are loaded into RAM all at once before the set build begins, which is memory-expensive for long tracks.

**Improvements:** Use `htdemucs_ft` (fine-tuned variant) for better vocal separation. Stream stems in chunks during transition rendering instead of loading the full audio. Add a per-stem bleed detection pass so the renderer knows when a stem is unreliable and should be weighted down.

---

## Step 9 · Exit & Entry Cue Selection

### Previous method — `detect_cue_zones()` + per-target scoring

Before CUE-DETR, cue detection ran in two stages. **Stage 1** was `detect_cue_zones()` in `core/detect_cues.py`. It operated entirely on frame-level stem RMS arrays (vocal, drum, bass) from Demucs and produced five named cue times — three for the outgoing track A and two for the incoming track B — all snapped to the nearest detected beat:

- **`safe_exit`** — best downbeat in the 40 %–75 % window of track A, scored as `(1 − vocal_norm) × 0.65 + drum_norm × 0.35`. The quietest, most drum-heavy downbeat in the track's second quarter.
- **`drum_outro`** — frame with the highest drum RMS in the same 40 %–75 % window.
- **`low_vocal`** — frame with the absolute lowest vocal RMS in the 40 %–75 % window.
- **`groove_start`** — frame with highest drum RMS in the 5 %–30 % window of track B (where the groove typically kicks in).
- **`vocal_entry`** — first frame in the 5 %–30 % window where vocal RMS exceeded 15 % of the track's vocal peak.

Crucially, each transition strategy in `generate_candidates.py` used a *different* one of these cues: `bass_swap` used `safe_exit`/`groove_start`, `drum_bridge` used `drum_outro`/`groove_start`, and `echo_out` used `low_vocal`/`groove_start`. This meant the three candidates genuinely differed in their exit timing, not just their gain curves.

**Stage 2** was `_find_exit_cue()` in `dj_set.py`, a second heuristic that ran independently of `detect_cue_zones()` and found the best beat near a *target time* (the standalone segment end) using vocal quietness (55 %), drum presence (25 %), and proximity (20 %), with a hard vocal-reject threshold of 0.25. `_find_entry_cue()` simply returned the first beat after 2 s.

**Pros:** No external model; fully derived from the already-computed Demucs stems; the five named cues gave each strategy a meaningfully different exit point; the downbeat snap in `detect_cue_zones()` ensured cues landed on bar boundaries. **Cons:** The fixed 40–75 % and 5–30 % search windows were arbitrary and broke on tracks with non-standard structures (e.g. a track where the outro starts at 80 %); all three exit cue types competed for the same narrow region of the track; the 65/35 and 55/25/20 weights were invented; `_find_entry_cue()` had no structural awareness at all. Most importantly, the two stages were inconsistent — `detect_cue_zones()` searched a fixed percentage window while `_find_exit_cue()` searched near a target time, and neither was aware of the other.

### Current method (CUE-DETR nearest-cue)

After cue-detr detection, `_find_exit_cue()` now simply picks the detected cue point nearest (in seconds) to the computed target exit time (`standalone_start + standalone_duration`). `_find_entry_cue()` returns the first cue point that falls at or after 2 seconds. Both fall back to nearest beat if no detr cues are available.

**Pros:** Model-detected structural cues land on real phrase boundaries — drops, breakdowns, and section transitions — rather than just the nearest quiet beat. **Cons:** "Nearest cue point to target" is still naive — the nearest cue might be 10–15 seconds away if the track has sparse cues in that region. The entry cue always picks the first cue after 2 s, which can be a harsh drop rather than a gentle intro. No cue role awareness — "intro end" and "main drop" are treated identically.

**Improvements:** Distinguish cue point roles — intro end, first drop, main body, outro start — and use role-specific cues for entry vs. exit. Add a maximum deviation window (e.g. ±8 bars) so the algorithm never picks a cue more than 8 bars from the target. Snap selected cues to the nearest downbeat.

---

## Step 10 · Transition Candidate Generation & Scoring

`generate_transition_candidates()` produces three candidate dicts — one per strategy (`bass_swap`, `drum_bridge`, `echo_out`) — all using the same exit and entry cue times but differing in how stems are automated. The stretch ratio is computed as `bpm_a / bpm_b`. A vocal clash score (overlap of normalised vocal RMS in the transition window) is computed for each candidate. `score_candidates()` ranks them by: BPM stretch % (35 %), harmonic similarity (30 %), strategy bonus (12 %), transition length (10 %), minus vocal clash (20 %) and bass conflict (10 %).

**Pros:** The three strategies cover the most common real-world DJ transition types. The vocal clash penalty prevents two singing vocals from playing simultaneously. **Cons:** All three candidates use the same exit/entry cue — the only thing that differs is the stem automation curve. A truly intelligent system would evaluate different cue time combinations per strategy. The strategy bonus hardcodes `drum_bridge > bass_swap > echo_out`, which biases every set toward the same feel. The scoring weights were not learned from data and have no empirical basis.

**Improvements:** Generate candidates across multiple cue-time combinations (e.g. ±1 phrase boundary) and score all of them together. Learn scoring weights from human ratings. Add a fourth strategy — "filter sweep" (high-pass A out while high-passing B in) — which is extremely common in real house DJ sets.

---

## Step 11 · Transition Rendering

`render_transition()` extracts `transition_length` seconds of audio from each stem at the chosen cue times, time-stretches track B by `stretch_ratio` using librosa's phase vocoder, applies per-stem gain automation curves (the fixed piecewise/sigmoid envelopes from `_build_curves()`), runs the adaptive B hold (freezes B's gain at the beat-overlay moment rather than continuing to ramp up), applies strategy-specific effects (HPF on B's intro for `drum_bridge`, reverb on A's outro for `echo_out`), sums A+B, and passes the result through a master compressor and limiter.

**Pros:** Stem-level automation is a significant step above simple volume crossfades — drums, bass, and vocals can be handed over independently. The adaptive B hold added recently prevents B from sounding like it is chasing A's declining energy. **Cons:** Librosa's phase vocoder time-stretch introduces metallic artefacts at stretch ratios beyond ±5 %; at the 9 % stretch heard in the September transition, pitch smearing is audible. The fixed gain curves (`_piecewise`) are not beat-aligned — they operate on wall-clock time within the 32-second window regardless of where the beats actually fall, so a gain change can land mid-beat. The 4-stem sum is scaled by a fixed 0.45 factor regardless of how much energy each stem actually contributes, causing pumping on dense tracks. The master limiter at −1 dBFS is too hot and introduces distortion on transient-heavy material.

**Improvements:** Replace the phase vocoder with a high-quality pitch-preserving time-stretch (e.g. Rubber Band Library via pyrubberband). Snap all gain-curve breakpoints to the nearest beat or bar boundary. Replace the fixed 0.45 scalar with per-stem gain balancing based on actual RMS. Lower the limiter ceiling to −3 dBFS and add a true-peak check. Add a filter-sweep strategy.

---

## Step 12 · Set Assembly

`build_set()` concatenates audio segments in order: `[song_1_standalone] [transition_1] [song_2_standalone] [transition_2] … [song_N_standalone]`. The standalone start for each song after the first is `entry_cue + transition_length × stretch_ratio` — accounting for how much of the song was consumed during the (time-stretched) transition. Each boundary between segments is joined with an 80 ms linear crossfade. The final mix is peak-normalised to 0.92 and written as a float32 WAV.

**Pros:** The `stretch_ratio`-corrected standalone start position eliminates the position-jump bug that was causing the abrupt cuts heard in earlier renders. The 80 ms crossfade prevents clicks at segment boundaries. **Cons:** The tempo of track B snaps from stretched (during transition) to natural (standalone) at the segment boundary — for 5 % stretch this is subtle but for 9 % it is clearly audible. The crossfade is a fixed 80 ms linear ramp regardless of whether a beat boundary falls there — a beat-aligned crossfade would be inaudible. The 0.92 peak target is applied after the mix is fully assembled, so individual sections may be significantly quieter or louder than the overall peak.

**Improvements:** Add a short (4–8 bar) de-stretch tail at the end of each transition where B gradually returns to its natural tempo, rather than snapping. Align crossfade boundaries to the nearest zero-crossing or beat boundary. Use LUFS-based loudness normalisation on the final mix rather than peak normalisation.

---

## Summary Table

| Step | Module | Key Weakness | Priority Fix |
|------|--------|-------------|--------------|
| 1 | Raw WAV input | Inconsistent loudness & duplicates | LUFS normalisation + fingerprinting |
| 2 | Deduplication | Brittle regex; quality-blind | AcoustID fingerprinting |
| 3 | Audio loading | Peak norm ≠ perceived loudness | EBU R128 matching |
| 4 | Beat analysis | Wrong BPM on rubato/half-time tracks | Madmom DBN tracker |
| 5 | Harmonic analysis | No major/minor distinction | Camelot Wheel key profiles |
| 6 | Song ordering | Greedy, no energy arc | Beam search + energy feature |
| 7 | CUE-DETR detection | EDM-biased; clustering too coarse | Beat-aligned snapping; cue roles |
| 8 | Stem separation | Bleed on compressed EDM | htdemucs_ft; stream instead of load |
| 9 | Cue selection | Nearest-cue is naive | Role-aware cue selection |
| 10 | Scoring | Weights not learned | Human-rated training data |
| 11 | Rendering | Phase-vocoder artefacts; fixed curves | Rubber Band; beat-aligned envelopes |
| 12 | Assembly | Tempo snap at boundary | De-stretch tail; LUFS normalisation |
