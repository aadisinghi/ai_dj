# AI DJ Remix Engine — Requirements and Tech Stack

## 1. Product Goal

Build an AI-assisted DJ transition engine that creates rhythmic, coherent, remix-style transitions between two full songs.

The goal is **not** to build a basic crossfade. The system must understand musical structure, stems, tempo, beat grids, phrase boundaries, bass ownership, vocal clashes, harmonic compatibility, and smooth effect automation so that the output sounds like a deliberate DJ rendition/remix.

The final output should feel like:

- Track A and Track B are musically locked together.
- Beats align on the correct downbeats, not random beat positions.
- Tempo/BPM differences are handled through clean time-stretching.
- Bass does not disappear, double up, or become muddy.
- Vocals do not awkwardly overlap unless intentionally selected as a creative strategy.
- Transitions happen on phrase boundaries, not arbitrary cuts.
- No sudden trims, hard cuts, clicks, pops, or unnatural jumps.
- The rendered transition uses smooth EQ, filters, effects, and stem-level automation.

---

## 2. Core Requirement

The system must move beyond:

```text
Track A fades out + Track B fades in
```

and instead produce:

```text
Track A drums continue
Track A bass is gradually removed
Track B melody/vocal/drums enter at the right musical phrase
Track B bass takes ownership cleanly
Track A exits with filter/echo/reverb rather than a sudden cut
The final drop/entry lands on a strong downbeat
```

The engine must therefore operate at the level of **musical arrangement**, not only waveform blending.

---

## 3. Functional Requirements

### 3.1 Audio Input

The system must accept two uploaded audio files:

- `track_a`: outgoing track
- `track_b`: incoming track

Supported formats:

- `.wav`
- `.mp3`
- `.flac`
- `.m4a` where supported by the audio backend

The system must convert both tracks internally into a consistent processing format:

```text
sample_rate: 44,100 Hz preferred for final rendering, 22,050 Hz acceptable for analysis
channels: stereo for rendering, mono allowed for analysis
format: float32 normalized audio
```

### 3.2 Stem Separation

The system must separate each track into stems:

```text
drums
bass
vocals
other / instruments
```

This is mandatory. Remix-style transitions cannot rely only on full-track waveforms.

Stem separation is required so the engine can perform transitions such as:

- A drums + B melody
- A drums + B vocal tease
- A bass removed before B bass enters
- A vocal muted while another vocal is active
- A bass swap on a downbeat
- A filtered outgoing instrumental under incoming drums

### 3.3 Beat, Tempo, BPM, and Phase Analysis

The system must estimate:

- global BPM for each track
- local BPM in transition zones
- beat positions
- beat confidence
- beat phase offset
- tempo compatibility
- whether tempo-stretching is required

The system must not only align the first detected beat. It must align meaningful beat-grid positions.

Minimum requirement:

```text
Track B must be shifted so its beat grid aligns with Track A.
```

Target requirement:

```text
Track B downbeat 1 must land on Track A downbeat 1 at a phrase boundary.
```

### 3.4 Downbeat and Phrase Detection

The system must infer musical phrase structure:

- downbeats
- 4-bar sections
- 8-bar sections
- 16-bar sections
- intro/outro zones
- breakdowns
- chorus/drop candidates
- safe entry points
- safe exit points

Transitions must start and end on musically meaningful boundaries.

The engine must avoid:

- cutting in the middle of a vocal line
- dropping Track B halfway through a bar
- exiting Track A before a phrase resolves
- starting a transition during a dense chorus unless intentionally selected
- ending a transition before the incoming groove is established

### 3.5 Vocal Clash Detection

The system must detect vocal activity per track and per transition zone.

The engine must avoid unintentional overlap of:

```text
Track A vocal + Track B vocal
```

unless a transition strategy explicitly allows it.

Vocal activity should be derived from:

- separated vocal stem energy
- midrange spectral energy
- onset/sustain profile
- vocal stem confidence where available

### 3.6 Percussion and Groove Compatibility

The system must analyze drum/percussion patterns, not just general onset energy.

Required features:

- kick density
- snare/clap density
- hi-hat/high-frequency onset density
- drum stem RMS curve
- onset envelope
- beat-synchronous drum activity
- rhythmic similarity over 1, 2, 4, and 8-bar windows

The engine must avoid overlaying two incompatible drum grooves unless one is filtered, muted, or reduced.

### 3.7 Bass Ownership

The system must enforce single-owner bass logic.

At any point in the transition, one track should dominate the sub/bass region unless an intentional layered bass effect is selected.

Required behaviour:

- isolate bass stem or sub-150 Hz content
- measure RMS / LUFS-like loudness approximation
- prevent doubled low-end mud
- switch bass ownership smoothly near a downbeat or phrase boundary
- use sigmoid/eased automation rather than hard switching

The bass transition should sound like:

```text
A bass owns early transition
A bass is filtered/ducked/removed
B bass enters cleanly on a strong beat
B bass owns late transition
```

### 3.8 Harmonic Compatibility

The system must estimate harmonic compatibility between candidate transition zones.

Required features:

- global key estimate
- local key/chroma estimate around cue points
- chroma similarity
- compatibility score
- optional Camelot wheel mapping
- optional pitch-shift recommendation

The engine must avoid musically unpleasant overlays where melodies, vocals, or chords clash.

### 3.9 Transition Strategy Generation

The system must generate multiple candidate transition strategies rather than always using one crossfade template.

Required strategies:

1. **Drum Bridge**
   - Keep Track A drums active while Track B melody or intro enters.
   - Swap drums later on a phrase boundary.

2. **Bass Swap**
   - Track A bass exits before Track B bass enters.
   - Bass ownership changes on a downbeat.

3. **Echo-Out Into Drop**
   - Track A exits with delay/reverb tail.
   - Track B lands cleanly on a downbeat/drop.

4. **Filtered Blend**
   - Apply low-pass/high-pass filter movement to reduce conflict.
   - Useful for dense outgoing sections.

5. **Instrumental Overlay**
   - Use Track B instrumental/other stem under Track A drums or vocal.

6. **Vocal Tease**
   - Briefly introduce Track B vocal phrase over Track A instrumental section.
   - Must avoid vocal clash.

7. **Looped Outro Over Intro**
   - Loop a stable outgoing groove section.
   - Introduce incoming elements gradually.

The system must score and rank these strategies for each pair of tracks.

### 3.10 Transition Rendering

The rendering engine must support:

- stem-level gain automation
- equal-power fades for mids/highs where appropriate
- bass single-owner automation
- high-pass filters
- low-pass filters
- EQ curves
- delay/echo
- reverb tail
- compression/limiting
- click/pop prevention
- short fade-in/fade-out at edit boundaries
- optional sidechain-style ducking

The transition must not contain:

- sudden hard cuts
- awkward trims
- abrupt silence
- beat-grid drift
- bass doubling
- vocal clashes
- clipped output
- clicks or pops at boundaries

### 3.11 Candidate Scoring

Each transition candidate must receive a score using hard rules and a learned model.

Hard-rule scores:

- BPM compatibility
- beat-grid alignment
- downbeat alignment
- phrase alignment
- vocal clash penalty
- harmonic compatibility
- bass conflict penalty
- energy curve smoothness
- drum groove compatibility
- transition length suitability

Learned-model score:

- A small ML model may rank candidate transition plans based on spectrogram/stem features and examples of preferred transitions.
- The model should not directly generate audio.
- The model should rank or classify strategies.

Final score:

```text
final_score = hard_rule_score + learned_taste_score - conflict_penalties
```

### 3.12 Output

The system must export:

- final transition audio file
- optional full mini-mix preview
- transition metadata JSON
- selected strategy
- cue points used
- beat/downbeat alignment info
- stem automation curves
- compatibility scores

Example metadata:

```json
{
  "strategy": "bass_swap_filtered_blend",
  "track_a_exit_time": 142.2,
  "track_b_entry_time": 18.4,
  "transition_length_seconds": 32,
  "bpm_a": 124.0,
  "bpm_b_original": 127.8,
  "bpm_b_stretched": 124.0,
  "key_a": "F minor",
  "key_b": "Ab major",
  "harmonic_score": 0.82,
  "vocal_clash_score": 0.08,
  "bass_conflict_score": 0.04,
  "final_score": 0.89
}
```

---

## 4. Non-Functional Requirements

### 4.1 Audio Quality

- Rendered audio must be stereo.
- Output must avoid clipping.
- Output must include final limiting or normalization.
- Boundaries must include micro-fades to prevent clicks.
- Time-stretching must be limited to musically acceptable ranges unless explicitly allowed.

Recommended tempo-stretch limits:

```text
Safe: ±4%
Acceptable: ±6%
Risky: ±10%+
```

### 4.2 Performance

Audio analysis and stem separation can be slow, so they must run in background jobs.

The frontend must not block while processing.

The backend should expose job status:

```text
queued
processing_stems
analyzing
building_candidates
rendering
complete
failed
```

### 4.3 Explainability

The system must explain why it selected a transition.

Example:

```text
Selected Bass Swap + Filtered Blend because both tracks are close in tempo, Track A has a clean drum-led outro, Track B has a low-vocal intro, harmonic similarity is high, and the bass handover can happen cleanly at the next 8-bar boundary.
```

### 4.4 Demo Quality

The system must be visually impressive.

The frontend should show:

- waveform for both tracks
- stem activity lanes
- beat grid
- downbeats
- cue points
- phrase boundaries
- selected transition zone
- bass ownership curve
- vocal activity curve
- energy curve
- final rendered transition preview

---

## 5. Recommended Tech Stack

## 5.1 Python Audio Analysis Layer

### Libraries

```text
Python 3.11+
numpy
scipy
soundfile
librosa
```

### Responsibilities

Use this layer for:

- loading audio for analysis
- STFT
- mel spectrograms
- onset strength
- tempo estimation
- beat tracking
- tempogram
- chroma features
- RMS curves
- spectral features
- cue-point detection
- feature extraction for ML

### Key Documentation

- librosa documentation: https://librosa.org/doc/
- `librosa.load`: https://librosa.org/doc/main/generated/librosa.load.html
- `librosa.stft`: https://librosa.org/doc/main/generated/librosa.stft.html
- `librosa.feature.melspectrogram`: https://librosa.org/doc/main/generated/librosa.feature.melspectrogram.html
- `librosa.onset.onset_strength`: https://librosa.org/doc/main/generated/librosa.onset.onset_strength.html
- `librosa.beat.beat_track`: https://librosa.org/doc/main/generated/librosa.beat.beat_track.html
- `librosa.feature.tempogram`: https://librosa.org/doc/main/generated/librosa.feature.tempogram.html
- `librosa.feature.chroma_cqt`: https://librosa.org/doc/main/generated/librosa.feature.chroma_cqt.html
- `librosa.effects.time_stretch`: https://librosa.org/doc/main/generated/librosa.effects.time_stretch.html
- `librosa.effects.pitch_shift`: https://librosa.org/doc/main/generated/librosa.effects.pitch_shift.html
- SoundFile documentation: https://python-soundfile.readthedocs.io/
- SciPy signal processing: https://docs.scipy.org/doc/scipy/reference/signal.html

---

## 5.2 Stem Separation Layer

### Library

```text
Demucs
```

### Responsibilities

Use Demucs to split each song into:

```text
drums.wav
bass.wav
vocals.wav
other.wav
```

These stems are required for:

- vocal clash avoidance
- bass ownership
- drum bridge transitions
- melody overlays
- stem-level automation
- remix-style arrangement planning

### Key Documentation

- Demucs GitHub: https://github.com/facebookresearch/demucs
- Demucs package: https://pypi.org/project/demucs/
- Demucs paper/reference repository notes: https://github.com/facebookresearch/demucs

---

## 5.3 Harmonic and Music Descriptor Layer

### Primary Option

```text
Essentia
```

### Responsibilities

Use Essentia for:

- key estimation
- scale estimation
- tonal descriptors
- rhythm descriptors
- high-level music descriptors
- optional chord/key confidence

### Key Documentation

- Essentia documentation: https://essentia.upf.edu/documentation.html
- Essentia music extractor: https://essentia.upf.edu/streaming_extractor_music.html
- `Key`: https://essentia.upf.edu/reference/std_Key.html
- `KeyExtractor`: https://essentia.upf.edu/reference/std_KeyExtractor.html
- Essentia algorithms reference: https://essentia.upf.edu/algorithms_reference.html

### Fallback Option

If Essentia setup is too heavy for the first MVP, use librosa chroma features first:

- `librosa.feature.chroma_cqt`
- `librosa.feature.chroma_stft`

Then add Essentia later.

---

## 5.4 Rendering and Effects Layer

### Library

```text
pedalboard
```

### Responsibilities

Use this layer for professional-sounding transition rendering:

- EQ
- filters
- gain automation
- compression
- limiting
- reverb
- delay
- high-pass / low-pass movement
- final master safety processing

### Key Documentation

- Pedalboard documentation: https://spotify.github.io/pedalboard/
- Pedalboard GitHub: https://github.com/spotify/pedalboard
- Spotify Engineering article: https://engineering.atspotify.com/introducing-pedalboard-spotifys-audio-effects-library-for-python
- Built-in plugins: https://spotify.github.io/pedalboard/reference/pedalboard.html
- AudioFile API: https://spotify.github.io/pedalboard/reference/pedalboard.io.html

---

## 5.5 Machine Learning Layer

### Libraries

```text
PyTorch
torchaudio
scikit-learn
```

### Responsibilities

Use ML only for transition scoring/ranking, not direct audio generation.

The model should learn which transition strategy is most appropriate given:

- mel spectrograms
- stem energy curves
- beat/downbeat alignment features
- tempo compatibility
- vocal activity
- bass activity
- harmonic compatibility
- energy curve shape
- before/after transition examples

Suggested model:

```text
Small CNN or CNN + MLP ranking model
```

Input example:

```text
6-channel tensor:
1. Track A mel zone
2. Track B mel zone
3. Track A drums activity
4. Track B drums activity
5. Track A vocals activity
6. Track B vocals activity
```

Output:

```text
score per transition strategy
```

### Key Documentation

- PyTorch documentation: https://pytorch.org/docs/stable/index.html
- PyTorch training tutorial: https://docs.pytorch.org/tutorials/beginner/introyt/trainingyt.html
- PyTorch Dataset/DataLoader: https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html
- torchaudio documentation: https://pytorch.org/audio/stable/index.html
- scikit-learn documentation: https://scikit-learn.org/stable/user_guide.html

---

## 5.6 Backend API Layer

### Libraries

```text
FastAPI
Uvicorn
Pydantic
RQ
Redis
```

### Responsibilities

The backend must expose APIs for:

- uploading tracks
- creating processing jobs
- checking job status
- retrieving analysis metadata
- retrieving rendered transition audio
- selecting or overriding transition strategy
- regenerating transition with different settings

### Recommended Endpoints

```text
POST /api/jobs
GET  /api/jobs/{job_id}
GET  /api/jobs/{job_id}/analysis
GET  /api/jobs/{job_id}/audio
POST /api/jobs/{job_id}/render
```

### Key Documentation

- FastAPI documentation: https://fastapi.tiangolo.com/
- FastAPI file uploads: https://fastapi.tiangolo.com/tutorial/request-files/
- FastAPI background tasks: https://fastapi.tiangolo.com/tutorial/background-tasks/
- RQ documentation: https://python-rq.org/docs/
- RQ jobs: https://python-rq.org/docs/jobs/
- Redis documentation: https://redis.io/docs/latest/
- Uvicorn documentation: https://www.uvicorn.org/
- Pydantic documentation: https://docs.pydantic.dev/latest/

---

## 5.7 Frontend / Demo Layer

### Libraries

```text
Next.js
React
TypeScript
Tailwind CSS
WaveSurfer.js
Framer Motion
```

### Responsibilities

The frontend must make the system visually impressive and understandable.

It should display:

- upload interface
- two-track waveform view
- beat grid overlays
- cue markers
- phrase boundaries
- stem activity lanes
- selected transition zone
- strategy explanation
- rendered transition player
- before/after comparison
- controls for transition style

Suggested controls:

```text
transition length: 16 / 24 / 32 / 48 seconds
style: smooth / aggressive / festival / deep / radio
strategy: auto / drum bridge / bass swap / echo-out / filtered blend
vocal safety: strict / normal / creative
bass safety: strict / normal / creative
```

### Key Documentation

- Next.js documentation: https://nextjs.org/docs
- React documentation: https://react.dev/reference/react
- TypeScript documentation: https://www.typescriptlang.org/docs/
- Tailwind CSS documentation: https://tailwindcss.com/docs
- WaveSurfer.js documentation: https://wavesurfer.xyz/docs/
- WaveSurfer Regions plugin: https://wavesurfer.xyz/docs/types/plugins_regions.Region
- WaveSurfer Timeline plugin: https://wavesurfer.xyz/docs/types/plugins_timeline.TimelinePluginOptions
- Framer Motion documentation: https://motion.dev/docs/react

---

## 6. Suggested System Architecture

```text
Frontend
Next.js + WaveSurfer.js
    |
    | upload tracks / request render
    v
Backend API
FastAPI
    |
    | enqueue job
    v
Job Queue
RQ + Redis
    |
    | process audio
    v
Audio Worker
Python + librosa + Demucs + Essentia + pedalboard + PyTorch
    |
    | save output
    v
Storage
local filesystem for MVP / S3-compatible storage for production
    |
    | return metadata + audio
    v
Frontend Preview
waveforms + cue points + final rendered transition
```

---

## 7. Processing Pipeline

### Step 1 — Load and Normalize Audio

- Load Track A and Track B.
- Convert to consistent sample rate.
- Preserve stereo for final rendering.
- Use mono copies for analysis.
- Normalize safely without clipping.

### Step 2 — Stem Separation

Run Demucs on both tracks.

Expected output:

```text
track_a/drums.wav
track_a/bass.wav
track_a/vocals.wav
track_a/other.wav
track_b/drums.wav
track_b/bass.wav
track_b/vocals.wav
track_b/other.wav
```

### Step 3 — Feature Extraction

For each track and stem, compute:

- tempo
- beat positions
- downbeat candidates
- onset envelope
- RMS energy
- mel spectrogram
- chroma
- vocal activity curve
- drum activity curve
- bass activity curve
- phrase boundary candidates

### Step 4 — Cue Point Detection

Find candidate zones:

- Track A safe exit zones
- Track A drum-led outro zones
- Track A low-vocal zones
- Track B safe intro zones
- Track B groove-start zones
- Track B vocal-entry zones
- Track B drop/chorus candidates

### Step 5 — Candidate Transition Generation

Generate multiple transition plans:

```text
Plan 1: bass swap + filtered blend
Plan 2: drum bridge
Plan 3: echo-out into drop
Plan 4: instrumental overlay
Plan 5: vocal tease
```

Each plan must contain:

- Track A exit time
- Track B entry time
- transition length
- tempo-stretch ratio
- phase shift
- downbeat alignment target
- stem gain curves
- filter curves
- bass ownership curve
- FX automation

### Step 6 — Candidate Scoring

Score every plan using:

- BPM match
- beat-grid lock
- phrase alignment
- harmonic compatibility
- vocal clash risk
- bass conflict risk
- energy smoothness
- drum groove compatibility
- learned taste score

### Step 7 — Render Best Candidate

Render selected plan with:

- time-stretched Track B if needed
- aligned beat/downbeat grid
- stem-level automation
- smooth bass handover
- EQ/filter movement
- echo/reverb tails
- limiter/normalization
- click/pop prevention

### Step 8 — Export Result

Export:

```text
final_transition.wav
final_transition.mp3
analysis.json
strategy.json
automation_curves.json
```

---

## 8. MVP Scope

For the first build, implement:

1. Upload two tracks.
2. Run Demucs stem separation.
3. Estimate BPM and beats with librosa.
4. Estimate chroma similarity with librosa.
5. Detect simple low-vocal / high-drum cue zones using stems.
6. Generate three strategies:
   - Bass Swap
   - Drum Bridge
   - Echo-Out
7. Score using hard rules only.
8. Render with pedalboard filters, gain automation, and limiter.
9. Display waveform, cue points, and final audio preview.

Do not start with a complex ML model. Add ML after the deterministic engine produces decent transitions.

---

## 9. V2 Scope

Add:

- Essentia key extraction
- downbeat model
- better phrase detection
- PyTorch transition strategy ranker
- transition taste learning from user examples
- stem-level sidechain ducking
- better frontend visualisation
- multiple rendered candidates for user comparison

---

## 10. Important Engineering Rules

### Do Not Build a Simple Crossfade

Avoid this as the primary method:

```text
full_track_a * fade_out + full_track_b * fade_in
```

This is only acceptable as a fallback.

### Always Work With Stems

The core transition renderer must use:

```text
drums
bass
vocals
other
```

not only full-track audio.

### Align Musical Structure, Not Just Audio Samples

Correct transition alignment order:

```text
BPM estimate
local tempo check
time-stretch if needed
beat-grid alignment
downbeat alignment
phrase-boundary alignment
render transition
```

### Avoid Sudden Cuts

Every edit boundary must use:

- short micro-fade
- zero-crossing-aware cut where possible
- delay/reverb tail where musically appropriate
- no abrupt stem mute unless masked by beat/drop/FX

### Bass Must Have One Owner

Never let both bass stems dominate simultaneously unless explicitly selected as a creative effect.

### Vocals Must Be Protected

Avoid accidental vocal overlap. Vocal overlap should only happen if the strategy is intentionally selected and scored as safe.

---

## 11. Suggested Repository Structure

```text
dj-remix-engine/
  backend/
    app.py
    routes/
      jobs.py
      audio.py
    workers/
      audio_worker.py
    core/
      load_audio.py
      separate_stems.py
      analyze_beats.py
      analyze_harmony.py
      detect_cues.py
      generate_candidates.py
      score_candidates.py
      render_transition.py
      export_metadata.py
    models/
      transition_ranker.py
    storage/
      local_store.py
  frontend/
    app/
    components/
      UploadPanel.tsx
      WaveformView.tsx
      StemActivityView.tsx
      CuePointOverlay.tsx
      TransitionPlayer.tsx
      StrategyExplanation.tsx
    lib/
      api.ts
  jobs/
    redis_config.py
  data/
    uploads/
    stems/
    renders/
    metadata/
  README.md
```

---

## 12. Definition of Done

The project is successful when a user can:

1. Upload two songs.
2. See detected cue points, beats, stems, and transition zones.
3. Generate a remix-style transition.
4. Hear Track A and Track B rhythmically locked together.
5. Hear a clean bass handover.
6. Avoid awkward vocal clashes.
7. Avoid sudden cuts or random trims.
8. Understand why the selected strategy was chosen.
9. Compare at least two candidate transition renders.
10. Export the final transition audio.

The final result should sound and look like a serious AI DJ prototype, not a waveform crossfade demo.
