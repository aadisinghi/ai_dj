# Transition Boundary Detector — Production ML Requirements

## 1. Purpose

Build the first ML model for the DJ Remix Engine: a **Transition Boundary Detector**.

The input data directory is:

```text
mixes_by_dj/
```

This directory contains long DJ mixes, for example 50 one-hour audio files. The song boundaries and transition boundaries are not known.

The goal of this model is to detect, inside each long DJ mix:

```text
1. where a transition starts
2. where the overlap / main transition body happens
3. where the transition ends
4. where normal single-track playback resumes
```

This model is the foundation for every later model:

```text
Transition Boundary Detector
    ↓
Transition Strategy Classifier
    ↓
Compatibility Ranker
    ↓
Stem-aware Transition Renderer
    ↓
Automation Curve Predictor
```

Do **not** build this as a demo-level binary classifier. This must be built as a **temporal segmentation model** over long-form DJ audio.

---

## 2. What the Model Must Detect

A DJ transition is not just a loudness change.

A good transition usually looks like:

```text
stable Track A
    ↓
smooth internal musical change
    ↓
overlap / handover region
    ↓
stable Track B
```

The model must learn the difference between:

```text
normal section
transition start
transition body
transition end
```

The detector should output timestamps such as:

```text
mix_001.wav
transition_001:
  start: 00:03:42.200
  body_start: 00:03:51.800
  body_end: 00:04:12.400
  end: 00:04:20.100

transition_002:
  start: 00:07:55.500
  body_start: 00:08:04.000
  body_end: 00:08:24.500
  end: 00:08:31.700
```

The model must not simply detect abrupt cuts. It must detect **smooth DJ handovers**, including cases where total energy stays stable but the internal musical content changes.

---

## 3. Directory Assumption

Input directory:

```text
mixes_by_dj/
```

Supported audio files:

```text
.wav
.mp3
.flac
.aiff
.m4a
```

Recommended raw structure:

```text
mixes_by_dj/
  mix_001.wav
  mix_002.wav
  mix_003.mp3
  ...
```

Processed structure:

```text
data/
  raw/
    mixes_by_dj/
  processed/
    stems/
    features/
    windows/
    labels/
    manifests/
  models/
  reports/
  predictions/
```

Expected processed output:

```text
data/processed/manifests/mixes.csv
data/processed/features/mix_001_features.parquet
data/processed/labels/mix_001_boundaries.json
data/predictions/mix_001_predicted_boundaries.json
```

---

## 4. Core Requirement

The model must operate over **time**, not isolated screenshots of spectrograms.

Correct framing:

```text
Input: 90-second to 180-second audio window
Output: per-frame or per-second transition-state labels
```

Recommended classes:

```text
0 = normal
1 = transition_start
2 = transition_body
3 = transition_end
```

Optional extra class for later:

```text
4 = uncertain / ambiguous
```

Minimum output resolution:

```text
1 prediction every 0.5 seconds
```

Preferred output resolution:

```text
1 prediction every 0.25 seconds
```

---

## 5. Why This Is Hard

The model must handle:

```text
1. smooth EQ/filter blends where total volume barely changes
2. dense overlaps where two tracks play at once
3. transitions where only drums enter first
4. bass swaps where low-end ownership changes
5. vocal-safe transitions where vocals do not overlap
6. genre changes
7. tempo-stable and tempo-changing transitions
8. long blends lasting 45–90 seconds
9. short tactical transitions lasting 8–16 bars
10. breakdown-to-drop transitions
11. false positives from normal chorus/drop changes
12. false positives from breakdowns inside the same song
13. false positives from single-song buildups
14. false positives from vocal entrances
15. different DJ styles across different mixes
```

The detector must learn **stable → changing → stable** structure, not just novelty spikes.

---

## 6. Technical Signal Definition

A likely transition is a region where:

```text
1. the internal musical content changes significantly
2. the change lasts long enough to be intentional
3. total energy remains reasonably smooth
4. bass/drum/vocal/stem ownership changes over time
5. harmonic/chroma profile changes from one stable state to another
6. rhythmic/onset pattern changes or becomes denser
7. spectral content becomes temporarily more complex or mixed
```

A transition is **not** necessarily:

```text
1. a sudden volume spike
2. a sudden drop
3. a single strong onset
4. any chorus change
5. any breakdown
6. any new vocal entrance
```

---

## 7. Required Audio Processing Stack

### Core audio analysis

Use:

```text
librosa
numpy
scipy
soundfile
```

Required librosa functionality:

```text
librosa.load
librosa.stft
librosa.feature.melspectrogram
librosa.feature.chroma_cqt or librosa.feature.chroma_stft
librosa.onset.onset_strength
librosa.feature.rms
librosa.feature.spectral_centroid
librosa.feature.spectral_bandwidth
librosa.feature.spectral_rolloff
librosa.feature.tempogram
librosa.beat.beat_track
```

Documentation:

```text
https://librosa.org/doc/
https://librosa.org/doc/main/generated/librosa.beat.beat_track.html
https://librosa.org/doc/main/feature.html
```

### Stem separation

Use:

```text
Demucs / Hybrid Demucs
```

Required stems:

```text
drums
bass
vocals
other
```

Documentation:

```text
https://github.com/facebookresearch/demucs
https://pytorch.org/audio/main/tutorials/hybrid_demucs_tutorial.html
```

### Model training

Use:

```text
PyTorch
torchaudio
```

Documentation:

```text
https://pytorch.org/docs/stable/index.html
https://pytorch.org/audio/stable/index.html
https://pytorch.org/docs/stable/data.html
https://pytorch.org/audio/main/generated/torchaudio.transforms.MelSpectrogram.html
```

### Metrics

Use:

```text
scikit-learn
```

Documentation:

```text
https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html
```

---

## 8. State-of-the-Art Direction

This model should be influenced by existing automatic DJ / MIR research, but built practically.

Relevant research direction:

```text
1. Automatic DJ systems rely on beat tracking, downbeat tracking, structural segmentation, key analysis, and replay gain.
2. Real-world DJ transition analysis shows that DJs often preserve tempo/key compatibility and choose cue points based on musical structure.
3. Data-driven DJ transition work has used real DJ mixes and controllable differentiable components such as EQ/faders.
4. Modern cue-point detection can be framed as an object-detection or structured prediction problem over musical representations.
```

Useful references:

```text
Automatic DJ Transitions with Differentiable Audio Effects and GANs:
https://arxiv.org/abs/2110.06525

From Raw Audio to a Seamless Mix:
https://link.springer.com/article/10.1186/s13636-018-0134-8

Computational Analysis of Real-World DJ Mixes:
https://archives.ismir.net/ismir2020/paper/000352.pdf

Cue Point Estimation using Object Detection:
https://arxiv.org/html/2407.06823v1

Automatic Detection of Cue Points for the Emulation of DJ Mixing:
https://direct.mit.edu/comj/article-pdf/46/3/67/2164818/comj_a_00652.pdf
```

This project should not copy these papers blindly. The goal is to build a production system that uses their core insight:

```text
DJ transitions are structural, rhythmic, harmonic, and stem-level events.
```

---

## 9. Preprocessing Requirements

### 9.1 Standard audio format

Every mix must be converted internally to:

```text
sample_rate: 44100 Hz preferred, 22050 Hz acceptable for analysis
channels: mono for feature extraction
channels: stereo preserved for later rendering
dtype: float32
loudness: do not normalize destructively
```

Keep original files unchanged.

Store metadata:

```text
mix_id
file_path
duration_seconds
sample_rate_original
sample_rate_processed
channels
file_hash
```

### 9.2 Windowing

Use sliding windows over each one-hour mix.

Recommended:

```text
window_length: 120 seconds
hop_length: 15 seconds
```

Alternative:

```text
window_length: 90 seconds
hop_length: 10 seconds
```

Reason:

```text
Most DJ transitions last around 15–90 seconds.
The window must include stable audio before and after the transition.
```

Each training window should contain enough context:

```text
normal before transition
transition region
normal after transition
```

Do not train only on tiny 5-second snippets.

---

## 10. Feature Extraction Requirements

For each mix, compute frame-level features.

Recommended frame rate:

```text
4 Hz to 10 Hz
```

That means one feature vector every:

```text
0.25 seconds to 0.10 seconds
```

### 10.1 Full-mix features

Required:

```text
mel spectrogram
log-mel spectrogram
RMS energy
onset strength
spectral centroid
spectral bandwidth
spectral rolloff
spectral flux / novelty
chroma
tempogram
beat confidence
local tempo estimate
```

### 10.2 Stem-based features

Run Demucs and compute features for each stem:

```text
drums
bass
vocals
other
```

For each stem compute:

```text
stem RMS energy
stem onset strength
stem spectral centroid
stem spectral flux
stem activity probability
stem-to-mixture energy ratio
```

Critical stem ratios:

```text
bass_ratio = bass_energy / total_energy
drum_ratio = drum_energy / total_energy
vocal_ratio = vocal_energy / total_energy
other_ratio = other_energy / total_energy
```

These are important because transitions often show:

```text
outgoing bass decreases
incoming drums increase
vocal density changes
harmonic content changes
bass ownership changes
```

### 10.3 Change features

For every feature stream, compute:

```text
first-order delta
second-order delta
local variance
rolling mean
rolling standard deviation
novelty score
```

Use rolling windows:

```text
2 seconds
4 seconds
8 seconds
16 seconds
32 seconds
```

Reason:

```text
Transitions are multi-scale events.
Some changes happen quickly; others happen across 8 or 16 bars.
```

### 10.4 Stability features

The detector must know whether the audio is stable or changing.

Compute:

```text
short-term energy variance
chroma stability
drum-pattern stability
bass-pattern stability
vocal activity stability
spectral self-similarity
```

Useful transition pattern:

```text
stable A → unstable/mixed → stable B
```

This is more important than raw energy alone.

---

## 11. Label Creation Strategy

The initial dataset has no manual boundaries. Therefore labels must be created in stages.

### Stage 1: Weak rule-based labels

Use a rule-based detector to generate rough candidate transitions.

A candidate transition should be created when:

```text
1. chroma novelty is high for a sustained region
2. stem activity ratios change significantly
3. bass/drum/vocal energy ownership shifts
4. spectral novelty remains elevated for more than 8 seconds
5. total RMS energy does not collapse suddenly
6. detected region length is between 12 and 90 seconds
```

Reject candidates when:

```text
1. total energy drops to near silence
2. the change is shorter than 8 seconds
3. only vocal activity changes but drums/bass/chroma stay stable
4. only a single drop onset occurs
5. the same groove resumes immediately after a short break
```

Output weak labels:

```text
normal
transition_start
transition_body
transition_end
```

### Stage 2: Human correction

Create a review interface or annotation file.

Minimum annotation format:

```json
{
  "mix_id": "mix_001",
  "transitions": [
    {
      "start": 222.2,
      "body_start": 231.8,
      "body_end": 252.4,
      "end": 260.1,
      "confidence": 1.0,
      "notes": "smooth bass swap into drum intro"
    }
  ]
}
```

Manual correction target:

```text
At least 200 confirmed transitions before first serious training.
At least 500 confirmed transitions for a strong model.
At least 1000+ confirmed transitions for production-grade evaluation.
```

With 50 hours of mixes, this should be achievable.

### Stage 3: Active learning

Train model v1 on corrected labels.

Then run model v1 across all mixes.

Prioritize human review for:

```text
1. high-confidence new detections
2. low-confidence ambiguous regions
3. disagreement between model and rule-based detector
4. likely false positives from breakdowns/drops
5. underrepresented genres/styles
```

This turns annotation into a loop instead of a one-time manual task.

---

## 12. Model Architecture

### 12.1 Do not use a simple 3-layer CNN as the final boundary detector

A small CNN can be used as a baseline, but it is not enough for production-quality temporal segmentation.

A transition is a sequence event. The model must understand time.

### 12.2 Recommended production architecture

Use a **hybrid temporal segmentation model**:

```text
Input features
    ↓
local audio encoder
    ↓
temporal context encoder
    ↓
segmentation head
    ↓
post-processing / boundary smoothing
```

Recommended architecture:

```text
Multi-channel feature tensor
    ↓
2D CNN or ConvNeXt-style local encoder
    ↓
Temporal Convolutional Network or Transformer Encoder
    ↓
Frame-level classification head
    ↓
CRF or rule-based smoothing layer
```

### 12.3 Input tensor

Input should include:

```text
log-mel spectrogram of full mix
log-mel spectrogram of drums stem
log-mel spectrogram of bass stem
log-mel spectrogram of vocals stem
log-mel spectrogram of other stem
engineered feature channels
```

Example tensor:

```text
shape = [channels, frequency_bins, time_frames]
```

Recommended channels:

```text
0: full mix log-mel
1: drums log-mel
2: bass log-mel
3: vocals log-mel
4: other log-mel
5: onset strength broadcast channel
6: RMS energy broadcast channel
7: chroma novelty broadcast channel
8: bass ratio broadcast channel
9: drum ratio broadcast channel
10: vocal ratio broadcast channel
```

Alternative design:

```text
Use mel/stem spectrograms through CNN.
Use engineered features through a separate MLP.
Fuse both before the temporal encoder.
```

This is preferred for clean implementation.

### 12.4 Output

Frame-level class probabilities:

```text
P(normal)
P(transition_start)
P(transition_body)
P(transition_end)
```

Output shape:

```text
[time_frames, 4]
```

The model must output probabilities, not just hard labels.

---

## 13. Recommended Model Variants

### Baseline model

Use for sanity check only:

```text
CNN + BiGRU + frame-level classifier
```

Pros:

```text
simple
fast
good first benchmark
```

Cons:

```text
limited long-range structure
may confuse drops/breakdowns with transitions
```

### Strong model

Use for main training:

```text
CNN/ConvNeXt audio encoder + Transformer temporal encoder
```

Pros:

```text
handles longer context
learns stable → changing → stable patterns
better for 90–180 second windows
```

Cons:

```text
more expensive
requires careful regularization
```

### Production model

Use after labels improve:

```text
CNN/ConvNeXt encoder
+ Transformer encoder
+ auxiliary heads
+ post-processing
```

Auxiliary heads:

```text
transition_center_prediction
boundary_distance_regression
stem_change_prediction
energy_smoothness_prediction
```

Why auxiliary heads help:

```text
They force the network to learn musical structure, not just class labels.
```

---

## 14. Auxiliary Tasks

To make the model stronger, train it with auxiliary objectives.

Main task:

```text
frame-level transition state classification
```

Auxiliary tasks:

```text
1. predict distance to nearest transition start
2. predict distance to nearest transition end
3. predict whether the window contains any transition
4. predict transition center timestamp
5. predict stem ownership change score
6. predict chroma novelty score
7. predict whether this is a false-positive-prone breakdown/drop
```

This makes the model more robust and less demo-like.

---

## 15. Loss Function

Use a weighted combination:

```text
total_loss =
  frame_classification_loss
  + boundary_distance_loss
  + transition_presence_loss
  + smoothness_regularization
```

### 15.1 Frame classification loss

Use:

```text
weighted cross entropy
```

Reason:

```text
normal frames will heavily outnumber transition frames
```

Class weights should compensate for imbalance.

### 15.2 Boundary distance loss

Use:

```text
Huber loss or Smooth L1 loss
```

Target:

```text
distance in seconds to nearest transition boundary
```

### 15.3 Smoothness regularization

Discourage unrealistic predictions like:

```text
normal → start → normal → body → normal → end
```

Encourage valid sequence order:

```text
normal → start → body → end → normal
```

Post-processing can enforce this, but the model should also be trained to prefer it.

---

## 16. Post-Processing Requirements

Raw model probabilities must be converted into clean transition intervals.

Post-processing must:

```text
1. smooth probabilities over time
2. remove tiny detections shorter than 8 seconds
3. merge adjacent detections separated by less than 5 seconds
4. enforce valid order: start before body before end
5. reject transitions longer than 120 seconds unless confidence is very high
6. reject detections where energy collapses unnaturally
7. output calibrated confidence scores
```

Recommended output:

```json
{
  "mix_id": "mix_001",
  "transitions": [
    {
      "start": 222.2,
      "body_start": 231.8,
      "body_end": 252.4,
      "end": 260.1,
      "confidence": 0.93,
      "duration": 37.9
    }
  ]
}
```

---

## 17. Evaluation Requirements

Do not evaluate only with frame accuracy.

Frame accuracy will be misleading because most frames are normal.

Required metrics:

```text
frame-level macro F1
transition-class F1
boundary precision
boundary recall
boundary F1
mean absolute boundary error in seconds
event-level precision
event-level recall
event-level F1
false positives per hour
missed transitions per hour
```

### 17.1 Boundary tolerance

Evaluate boundary predictions using tolerance windows:

```text
strict: ±2 seconds
standard: ±5 seconds
loose: ±10 seconds
```

Report all three.

### 17.2 Event-level matching

A predicted transition counts as correct if:

```text
1. predicted interval overlaps with a ground-truth transition
2. intersection-over-union exceeds threshold
3. start/end boundary errors are within tolerance
```

Recommended IoU thresholds:

```text
0.30
0.50
```

### 17.3 Required production targets

Minimum acceptable:

```text
event F1 above 0.70 at ±10 sec tolerance
false positives below 6 per hour
missed transitions below 25%
```

Strong target:

```text
event F1 above 0.80 at ±5 sec tolerance
false positives below 3 per hour
missed transitions below 15%
```

Excellent target:

```text
event F1 above 0.88 at ±5 sec tolerance
false positives below 2 per hour
missed transitions below 10%
```

---

## 18. Dataset Splitting

Split by mix file, not by windows.

Correct:

```text
train: mix_001 to mix_035
validation: mix_036 to mix_043
test: mix_044 to mix_050
```

Incorrect:

```text
random windows from all mixes across train/val/test
```

Why:

```text
Random window splitting leaks the same mix style and neighbouring audio into train and test.
```

Recommended split:

```text
70% train
15% validation
15% test
```

If mixes have known styles/genres, stratify by style.

---

## 19. Data Augmentation

Use careful audio augmentation.

Allowed:

```text
small gain changes
small EQ coloration
mild background compression simulation
small tempo variation only if labels are adjusted correctly
small pitch shift only if harmony features are recomputed
mix-level noise floor variation
```

Avoid:

```text
random cropping that destroys boundary labels
large tempo changes
large pitch shifts
augmentation that creates impossible DJ behaviour
augmentation that changes transition timing without updating labels
```

The goal is robustness, not artificial chaos.

---

## 20. Failure Cases to Explicitly Test

The detector must be tested against:

```text
1. single-song breakdowns
2. single-song drops
3. chorus entries
4. long intros
5. long outros
6. acapella sections
7. instrumental breaks
8. low-energy mixes
9. very dense mixes
10. quick cuts
11. long smooth blends
12. tempo changes
13. key changes inside a single song
14. remixes with unstable arrangement
15. Bollywood / Punjabi / house / hip-hop / commercial party styles if present
```

Create a failure-case report after every model version.

---

## 21. Production Outputs

For every mix file, produce:

```text
predicted transition JSON
CSV summary
diagnostic plots
confidence report
```

Example files:

```text
data/predictions/mix_001_transitions.json
data/predictions/mix_001_transitions.csv
reports/mix_001_timeline.png
reports/mix_001_confidence_plot.png
reports/model_v001_eval.md
```

Required JSON schema:

```json
{
  "mix_id": "mix_001",
  "source_file": "mixes_by_dj/mix_001.wav",
  "duration_seconds": 3600.0,
  "model_version": "boundary_detector_v001",
  "transitions": [
    {
      "transition_id": "mix_001_t001",
      "start_seconds": 222.2,
      "body_start_seconds": 231.8,
      "body_end_seconds": 252.4,
      "end_seconds": 260.1,
      "confidence": 0.93,
      "duration_seconds": 37.9
    }
  ]
}
```

---

## 22. Visual Diagnostics

The model must generate plots for debugging.

Each detected transition should show:

```text
waveform
full-mix log-mel
drums/bass/vocals/other energy
RMS energy
onset strength
chroma novelty
predicted class probabilities
final transition boundary
```

This is required because audio ML cannot be trusted without visual/audio inspection.

For each predicted transition, export a short audio preview:

```text
30 seconds before predicted start
transition region
30 seconds after predicted end
```

Example:

```text
reports/previews/mix_001_t001_preview.wav
```

---

## 23. Training Manifest

Create a manifest file before training.

Example:

```csv
mix_id,file_path,duration_seconds,split,label_path,feature_path
mix_001,mixes_by_dj/mix_001.wav,3600,train,data/processed/labels/mix_001.json,data/processed/features/mix_001.parquet
mix_002,mixes_by_dj/mix_002.wav,3600,train,data/processed/labels/mix_002.json,data/processed/features/mix_002.parquet
```

The training code must read from the manifest, not hardcoded file paths.

---

## 24. Implementation Modules

Recommended source structure:

```text
src/
  config.py
  ingest_mixes.py
  separate_stems.py
  extract_features.py
  weak_label_transitions.py
  review_export.py
  dataset.py
  model_boundary_detector.py
  train_boundary_detector.py
  predict_boundaries.py
  postprocess_boundaries.py
  evaluate_boundaries.py
  plot_diagnostics.py
```

Each module should be direct and minimal. Avoid unnecessary abstractions.

---

## 25. Configuration Requirements

Use a single config file:

```text
configs/boundary_detector.yaml
```

It should include:

```yaml
data:
  input_dir: mixes_by_dj
  processed_dir: data/processed
  predictions_dir: data/predictions
  reports_dir: reports

audio:
  sample_rate: 44100
  mono_for_features: true
  window_seconds: 120
  hop_seconds: 15
  feature_fps: 4

features:
  n_mels: 128
  n_fft: 2048
  hop_length: 512
  use_demucs_stems: true
  use_chroma: true
  use_tempogram: true

labels:
  classes:
    - normal
    - transition_start
    - transition_body
    - transition_end

model:
  architecture: cnn_transformer_temporal_segmentation
  hidden_dim: 256
  num_transformer_layers: 4
  dropout: 0.15

training:
  batch_size: 8
  learning_rate: 0.0003
  epochs: 80
  early_stopping_patience: 12
  class_weighting: true

postprocessing:
  min_transition_seconds: 8
  max_transition_seconds: 120
  merge_gap_seconds: 5
  smoothing_seconds: 2

evaluation:
  boundary_tolerances_seconds:
    - 2
    - 5
    - 10
```

---

## 26. Minimum Viable Version

MVP is still production-minded, but smaller.

MVP must include:

```text
1. scan mixes_by_dj/
2. create manifest
3. extract full-mix features
4. run Demucs on at least a subset
5. generate weak transition candidates
6. export candidate timestamps
7. manually correct at least 100 transitions
8. train CNN + BiGRU baseline
9. evaluate event-level F1 and false positives per hour
10. export JSON predictions and preview audio clips
```

MVP must not be:

```text
a notebook-only experiment
a single binary classifier
a model trained on random screenshots of spectrograms
a model evaluated only with accuracy
a system with no human review loop
```

---

## 27. Production-Grade Version

Production-grade version must include:

```text
1. corrected labels for 500–1000+ transitions
2. stem-aware features for all mixes
3. CNN/ConvNeXt + Transformer temporal segmentation model
4. auxiliary losses
5. event-level evaluation
6. per-style failure analysis
7. calibrated confidence scores
8. active-learning review loop
9. versioned datasets and model checkpoints
10. reproducible config-driven training
```

---

## 28. What This Model Is Not Responsible For

The Transition Boundary Detector does **not**:

```text
1. create new transitions
2. choose the next song
3. rank candidate cue pairs
4. render the remix
5. predict EQ automation
6. generate audio
```

Its only job is:

```text
turn long unlabeled DJ mixes into structured transition examples
```

That makes later models possible.

---

## 29. How This Feeds the Next Models

Once boundaries are detected, each transition becomes a training example.

Example:

```text
before transition: 30 seconds
transition: detected start → detected end
after transition: 30 seconds
```

These examples feed:

```text
Transition Strategy Classifier:
  learns what kind of transition it was

Compatibility Ranker:
  learns what A-exit and B-entry regions look compatible

Automation Curve Predictor:
  later learns stem/EQ/fader movement patterns
```

Therefore, boundary detection quality directly controls the quality of the whole DJ engine.

---

## 30. Acceptance Criteria

The first ML model is acceptable only when it can:

```text
1. process all files in mixes_by_dj/
2. output transition boundaries for each mix
3. distinguish transitions from normal drops/breakdowns
4. produce preview clips for human review
5. report event-level precision, recall, F1
6. report false positives per hour
7. report missed transitions per hour
8. export predictions in JSON and CSV
9. generate visual diagnostics
10. improve after human correction through active learning
```

The model is not acceptable if:

```text
1. it only works on one mix
2. it only detects obvious hard cuts
3. it fails on smooth blends
4. it has no stem features
5. it has no temporal modelling
6. it reports only accuracy
7. it cannot export reviewable timestamps
8. it cannot be retrained reproducibly
```

---

## 31. Final Technical Summary

The Transition Boundary Detector should be a **stem-aware temporal segmentation model** trained on user-provided DJ mixes from:

```text
mixes_by_dj/
```

It should use:

```text
librosa for MIR features
Demucs for stems
PyTorch for temporal segmentation
scikit-learn for evaluation
human correction for reliable labels
active learning for dataset improvement
```

The model should output:

```text
transition start
transition body
transition end
confidence score
preview audio
diagnostic plots
```

The goal is not to build a cute demo. The goal is to build the first serious data layer for a state-of-the-art DJ remix engine that can later learn strategy, compatibility, and rendering behaviour from real human DJ transitions.
