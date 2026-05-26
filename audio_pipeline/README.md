# `audio_pipeline` — iterative cleaning + OpenAI Whisper transcription

A drop-in module that takes a raw audio file, tries several preprocessing
recipes against the OpenAI Whisper API, and returns the transcript that
scores highest against Whisper's own internal quality signals.

## What it actually does

For each preprocessing candidate (a curated set of ffmpeg recipes — see
[Candidates](#candidates) below):

1. Run `ffmpeg` to produce a cleaned 16 kHz mono WAV.
2. Send it to `openai.audio.transcriptions.create(model="whisper-1",
   response_format="verbose_json")`.
3. Score the result using Whisper's own per-segment diagnostics:
   `avg_logprob`, `no_speech_prob`, `compression_ratio` — the same signals
   Whisper itself uses to decide a segment is garbage.
4. Keep the highest-scoring transcript.

For files longer than `segment_threshold_sec` (default 10 minutes) the file
is split into overlapping chunks. The full candidate search runs on the
first chunk only; the winning config is then applied to every other chunk.
Chunks that still score poorly are re-run with the runner-up config and the
better transcript wins per-chunk.

## Usage

### CLI

```bash
export OPENAI_API_KEY=sk-...
python -m audio_pipeline path/to/episode.mp3 --verbose
python -m audio_pipeline path/to/episode.mp3 --json > result.json
```

### Library

```python
from audio_pipeline import clean_and_transcribe, WhisperClient

client = WhisperClient()  # uses OPENAI_API_KEY
result = clean_and_transcribe("episode.mp3", client=client, language="en")

print(result.winning_config)        # e.g. "voice_clean"
print(result.score.composite)       # higher = better
print(result.text)                  # final transcript
for outcome in result.per_candidate:
    print(outcome.config_name, outcome.score.composite)
```

The `transcribe_fn` parameter lets tests inject a stub instead of going to
the API — see `tests/test_optimizer.py`.

## Candidates

The default set covers two axes: (a) noise type and (b) signal bandwidth.

**General-purpose**
- `baseline` — resample only.
- `highpass` — removes sub-80 Hz rumble.
- `bandpass_voice` — 80 Hz – 8 kHz (standard speech band).
- `voice_full_band` — 70 Hz – 12 kHz (preserves sibilance / fricatives).
- `loudnorm`, `dynaudnorm` — normalization, no denoise.
- `voice_clean` — bandpass + light denoise + loudnorm. Good default.

**Stationary broadband noise** (running water, HVAC, room tone)
- `denoise_light`, `denoise_heavy` — single-pass `afftdn` without tracking.
- `afftdn_track_light`, `afftdn_track_heavy` — `afftdn` with adaptive noise
  tracking (`tn=1`). Better than the non-tracking versions when the noise
  level drifts over time, which water usually does.
- `anlmdn` — non-local-means denoise. Complementary to `afftdn` for
  correlated low-level hiss.
- `two_pass_denoise` — two gentle `afftdn` passes; often preserves
  consonants better than one aggressive pass.

**Transients** (bumps, scratches, mic-handling clicks)
- `declick` — `adeclick` for short transient clicks.
- `declip` — `adeclip` for hard-clipped loud bumps.

**Targeted combinations** (running water + bumps, all vocal frequencies)
- `water_and_bumps` — `highpass=80 → adeclick → afftdn(tn=1) → dynaudnorm`.
- `water_and_bumps_full_band` — same with 70 Hz – 12 kHz band.
- `water_and_bumps_heavy` — adds `anlmdn` on top for stubborn broadband
  noise.
- `podcast_rescue` — heavy denoise + dynaudnorm for very rough field audio.

When run with `--verbose`, the CLI logs a ranked table of every candidate
with its `mean_logprob`, `mean_no_speech_prob`, `max_compression_ratio`,
and bad-segment count, so you can see *which* signal a chain is improving
or breaking.

## Recursive optimization

Pass `--recursive` (or `recursive=True`) to keep optimizing after the base
candidate search. After the winner is chosen, the optimizer:

1. Tries stacking each refinement filter (`declick`, `declip`,
   `afftdn-track`, `anlmdn`, `dynaudnorm`, `loudnorm`) on top of the
   current winning chain — skipping any filter token already present so
   it doesn't double-apply.
2. Re-scores every stacked variant.
3. Accepts the best one **only if** its composite score beats the current
   winner by more than `--min-improvement` (default `0.02`).
4. If accepted, repeats from (1) on the new chain, up to
   `--max-recursion-depth` levels (default `3`). Otherwise stops.

Each accepted step adds one round of API calls (~6 per round). Use it for
recordings where the base search picked a winner that's "good but
not great" — typically `mean_no_speech > 0.15` or `bad_segment_ratio > 0.1`.

The full attempt-by-attempt history is logged at INFO and is in
`result.refinement_history` / the `refinement_history` JSON field. Each
step records the stacked config name, score, and whether it was accepted.

```bash
python -m audio_pipeline noisy.ogg --recursive --verbose
# stderr:
# # recursive refinement history:
# #  [✓] depth=1 voice_clean+declick                    score=+0.745 logprob=-0.155 no_speech=0.040
# #  [ ] depth=1 voice_clean+anlmdn                     score=+0.612 ...
# #  [✓] depth=2 voice_clean+declick+afftdn_track       score=+0.812 logprob=-0.108 no_speech=0.030
```

## Scoring

Composite score, higher = better:

```
score = (mean(avg_logprob) + 1.0)
      - 0.5 * mean(no_speech_prob)
      - 0.5 * max(0, max(compression_ratio) - 2.4)
      - 0.25 * (bad_segment_count / total_segments)
```

The `+1.0` shift puts typical real-speech output in the positive range
(`avg_logprob` is typically -0.3 to -0.1 for clean speech). The thresholds
match those Whisper uses internally to flag bad segments.

## Requirements

- Python 3.9+
- `openai>=1.0`
- `ffmpeg` and `ffprobe` on `PATH` (for preprocessing and long-file
  segmentation)

`ffmpeg` is detected at runtime; the module raises a clear `FFmpegError`
if it is missing rather than failing partway through.

## Where this plugs into SoundScribe

`app.py`'s `/transcribe` route now calls
`clean_and_transcribe(file_path, client=_whisper_client)` instead of the
in-process `whisper.load_model("medium")`. That removes the ~1.5 GB model
load from the web tier and means uploaded audio is preprocessed before
being sent to OpenAI.
