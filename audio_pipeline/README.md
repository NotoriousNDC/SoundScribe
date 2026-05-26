# `audio_pipeline` — iterative cleaning + OpenAI Whisper transcription

A drop-in module that takes a raw audio file, tries several preprocessing
recipes against the OpenAI Whisper API, and returns the transcript that
scores highest against Whisper's own internal quality signals.

## What it actually does

For each preprocessing candidate (currently 9 curated ffmpeg recipes —
baseline, highpass, bandpass, loudnorm, dynaudnorm, light/heavy denoise,
podcast rescue):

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
