"""Score a Whisper transcription using only signals the API gives us.

We never have ground-truth text, so we lean on three internal Whisper
diagnostics that correlate well with transcript quality:

  - avg_logprob:        per-token mean log-prob; closer to 0 is better.
                        Typical range roughly [-1.0, 0.0]; <= -1.0 is poor.
  - no_speech_prob:     Whisper's own "this segment is silence/garbage"
                        signal; lower is better.
  - compression_ratio:  ratio of text to tokens after gzip; > 2.4 is
                        Whisper's own cutoff for "likely repetition loop".

The composite score is a weighted sum, normalized so positive = good,
negative = poor, with hard penalties for the failure modes Whisper itself
flags. Weights are intentionally not tunable knobs in the public API; the
optimizer just needs a comparable score across runs of the same file.
"""

from __future__ import annotations

import dataclasses
import math
from typing import List

from .api_client import TranscriptionResult, TranscriptSegment


# Whisper's own thresholds for "this segment is garbage", from the upstream
# decoding loop in openai-whisper.
_COMPRESSION_RATIO_LIMIT = 2.4
_LOGPROB_LIMIT = -1.0
_NO_SPEECH_LIMIT = 0.6


@dataclasses.dataclass
class TranscriptScore:
    composite: float
    mean_logprob: float
    mean_no_speech: float
    max_compression: float
    bad_segment_count: int
    total_segments: int

    @property
    def bad_segment_ratio(self) -> float:
        if self.total_segments == 0:
            return 0.0
        return self.bad_segment_count / self.total_segments


def _is_bad_segment(seg: TranscriptSegment) -> bool:
    return (
        seg.avg_logprob < _LOGPROB_LIMIT
        or seg.no_speech_prob > _NO_SPEECH_LIMIT
        or seg.compression_ratio > _COMPRESSION_RATIO_LIMIT
    )


def score_transcript(result: TranscriptionResult) -> TranscriptScore:
    segments = result.segments
    if not segments:
        # No segments at all — either an empty file or a non-verbose response.
        # Treat as neutral-bad so anything with real segments wins.
        return TranscriptScore(
            composite=-2.0,
            mean_logprob=0.0,
            mean_no_speech=1.0,
            max_compression=1.0,
            bad_segment_count=0,
            total_segments=0,
        )

    mean_logprob = sum(s.avg_logprob for s in segments) / len(segments)
    mean_no_speech = sum(s.no_speech_prob for s in segments) / len(segments)
    max_compression = max(s.compression_ratio for s in segments)
    bad = sum(1 for s in segments if _is_bad_segment(s))

    # Composite: avg_logprob is the primary signal, modulated by penalties.
    # Adding 1.0 shifts the typical range to [0, 1] so positives mean "good".
    composite = (mean_logprob + 1.0)
    composite -= 0.5 * mean_no_speech
    if max_compression > _COMPRESSION_RATIO_LIMIT:
        composite -= 0.5 * (max_compression - _COMPRESSION_RATIO_LIMIT)
    composite -= 0.25 * (bad / len(segments))

    # Guard against NaN sneaking out (e.g. malformed segment data).
    if math.isnan(composite) or math.isinf(composite):
        composite = -2.0

    return TranscriptScore(
        composite=composite,
        mean_logprob=mean_logprob,
        mean_no_speech=mean_no_speech,
        max_compression=max_compression,
        bad_segment_count=bad,
        total_segments=len(segments),
    )


def problem_segments(result: TranscriptionResult) -> List[TranscriptSegment]:
    """Return segments Whisper itself would flag as low-quality."""
    return [s for s in result.segments if _is_bad_segment(s)]
