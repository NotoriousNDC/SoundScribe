"""Shared fixtures for the audio_pipeline test suite.

Adds the repo root to sys.path so `import audio_pipeline` works without an
editable install, and exposes builders for fake Whisper API responses so
tests can simulate noisy vs. clean transcripts without ffmpeg or network.
"""

import os
import sys
from typing import List, Optional

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from audio_pipeline.api_client import TranscriptSegment, TranscriptionResult


def make_segment(
    *,
    text: str = "hello world",
    avg_logprob: float = -0.2,
    no_speech_prob: float = 0.05,
    compression_ratio: float = 1.4,
    start: float = 0.0,
    end: float = 2.0,
) -> TranscriptSegment:
    return TranscriptSegment(
        start=start,
        end=end,
        text=text,
        avg_logprob=avg_logprob,
        no_speech_prob=no_speech_prob,
        compression_ratio=compression_ratio,
    )


def make_result(
    text: str = "hello world",
    *,
    language: Optional[str] = "en",
    duration: Optional[float] = 5.0,
    segments: Optional[List[TranscriptSegment]] = None,
) -> TranscriptionResult:
    if segments is None:
        segments = [make_segment(text=text)]
    return TranscriptionResult(
        text=text,
        language=language,
        duration=duration,
        segments=segments,
    )


@pytest.fixture
def make_segment_fixture():
    return make_segment


@pytest.fixture
def make_result_fixture():
    return make_result
