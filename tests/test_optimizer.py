"""Optimizer behavior tests.

We never touch ffmpeg or the OpenAI API here: `transcribe_fn` is injected,
and we monkey-patch `cleaned_audio` to be a no-op pass-through so the
optimizer thinks each candidate ran successfully on the input path.
"""

import contextlib
import os

import pytest

from audio_pipeline import optimizer
from audio_pipeline.api_client import TranscriptionResult
from audio_pipeline.optimizer import (
    OptimizationResult,
    clean_and_transcribe,
)
from audio_pipeline.preprocessing import PreprocessConfig
from tests.conftest import make_result, make_segment


@pytest.fixture(autouse=True)
def _stub_cleaned_audio(monkeypatch):
    """Skip ffmpeg: yield the input path unchanged for every candidate."""

    @contextlib.contextmanager
    def _passthrough(_cfg, input_path):
        yield input_path

    monkeypatch.setattr(optimizer, "cleaned_audio", _passthrough)


@pytest.fixture
def fake_audio(tmp_path):
    p = tmp_path / "audio.wav"
    p.write_bytes(b"RIFF....fake")
    return str(p)


def _candidate(name: str) -> PreprocessConfig:
    return PreprocessConfig(name=name, filters=(), description=name)


def _make_transcribe_fn(score_map):
    """Build a transcribe_fn that returns a hand-tuned result per config name."""

    def _fn(config_name, path, language):
        avg_logprob, no_speech_prob, compression_ratio, text = score_map[config_name]
        return make_result(
            text=text,
            segments=[
                make_segment(
                    text=text,
                    avg_logprob=avg_logprob,
                    no_speech_prob=no_speech_prob,
                    compression_ratio=compression_ratio,
                )
            ],
        )

    return _fn


def test_picks_highest_scoring_candidate(fake_audio):
    candidates = [_candidate("baseline"), _candidate("voice_clean"), _candidate("denoise_heavy")]
    transcribe = _make_transcribe_fn({
        "baseline":      (-0.7, 0.3, 1.5, "noisy baseline"),
        "voice_clean":   (-0.2, 0.05, 1.4, "the clean transcript"),
        "denoise_heavy": (-0.4, 0.1, 1.5, "over-smoothed"),
    })
    result = clean_and_transcribe(
        fake_audio,
        candidates=candidates,
        transcribe_fn=transcribe,
    )
    assert isinstance(result, OptimizationResult)
    assert result.winning_config == "voice_clean"
    assert result.text == "the clean transcript"
    # All candidates were evaluated and sorted descending by composite.
    assert [c.config_name for c in result.per_candidate][0] == "voice_clean"
    assert all(
        result.per_candidate[i].score.composite >= result.per_candidate[i + 1].score.composite
        for i in range(len(result.per_candidate) - 1)
    )


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        clean_and_transcribe(
            str(tmp_path / "does-not-exist.wav"),
            candidates=[_candidate("baseline")],
            transcribe_fn=lambda *_: make_result(),
        )


def test_empty_candidate_list_rejected(fake_audio):
    with pytest.raises(ValueError):
        clean_and_transcribe(
            fake_audio,
            candidates=[],
            transcribe_fn=lambda *_: make_result(),
        )


def test_long_file_uses_chunks_and_applies_winner(monkeypatch, fake_audio):
    """When segmentation returns chunks, only the first chunk runs the full
    search; subsequent chunks reuse the winning config."""
    from audio_pipeline.segmentation import Chunk

    chunk_paths = [fake_audio + f".chunk{i}" for i in range(3)]
    for p in chunk_paths:
        with open(p, "wb") as fh:
            fh.write(b"fake")

    fake_chunks = [
        Chunk(index=i, path=p, start=i * 300.0, end=(i + 1) * 300.0,
              overlap_before=0.0, overlap_after=0.0)
        for i, p in enumerate(chunk_paths)
    ]
    monkeypatch.setattr(optimizer, "split_audio", lambda *a, **kw: fake_chunks)
    monkeypatch.setattr(optimizer, "cleanup_chunks", lambda chunks: None)

    candidates = [_candidate("baseline"), _candidate("voice_clean")]
    calls = []

    def transcribe(config_name, path, language):
        calls.append((config_name, path))
        scores = {
            "baseline":    (-0.6, 0.2, 1.5, f"baseline-{path}"),
            "voice_clean": (-0.15, 0.05, 1.4, f"voice-{path}"),
        }
        avg, ns, cr, text = scores[config_name]
        return make_result(text=text, segments=[
            make_segment(text=text, avg_logprob=avg, no_speech_prob=ns, compression_ratio=cr)
        ])

    result = clean_and_transcribe(
        fake_audio,
        candidates=candidates,
        transcribe_fn=transcribe,
        segment_threshold_sec=60.0,  # force multi-chunk path
        segment_length_sec=300.0,
    )

    assert result.winning_config == "voice_clean"
    # First chunk runs both candidates (full search).
    first_chunk_calls = [c for c in calls if c[1] == chunk_paths[0]]
    assert {c[0] for c in first_chunk_calls} == {"baseline", "voice_clean"}
    # Subsequent chunks should only call the winning config.
    later_chunk_calls = [c for c in calls if c[1] in chunk_paths[1:]]
    assert {c[0] for c in later_chunk_calls} == {"voice_clean"}
    assert len(result.per_chunk) == 3
    # Stitched text contains every chunk's transcript.
    for path in chunk_paths:
        assert f"voice-{path}" in result.text


def test_long_file_rescue_falls_back_to_runner_up(monkeypatch, fake_audio):
    """A chunk with a poor score under the winner should be retried with
    the runner-up; the better transcript wins per chunk."""
    from audio_pipeline.segmentation import Chunk

    chunk_paths = [fake_audio + ".c0", fake_audio + ".c1"]
    for p in chunk_paths:
        with open(p, "wb") as fh:
            fh.write(b"fake")

    chunks = [
        Chunk(index=0, path=chunk_paths[0], start=0, end=300,
              overlap_before=0, overlap_after=0),
        Chunk(index=1, path=chunk_paths[1], start=300, end=600,
              overlap_before=0, overlap_after=0),
    ]
    monkeypatch.setattr(optimizer, "split_audio", lambda *a, **kw: chunks)
    monkeypatch.setattr(optimizer, "cleanup_chunks", lambda chunks: None)

    candidates = [_candidate("voice_clean"), _candidate("podcast_rescue")]

    def transcribe(config_name, path, language):
        # Chunk 0: voice_clean is the runaway winner.
        # Chunk 1: voice_clean is bad; podcast_rescue is dramatically better.
        if path == chunk_paths[0]:
            if config_name == "voice_clean":
                return make_result(text="clean0", segments=[make_segment(
                    text="clean0", avg_logprob=-0.15, no_speech_prob=0.05, compression_ratio=1.4)])
            return make_result(text="rescue0", segments=[make_segment(
                text="rescue0", avg_logprob=-0.5, no_speech_prob=0.2, compression_ratio=1.5)])
        # Chunk 1
        if config_name == "voice_clean":
            return make_result(text="clean1-bad", segments=[make_segment(
                text="clean1-bad", avg_logprob=-1.5, no_speech_prob=0.7, compression_ratio=3.0)])
        return make_result(text="rescue1-good", segments=[make_segment(
            text="rescue1-good", avg_logprob=-0.2, no_speech_prob=0.05, compression_ratio=1.4)])

    result = clean_and_transcribe(
        fake_audio,
        candidates=candidates,
        transcribe_fn=transcribe,
        segment_threshold_sec=60.0,
        rescue_score_threshold=0.4,  # high enough to trigger rescue on chunk 1
    )

    assert result.per_chunk[0].winning_config == "voice_clean"
    assert result.per_chunk[1].winning_config == "podcast_rescue"
    assert "clean0" in result.text
    assert "rescue1-good" in result.text
    assert "clean1-bad" not in result.text


def test_segmentation_failure_falls_back_to_single_file_mode(monkeypatch, fake_audio):
    """If ffprobe is missing or split_audio raises, treat as a short file."""

    def boom(*a, **kw):
        raise RuntimeError("no ffprobe")

    monkeypatch.setattr(optimizer, "split_audio", boom)

    candidates = [_candidate("baseline")]
    transcribe = _make_transcribe_fn({
        "baseline": (-0.2, 0.05, 1.4, "single-shot transcript"),
    })

    result = clean_and_transcribe(
        fake_audio,
        candidates=candidates,
        transcribe_fn=transcribe,
    )
    assert result.text == "single-shot transcript"
    assert result.per_chunk == []
