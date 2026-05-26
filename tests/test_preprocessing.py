import os

import pytest

from audio_pipeline.preprocessing import (
    BASELINE,
    DEFAULT_CANDIDATES,
    PreprocessConfig,
    candidates_by_name,
    cleaned_audio,
    ffmpeg_available,
)


def test_default_candidates_have_unique_names():
    names = [c.name for c in DEFAULT_CANDIDATES]
    assert len(names) == len(set(names))


def test_baseline_filter_chain_is_empty():
    assert BASELINE.filter_chain() == ""


def test_filter_chain_joins_with_commas():
    cfg = PreprocessConfig(name="t", filters=("highpass=f=80", "lowpass=f=8000"))
    assert cfg.filter_chain() == "highpass=f=80,lowpass=f=8000"


def test_candidates_by_name_round_trips():
    result = candidates_by_name(["baseline", "voice_clean"])
    assert [c.name for c in result] == ["baseline", "voice_clean"]


def test_candidates_by_name_rejects_unknown():
    with pytest.raises(KeyError):
        candidates_by_name(["baseline", "no_such_recipe"])


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")
def test_baseline_apply_produces_wav(tmp_path):
    # Generate a 1-second sine wave WAV with ffmpeg as a known-good input.
    import subprocess
    src = tmp_path / "src.wav"
    subprocess.check_call([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
        "-ac", "2", "-ar", "44100", str(src),
    ])
    with cleaned_audio(BASELINE, str(src)) as cleaned:
        assert os.path.exists(cleaned)
        assert os.path.getsize(cleaned) > 0
    assert not os.path.exists(cleaned)


def test_apply_raises_when_ffmpeg_missing(monkeypatch):
    monkeypatch.setattr("audio_pipeline.preprocessing.shutil.which", lambda _: None)
    with pytest.raises(Exception):
        BASELINE.apply("anything.wav")
