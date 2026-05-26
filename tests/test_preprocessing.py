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


# --- Noise-profile-targeted candidates -----------------------------------
#
# These guard against silent regressions: the candidate set tuned for the
# "running water + bumps/scratches, all vocal frequencies" profile must keep
# (a) the right filters and (b) its place in DEFAULT_CANDIDATES.


def _config(name):
    return next(c for c in DEFAULT_CANDIDATES if c.name == name)


@pytest.mark.parametrize(
    "name,must_contain",
    [
        ("voice_full_band", ["highpass=f=70", "lowpass=f=12000"]),
        ("afftdn_track_light", ["tn=1"]),
        ("afftdn_track_heavy", ["tn=1"]),
        ("anlmdn", ["anlmdn"]),
        ("declick", ["adeclick"]),
        ("declip", ["adeclip"]),
        ("water_and_bumps", ["highpass=f=80", "adeclick", "afftdn", "tn=1", "dynaudnorm"]),
        ("water_and_bumps_full_band", ["highpass=f=70", "lowpass=f=12000", "adeclick", "afftdn"]),
        ("water_and_bumps_heavy", ["adeclick", "afftdn", "anlmdn"]),
        ("two_pass_denoise", ["afftdn=nr=15:nf=-25:tn=1", "afftdn=nr=10:nf=-25:tn=1"]),
    ],
)
def test_noise_profile_candidate_has_expected_filters(name, must_contain):
    cfg = _config(name)
    chain = cfg.filter_chain()
    for needle in must_contain:
        assert needle in chain, f"{name} chain missing {needle!r}: {chain}"


def test_water_and_bumps_full_band_preserves_high_vocal_freqs():
    # The whole point of the "_full_band" variant is to NOT cut at 8 kHz.
    cfg = _config("water_and_bumps_full_band")
    assert "lowpass=f=8000" not in cfg.filter_chain()
    assert "lowpass=f=12000" in cfg.filter_chain()


def test_targeted_candidates_in_default_set():
    names = {c.name for c in DEFAULT_CANDIDATES}
    for required in (
        "voice_full_band",
        "afftdn_track_light",
        "afftdn_track_heavy",
        "anlmdn",
        "declick",
        "declip",
        "water_and_bumps",
        "water_and_bumps_full_band",
        "water_and_bumps_heavy",
        "two_pass_denoise",
    ):
        assert required in names, f"{required} missing from DEFAULT_CANDIDATES"
