"""Audio preprocessing via ffmpeg filter graphs.

Each PreprocessConfig is a named bundle of ffmpeg `-af` filters plus a fixed
output format (16 kHz mono WAV) — what Whisper expects internally, and what
keeps OpenAI API payloads small.

Run a config with apply(input_path) -> output_path; the caller is responsible
for deleting the output file when done (or use the `cleaned_audio` context
manager).
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import shutil
import subprocess
import tempfile
from typing import Iterable, List, Optional, Sequence


class FFmpegError(RuntimeError):
    """Raised when an ffmpeg invocation exits non-zero."""


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


@dataclasses.dataclass(frozen=True)
class PreprocessConfig:
    """One named preprocessing recipe.

    `filters` is a list of ffmpeg filter strings joined with ',' into -af.
    An empty list means re-encode only (still resampled to 16 kHz mono WAV).
    """

    name: str
    filters: Sequence[str] = ()
    description: str = ""

    def filter_chain(self) -> str:
        return ",".join(self.filters)

    def apply(self, input_path: str, output_path: Optional[str] = None) -> str:
        if not ffmpeg_available():
            raise FFmpegError("ffmpeg is not on PATH")
        if output_path is None:
            fd, output_path = tempfile.mkstemp(prefix="soundscribe_", suffix=".wav")
            os.close(fd)

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            input_path,
            "-ac",
            "1",
            "-ar",
            "16000",
        ]
        chain = self.filter_chain()
        if chain:
            cmd += ["-af", chain]
        cmd += ["-f", "wav", output_path]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise FFmpegError(
                f"ffmpeg failed for config {self.name!r}: {result.stderr.strip()}"
            )
        return output_path


@contextlib.contextmanager
def cleaned_audio(config: PreprocessConfig, input_path: str):
    """Yield the path to a cleaned WAV and delete it on exit."""
    path = config.apply(input_path)
    try:
        yield path
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


# --- Candidate set ----------------------------------------------------------
#
# Curated rather than full-grid: each adds one well-understood transformation
# on top of the baseline (resample-only). The optimizer scores them all and
# picks the winner per file (or per segment for long inputs).

BASELINE = PreprocessConfig(
    name="baseline",
    filters=(),
    description="Resample to 16 kHz mono only.",
)

HIGHPASS = PreprocessConfig(
    name="highpass",
    filters=("highpass=f=80",),
    description="Remove sub-80 Hz rumble (HVAC, mic handling).",
)

HIGHPASS_LOWPASS = PreprocessConfig(
    name="bandpass_voice",
    filters=("highpass=f=80", "lowpass=f=8000"),
    description="Voice band: 80 Hz – 8 kHz.",
)

LOUDNORM = PreprocessConfig(
    name="loudnorm",
    filters=("loudnorm=I=-16:TP=-1.5:LRA=11",),
    description="EBU R128 loudness normalization to -16 LUFS.",
)

DYNAUDNORM = PreprocessConfig(
    name="dynaudnorm",
    filters=("dynaudnorm=f=150:g=15",),
    description="Per-frame dynamic normalization; rescues quiet recordings.",
)

DENOISE_LIGHT = PreprocessConfig(
    name="denoise_light",
    filters=("afftdn=nr=10",),
    description="Light FFT-based spectral noise reduction.",
)

DENOISE_HEAVY = PreprocessConfig(
    name="denoise_heavy",
    filters=("afftdn=nr=20",),
    description="Aggressive spectral noise reduction (may smear consonants).",
)

VOICE_CLEAN = PreprocessConfig(
    name="voice_clean",
    filters=("highpass=f=80", "lowpass=f=8000", "afftdn=nr=10", "loudnorm=I=-16:TP=-1.5:LRA=11"),
    description="Bandpass + light denoise + loudnorm. Good default for podcasts.",
)

PODCAST_RESCUE = PreprocessConfig(
    name="podcast_rescue",
    filters=("highpass=f=80", "afftdn=nr=20", "dynaudnorm=f=150:g=15"),
    description="Heavy denoise + dynamic normalization for rough field audio.",
)


# --- Recipes tuned for "running water + bumps/scratches, all vocal freqs" ---
#
# Stationary broadband noise (running water, HVAC, room tone) is the ideal
# target for FFT denoising with noise tracking (`afftdn ... tn=1`) — it
# adapts the noise estimate over time. anlmdn is a complementary option
# that handles correlated low-level hiss well. Transients (bumps, scratch,
# mic-handling clicks) are what adeclick/adeclip are for; afftdn alone
# tends to smear or pre-echo around them.
#
# "All vocal frequencies" means we avoid lopping off above 8 kHz: fricatives
# (/s/, /f/, /θ/) carry energy out to ~10 kHz and beyond, and aggressive
# lowpass costs Whisper consonant disambiguation.

VOICE_FULL_BAND = PreprocessConfig(
    name="voice_full_band",
    filters=("highpass=f=70", "lowpass=f=12000"),
    description="Wider vocal band: 70 Hz – 12 kHz. Preserves sibilance/fricatives.",
)

AFFTDN_TRACK_LIGHT = PreprocessConfig(
    name="afftdn_track_light",
    filters=("afftdn=nr=12:nf=-25:tn=1",),
    description="FFT denoise with adaptive noise tracking (light). For running water / room tone.",
)

AFFTDN_TRACK_HEAVY = PreprocessConfig(
    name="afftdn_track_heavy",
    filters=("afftdn=nr=25:nf=-30:tn=1",),
    description="FFT denoise with adaptive noise tracking (heavy). Strong broadband stationary noise.",
)

ANLMDN = PreprocessConfig(
    name="anlmdn",
    filters=("anlmdn=s=7:p=0.002:r=0.006",),
    description="Non-local means denoise; complementary to afftdn for correlated hiss.",
)

DECLICK = PreprocessConfig(
    name="declick",
    filters=("adeclick=w=55:o=2:a=2:t=2:n=1",),
    description="Repairs short transient clicks/scratches.",
)

DECLIP = PreprocessConfig(
    name="declip",
    filters=("adeclip",),
    description="Repairs hard clipped transients (loud bumps that flat-topped the waveform).",
)

WATER_AND_BUMPS = PreprocessConfig(
    name="water_and_bumps",
    filters=(
        "highpass=f=80",
        "adeclick=w=55:o=2:a=2:t=2:n=1",
        "afftdn=nr=18:nf=-25:tn=1",
        "dynaudnorm=f=150:g=15",
    ),
    description=(
        "Targeted: highpass + declick (bumps/scratches) + adaptive FFT denoise "
        "(running water) + dynaudnorm. Standard vocal band."
    ),
)

WATER_AND_BUMPS_FULL_BAND = PreprocessConfig(
    name="water_and_bumps_full_band",
    filters=(
        "highpass=f=70",
        "adeclick=w=55:o=2:a=2:t=2:n=1",
        "afftdn=nr=18:nf=-25:tn=1",
        "lowpass=f=12000",
        "dynaudnorm=f=150:g=15",
    ),
    description=(
        "Targeted with wider vocal band (70 Hz – 12 kHz). Best when sibilance "
        "matters for word boundaries."
    ),
)

WATER_AND_BUMPS_HEAVY = PreprocessConfig(
    name="water_and_bumps_heavy",
    filters=(
        "highpass=f=80",
        "adeclick=w=55:o=2:a=2:t=2:n=1",
        "afftdn=nr=28:nf=-30:tn=1",
        "anlmdn=s=5:p=0.002:r=0.006",
        "dynaudnorm=f=150:g=15",
    ),
    description="Same as water_and_bumps but stacks anlmdn for heavy stationary noise.",
)

TWO_PASS_DENOISE = PreprocessConfig(
    name="two_pass_denoise",
    filters=(
        "highpass=f=80",
        "afftdn=nr=15:nf=-25:tn=1",
        "afftdn=nr=10:nf=-25:tn=1",
        "dynaudnorm=f=150:g=15",
    ),
    description=(
        "Two gentle afftdn passes instead of one aggressive pass — often "
        "preserves consonants better than nr=25 single pass."
    ),
)


DEFAULT_CANDIDATES: List[PreprocessConfig] = [
    BASELINE,
    HIGHPASS,
    HIGHPASS_LOWPASS,
    VOICE_FULL_BAND,
    LOUDNORM,
    DYNAUDNORM,
    DENOISE_LIGHT,
    DENOISE_HEAVY,
    AFFTDN_TRACK_LIGHT,
    AFFTDN_TRACK_HEAVY,
    ANLMDN,
    DECLICK,
    DECLIP,
    VOICE_CLEAN,
    PODCAST_RESCUE,
    WATER_AND_BUMPS,
    WATER_AND_BUMPS_FULL_BAND,
    WATER_AND_BUMPS_HEAVY,
    TWO_PASS_DENOISE,
]


def candidates_by_name(names: Iterable[str]) -> List[PreprocessConfig]:
    table = {c.name: c for c in DEFAULT_CANDIDATES}
    missing = [n for n in names if n not in table]
    if missing:
        raise KeyError(f"Unknown preprocessing config(s): {missing}")
    return [table[n] for n in names]


# --- Recursive refinement primitives --------------------------------------
#
# After the base candidate search picks a winner, the optimizer can stack
# one of these refinement filters on top of the winning chain and re-score.
# The `token` is the ffmpeg filter name we look for in the chain to avoid
# applying the same filter twice (e.g. don't stack `adeclick` if the chain
# already contains `adeclick=...`).
#
# Order matters only for log readability — every filter is tried at each
# recursion depth and the best stacked result is chosen.

@dataclasses.dataclass(frozen=True)
class RefinementFilter:
    name: str
    token: str  # substring used to detect "already in chain"
    filter_string: str
    rationale: str


REFINEMENT_FILTERS: List[RefinementFilter] = [
    RefinementFilter(
        "declick", "adeclick",
        "adeclick=w=55:o=2:a=2:t=2:n=1",
        "Repair short transient clicks/scratches.",
    ),
    RefinementFilter(
        "declip", "adeclip",
        "adeclip",
        "Repair hard-clipped loud bumps.",
    ),
    RefinementFilter(
        "anlmdn", "anlmdn",
        "anlmdn=s=7:p=0.002:r=0.006",
        "Non-local-means denoise for correlated hiss.",
    ),
    RefinementFilter(
        "afftdn_track", "afftdn",
        "afftdn=nr=12:nf=-25:tn=1",
        "Adaptive FFT denoise for stationary broadband noise (e.g. running water).",
    ),
    RefinementFilter(
        "dynaudnorm", "dynaudnorm",
        "dynaudnorm=f=150:g=15",
        "Per-frame dynamic normalization; rescues quiet stretches.",
    ),
    RefinementFilter(
        "loudnorm", "loudnorm",
        "loudnorm=I=-16:TP=-1.5:LRA=11",
        "EBU R128 loudness normalization.",
    ),
]


def filter_already_present(config: PreprocessConfig, token: str) -> bool:
    return any(token in f for f in config.filters)


def stack_filter(base: PreprocessConfig, refinement: RefinementFilter) -> PreprocessConfig:
    """Return a new PreprocessConfig that appends `refinement` to `base`."""
    return PreprocessConfig(
        name=f"{base.name}+{refinement.name}",
        filters=tuple(base.filters) + (refinement.filter_string,),
        description=f"{base.description} | + {refinement.rationale}",
    )
