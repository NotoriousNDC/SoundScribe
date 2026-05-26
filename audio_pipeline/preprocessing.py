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


DEFAULT_CANDIDATES: List[PreprocessConfig] = [
    BASELINE,
    HIGHPASS,
    HIGHPASS_LOWPASS,
    LOUDNORM,
    DYNAUDNORM,
    DENOISE_LIGHT,
    DENOISE_HEAVY,
    VOICE_CLEAN,
    PODCAST_RESCUE,
]


def candidates_by_name(names: Iterable[str]) -> List[PreprocessConfig]:
    table = {c.name: c for c in DEFAULT_CANDIDATES}
    missing = [n for n in names if n not in table]
    if missing:
        raise KeyError(f"Unknown preprocessing config(s): {missing}")
    return [table[n] for n in names]
