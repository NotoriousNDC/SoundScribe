"""Split long audio files into overlapping chunks via ffmpeg.

We use ffprobe to read duration, then -ss/-t slicing to write WAV chunks.
A small overlap on each side avoids cutting words at boundaries; the
optimizer trims overlaps when stitching transcripts.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import tempfile
from typing import List, Optional

from .preprocessing import FFmpegError


@dataclasses.dataclass
class Chunk:
    index: int
    path: str
    start: float
    end: float
    overlap_before: float
    overlap_after: float


def ffprobe_available() -> bool:
    return shutil.which("ffprobe") is not None


def probe_duration(path: str) -> float:
    if not ffprobe_available():
        raise FFmpegError("ffprobe is not on PATH")
    result = subprocess.run(
        [
            "ffprobe",
            "-hide_banner",
            "-loglevel",
            "error",
            "-print_format",
            "json",
            "-show_format",
            path,
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise FFmpegError(f"ffprobe failed: {result.stderr.strip()}")
    data = json.loads(result.stdout or "{}")
    duration = data.get("format", {}).get("duration")
    if duration is None:
        raise FFmpegError("ffprobe did not return a duration")
    return float(duration)


def split_audio(
    input_path: str,
    *,
    chunk_seconds: float = 300.0,
    overlap_seconds: float = 2.0,
    output_dir: Optional[str] = None,
) -> List[Chunk]:
    """Split `input_path` into overlapping WAV chunks.

    Returns an empty list if the file is shorter than `chunk_seconds`; the
    caller should treat the file as a single chunk in that case.
    """
    duration = probe_duration(input_path)
    if duration <= chunk_seconds:
        return []

    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="soundscribe_chunks_")

    chunks: List[Chunk] = []
    start = 0.0
    idx = 0
    while start < duration:
        end = min(start + chunk_seconds, duration)
        slice_start = max(0.0, start - overlap_seconds)
        slice_end = min(duration, end + overlap_seconds)
        overlap_before = start - slice_start
        overlap_after = slice_end - end

        out_path = os.path.join(output_dir, f"chunk_{idx:04d}.wav")
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{slice_start:.3f}",
            "-to",
            f"{slice_end:.3f}",
            "-i",
            input_path,
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            out_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise FFmpegError(f"ffmpeg slice failed: {result.stderr.strip()}")

        chunks.append(
            Chunk(
                index=idx,
                path=out_path,
                start=start,
                end=end,
                overlap_before=overlap_before,
                overlap_after=overlap_after,
            )
        )
        start = end
        idx += 1

    return chunks


def cleanup_chunks(chunks: List[Chunk]) -> None:
    dirs = set()
    for c in chunks:
        try:
            os.remove(c.path)
        except OSError:
            pass
        dirs.add(os.path.dirname(c.path))
    for d in dirs:
        try:
            os.rmdir(d)
        except OSError:
            pass
