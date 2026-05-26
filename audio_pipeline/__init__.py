"""Iterative audio cleaning + OpenAI Whisper transcription pipeline.

Public surface:
    clean_and_transcribe(path, client=None, **kwargs) -> TranscriptionResult
    DEFAULT_CANDIDATES
    PreprocessConfig
    TranscriptionResult
"""

from .preprocessing import PreprocessConfig, DEFAULT_CANDIDATES
from .api_client import WhisperClient, TranscriptionResult, TranscriptSegment
from .optimizer import clean_and_transcribe, OptimizationResult

__all__ = [
    "PreprocessConfig",
    "DEFAULT_CANDIDATES",
    "WhisperClient",
    "TranscriptionResult",
    "TranscriptSegment",
    "clean_and_transcribe",
    "OptimizationResult",
]
