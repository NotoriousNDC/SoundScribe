"""Thin wrapper around OpenAI's Whisper transcription endpoint.

We always request `response_format="verbose_json"` so we get per-segment
`avg_logprob`, `no_speech_prob`, and `compression_ratio` — the signals the
optimizer uses to score a preprocessing config.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Any, List, Optional, Protocol


class _OpenAIClientProtocol(Protocol):
    audio: Any


@dataclasses.dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float

    @classmethod
    def from_api(cls, raw: Any) -> "TranscriptSegment":
        # Accept either dicts (older SDKs / mocks) or pydantic models.
        get = raw.get if isinstance(raw, dict) else lambda k, default=None: getattr(raw, k, default)
        return cls(
            start=float(get("start", 0.0) or 0.0),
            end=float(get("end", 0.0) or 0.0),
            text=str(get("text", "") or ""),
            avg_logprob=float(get("avg_logprob", 0.0) or 0.0),
            no_speech_prob=float(get("no_speech_prob", 0.0) or 0.0),
            compression_ratio=float(get("compression_ratio", 1.0) or 1.0),
        )


@dataclasses.dataclass
class TranscriptionResult:
    text: str
    language: Optional[str]
    duration: Optional[float]
    segments: List[TranscriptSegment]

    @classmethod
    def from_api(cls, raw: Any) -> "TranscriptionResult":
        get = raw.get if isinstance(raw, dict) else lambda k, default=None: getattr(raw, k, default)
        raw_segments = get("segments") or []
        return cls(
            text=str(get("text", "") or ""),
            language=get("language"),
            duration=get("duration"),
            segments=[TranscriptSegment.from_api(s) for s in raw_segments],
        )


class WhisperClient:
    """Calls openai.audio.transcriptions.create with sensible defaults.

    The `client` argument is the result of `openai.OpenAI(...)`. We accept it
    as a parameter (rather than constructing it inside the module) so tests
    can pass a stub and so the caller controls API-key resolution.
    """

    def __init__(
        self,
        client: Optional[_OpenAIClientProtocol] = None,
        model: str = "whisper-1",
        response_format: str = "verbose_json",
    ):
        if client is None:
            client = self._build_default_client()
        self._client = client
        self._model = model
        self._response_format = response_format

    @staticmethod
    def _build_default_client() -> _OpenAIClientProtocol:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - depends on env
            raise RuntimeError(
                "openai SDK is not installed. `pip install openai`."
            ) from exc
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY env var is not set.")
        return OpenAI(api_key=api_key)

    def transcribe(
        self,
        file_path: str,
        *,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        temperature: float = 0.0,
    ) -> TranscriptionResult:
        kwargs = {
            "model": self._model,
            "response_format": self._response_format,
            "temperature": temperature,
        }
        if language:
            kwargs["language"] = language
        if prompt:
            kwargs["prompt"] = prompt

        with open(file_path, "rb") as fh:
            kwargs["file"] = fh
            raw = self._client.audio.transcriptions.create(**kwargs)
        return TranscriptionResult.from_api(raw)
