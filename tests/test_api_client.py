from audio_pipeline.api_client import (
    TranscriptionResult,
    TranscriptSegment,
    WhisperClient,
)


class _StubAudio:
    def __init__(self, response):
        self.transcriptions = self
        self._response = response
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = {k: v for k, v in kwargs.items() if k != "file"}
        # Consume the file handle the same way the real SDK would.
        kwargs["file"].read()
        return self._response


class _StubClient:
    def __init__(self, response):
        self.audio = _StubAudio(response)


def test_from_api_accepts_dict_response():
    response = {
        "text": "hello",
        "language": "en",
        "duration": 1.5,
        "segments": [
            {"start": 0.0, "end": 1.0, "text": "hello",
             "avg_logprob": -0.2, "no_speech_prob": 0.05, "compression_ratio": 1.4},
        ],
    }
    parsed = TranscriptionResult.from_api(response)
    assert parsed.text == "hello"
    assert parsed.language == "en"
    assert len(parsed.segments) == 1
    assert parsed.segments[0].avg_logprob == -0.2


def test_from_api_tolerates_missing_optional_fields():
    parsed = TranscriptionResult.from_api({"text": "hi"})
    assert parsed.text == "hi"
    assert parsed.language is None
    assert parsed.segments == []


def test_from_api_accepts_object_response():
    class _Seg:
        start = 0.0; end = 1.0; text = "hi"
        avg_logprob = -0.1; no_speech_prob = 0.0; compression_ratio = 1.2

    class _Resp:
        text = "hi"; language = "en"; duration = 1.0
        segments = [_Seg()]

    parsed = TranscriptionResult.from_api(_Resp())
    assert parsed.text == "hi"
    assert parsed.segments[0].avg_logprob == -0.1


def test_transcribe_passes_language_and_reads_file(tmp_path):
    audio = tmp_path / "in.wav"
    audio.write_bytes(b"RIFF....fake")
    response = {"text": "ok", "language": "en", "segments": []}
    stub = _StubClient(response)
    client = WhisperClient(client=stub)
    result = client.transcribe(str(audio), language="en", prompt="domain words")
    assert result.text == "ok"
    assert stub.audio.last_kwargs["model"] == "whisper-1"
    assert stub.audio.last_kwargs["response_format"] == "verbose_json"
    assert stub.audio.last_kwargs["language"] == "en"
    assert stub.audio.last_kwargs["prompt"] == "domain words"
    assert stub.audio.last_kwargs["temperature"] == 0.0
