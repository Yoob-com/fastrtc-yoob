"""Offline tests: the Yoob API is replaced by an in-process mock."""

from __future__ import annotations

import io
import json
import wave

import httpx
import numpy as np
import pytest

from fastrtc_yoob import YoobAPIError, YoobSTTModel, YoobTTSModel, YoobTTSOptions

PCM = (np.sin(np.arange(4800) / 10) * 8000).astype(np.int16).tobytes()  # 0.1 s at 48 kHz


def handler(seen: list[httpx.Request]):
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        assert request.headers["authorization"] == "Bearer test-key"
        if request.url.path.endswith("/audio/transcriptions"):
            return httpx.Response(200, json={"text": " Hello there. "})
        return httpx.Response(
            200, content=PCM[:-1] + PCM[-1:], headers={"X-Yoob-Sample-Rate": "48000"}
        )

    return handle


def test_stt_sends_wav_and_options() -> None:
    seen: list[httpx.Request] = []
    model = YoobSTTModel(
        "yoob-asr-pro-v1",
        language="en",
        vocabulary="Yoob",
        api_key="test-key",
        transport=httpx.MockTransport(handler(seen)),
    )
    audio = (24000, np.zeros((1, 24000), dtype=np.float32))
    assert model.stt(audio) == "Hello there."
    body = seen[0].content
    assert b'name="model"\r\n\r\nyoob-asr-pro-v1' in body
    assert b'name="language"\r\n\r\nen' in body
    wav_start = body.index(b"RIFF")
    with wave.open(io.BytesIO(body[wav_start:]), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (24000, 1, 2)
        assert w.getnframes() == 24000


def test_stt_empty_audio_skips_the_call() -> None:
    seen: list[httpx.Request] = []
    model = YoobSTTModel(api_key="test-key", transport=httpx.MockTransport(handler(seen)))
    assert model.stt((16000, np.zeros(0, dtype=np.int16))) == ""
    assert not seen


def test_tts_returns_48k_int16() -> None:
    seen: list[httpx.Request] = []
    model = YoobTTSModel(api_key="test-key", transport=httpx.MockTransport(handler(seen)))
    rate, audio = model.tts("[laughing] Hi!", YoobTTSOptions(voice="w7", instructions="warm"))
    assert rate == 48000 and audio.dtype == np.int16 and audio.size == 4800
    assert json.loads(seen[0].content) == {
        "model": "yoob-tts-1",
        "voice": "w7",
        "input": "[laughing] Hi!",
        "response_format": "pcm",
        "quality": "fast",
        "instructions": "warm",
    }


def test_stream_tts_sync_chunks_add_up() -> None:
    model = YoobTTSModel(api_key="test-key", transport=httpx.MockTransport(handler([])))
    chunks = list(model.stream_tts_sync("Hello"))
    assert all(r == 48000 for r, _ in chunks)
    assert sum(a.size for _, a in chunks) == 4800


async def test_stream_tts_async() -> None:
    model = YoobTTSModel(api_key="test-key", async_transport=httpx.MockTransport(handler([])))
    total = 0
    async for rate, audio in model.stream_tts("Hello"):
        assert rate == 48000
        total += audio.size
    assert total == 4800


def test_errors_and_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401, json={"error": {"message": "Invalid API key", "code": "invalid_api_key"}}
        )

    model = YoobTTSModel(api_key="bad", transport=httpx.MockTransport(deny))
    with pytest.raises(YoobAPIError) as info:
        model.tts("hi")
    assert info.value.status_code == 401 and info.value.code == "invalid_api_key"
    with pytest.raises(YoobAPIError):
        list(model.stream_tts_sync("hi"))
    monkeypatch.delenv("YOOB_API_KEY", raising=False)
    with pytest.raises(ValueError, match="YOOB_API_KEY"):
        YoobSTTModel()
