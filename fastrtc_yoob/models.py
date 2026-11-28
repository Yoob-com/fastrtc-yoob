"""FastRTC-compatible models backed by the Yoob API.

``YoobSTTModel`` follows FastRTC's ``STTModel`` protocol (``stt``), and ``YoobTTSModel``
follows ``TTSModel`` (``tts``, ``stream_tts``, ``stream_tts_sync``).
"""

from __future__ import annotations

import io
import os
import wave
from collections.abc import AsyncGenerator, Generator
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np
from numpy.typing import NDArray

DEFAULT_BASE_URL = "https://tts-api.yoob.com/v1"
TTS_SAMPLE_RATE = 48000
_CHUNK_BYTES = 9600  # 100 ms of 48 kHz 16-bit mono

Audio = tuple[int, NDArray[np.int16] | NDArray[np.float32]]


class YoobAPIError(Exception):
    """An error answer from the Yoob API."""

    def __init__(self, message: str, *, status_code: int, code: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code


def _api_key(api_key: str | None) -> str:
    key = api_key or os.environ.get("YOOB_API_KEY")
    if not key:
        raise ValueError(
            "No Yoob API key. Set YOOB_API_KEY or pass api_key (keys at https://app.yoob.com)."
        )
    return key


def _error(response: httpx.Response) -> YoobAPIError:
    message, code = f"Yoob API error (HTTP {response.status_code})", None
    try:
        err = response.json().get("error") or {}
        message, code = err.get("message") or message, err.get("code")
    except Exception:
        pass
    return YoobAPIError(message, status_code=response.status_code, code=code)


def _to_int16(audio: NDArray[Any]) -> NDArray[np.int16]:
    if audio.ndim > 1:
        # FastRTC hands audio as (channels, samples) or (samples,); mix down to mono
        audio = audio.mean(axis=0) if audio.shape[0] < audio.shape[-1] else audio.mean(axis=1)
    if np.issubdtype(audio.dtype, np.floating):
        return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    return audio.astype(np.int16)


def _wav_bytes(sample_rate: int, audio: NDArray[Any]) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(_to_int16(audio).tobytes())
    return buf.getvalue()


class _Base:
    def __init__(
        self,
        api_key: str | None,
        base_url: str | None,
        timeout: float,
        transport: httpx.BaseTransport | None,
        async_transport: httpx.AsyncBaseTransport | None,
    ) -> None:
        self._key = _api_key(api_key)
        self._base = (base_url or os.environ.get("YOOB_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self._timeout = timeout
        self._transport = transport
        self._async_transport = async_transport

    @property
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._key}", "User-Agent": "fastrtc-yoob"}


class YoobSTTModel(_Base):
    """Yoob speech-to-text for FastRTC.

    Args:
        model: ``yoob-asr-turbo-v1`` (fastest, default) or ``yoob-asr-pro-v1`` (most accurate).
        language: Spoken language as a code (``en``), a regional tag or an English name.
            Detected when left out.
        vocabulary: Words and names to favour, comma separated.
    """

    def __init__(
        self,
        model: str = "yoob-asr-turbo-v1",
        language: str | None = None,
        vocabulary: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(api_key, base_url, timeout, transport, None)
        self.model = model
        self.language = language
        self.vocabulary = vocabulary
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def stt(self, audio: Audio) -> str:
        sample_rate, samples = audio
        if samples.size == 0:
            return ""
        data = {"model": self.model, "response_format": "verbose_json"}
        if self.language:
            data["language"] = self.language
        if self.vocabulary:
            data["vocabulary"] = self.vocabulary
        response = self._client.post(
            f"{self._base}/audio/transcriptions",
            headers=self._headers,
            data=data,
            files={"file": ("audio.wav", _wav_bytes(sample_rate, samples), "audio/wav")},
        )
        if response.status_code >= 400:
            raise _error(response)
        return str(response.json().get("text", "")).strip()


@dataclass
class YoobTTSOptions:
    """Per-call options for ``YoobTTSModel``."""

    voice: str | None = None
    instructions: str | None = None
    speed: float | None = None
    quality: str | None = None


class YoobTTSModel(_Base):
    """Yoob expressive text-to-speech for FastRTC (48 kHz mono int16).

    Inline tags such as ``[laughing]``, ``[sigh]`` or ``[whisper] ... [/whisper]`` are
    performed, not read out.

    Args:
        voice: A voice id from ``GET https://tts-api.yoob.com/v1/voices``, including cloned voices.
        quality: ``fast`` (quicker first sound, default) or ``best``.
    """

    def __init__(
        self,
        voice: str = "w1243",
        quality: str = "fast",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(api_key, base_url, timeout, transport, async_transport)
        self.voice = voice
        self.quality = quality

    def _body(self, text: str, options: YoobTTSOptions | None) -> dict[str, Any]:
        o = options or YoobTTSOptions()
        body: dict[str, Any] = {
            "model": "yoob-tts-1",
            "voice": o.voice or self.voice,
            "input": text,
            "response_format": "pcm",
            "quality": o.quality or self.quality,
        }
        if o.instructions:
            body["instructions"] = o.instructions
        if o.speed is not None:
            body["speed"] = o.speed
        return body

    @staticmethod
    def _rate(response: httpx.Response) -> int:
        return int(response.headers.get("x-yoob-sample-rate") or TTS_SAMPLE_RATE)

    def tts(self, text: str, options: YoobTTSOptions | None = None) -> Audio:
        with httpx.Client(timeout=self._timeout, transport=self._transport) as http:
            response = http.post(
                f"{self._base}/audio/speech", headers=self._headers, json=self._body(text, options)
            )
        if response.status_code >= 400:
            raise _error(response)
        pcm = response.content
        return self._rate(response), np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype=np.int16)

    def stream_tts_sync(
        self, text: str, options: YoobTTSOptions | None = None
    ) -> Generator[Audio, None, None]:
        with httpx.Client(timeout=self._timeout, transport=self._transport) as http:
            with http.stream(
                "POST",
                f"{self._base}/audio/speech",
                headers=self._headers,
                json=self._body(text, options),
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    raise _error(response)
                rate, rest = self._rate(response), b""
                for chunk in response.iter_bytes(_CHUNK_BYTES):
                    rest += chunk
                    usable = len(rest) // 2 * 2
                    if usable:
                        yield rate, np.frombuffer(rest[:usable], dtype=np.int16)
                        rest = rest[usable:]

    async def stream_tts(
        self, text: str, options: YoobTTSOptions | None = None
    ) -> AsyncGenerator[Audio, None]:
        async with httpx.AsyncClient(
            timeout=self._timeout, transport=self._async_transport
        ) as http:
            async with http.stream(
                "POST",
                f"{self._base}/audio/speech",
                headers=self._headers,
                json=self._body(text, options),
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    raise _error(response)
                rate, rest = self._rate(response), b""
                async for chunk in response.aiter_bytes(_CHUNK_BYTES):
                    rest += chunk
                    usable = len(rest) // 2 * 2
                    if usable:
                        yield rate, np.frombuffer(rest[:usable], dtype=np.int16)
                        rest = rest[usable:]


def get_stt_model(model: str = "yoob-asr-turbo-v1", **kwargs: Any) -> YoobSTTModel:
    """Same shape as ``fastrtc.get_stt_model``."""
    return YoobSTTModel(model=model, **kwargs)


def get_tts_model(voice: str = "w1243", **kwargs: Any) -> YoobTTSModel:
    """Same shape as ``fastrtc.get_tts_model``."""
    return YoobTTSModel(voice=voice, **kwargs)
