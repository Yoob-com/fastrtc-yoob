"""Live round trip against the Yoob API. Skipped unless YOOB_API_KEY is set."""

import os

import pytest

from fastrtc_yoob import YoobSTTModel, YoobTTSModel

pytestmark = pytest.mark.skipif(not os.environ.get("YOOB_API_KEY"), reason="YOOB_API_KEY not set")


@pytest.mark.parametrize("model", ["yoob-asr-turbo-v1", "yoob-asr-pro-v1"])
def test_round_trip(model: str) -> None:
    audio = YoobTTSModel().tts("The quick brown fox jumps over the lazy dog.")
    text = YoobSTTModel(model, language="en").stt(audio).lower()
    assert "fox" in text and "dog" in text
