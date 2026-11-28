# fastrtc-yoob

[Yoob](https://yoob.com) speech-to-text and expressive text-to-speech for [FastRTC](https://fastrtc.org), with the same interface as FastRTC's built-in models.

- `YoobSTTModel`: `yoob-asr-turbo-v1` (fastest, default) or `yoob-asr-pro-v1` (most accurate).
- `YoobTTSModel`: 48 kHz speech with `tts`, `stream_tts` and `stream_tts_sync`. Inline tags such as `[laughing]`, `[sigh]` or `[whisper] ... [/whisper]` are performed, not read out. Works with your cloned voices.

## Install

```bash
pip install fastrtc-yoob
```

Set `YOOB_API_KEY` (get a key at [app.yoob.com](https://app.yoob.com)), or pass `api_key=`.

## Usage

```python
from fastrtc import ReplyOnPause, Stream
from fastrtc_yoob import get_stt_model, get_tts_model

stt = get_stt_model("yoob-asr-turbo-v1", language="en")
tts = get_tts_model(voice="w1243")


def echo(audio):
    text = stt.stt(audio)
    yield from tts.stream_tts_sync(f"You said: {text}")


Stream(ReplyOnPause(echo), modality="audio", mode="send-receive").ui.launch()
```

Per-call voice options:

```python
from fastrtc_yoob import YoobTTSOptions

tts.tts("[sigh] Long day.", YoobTTSOptions(voice="w1243", instructions="tired, quiet", speed=0.95))
```

Voices: `GET https://tts-api.yoob.com/v1/voices`, including your cloned voices.

## Tests

```bash
uv sync
uv run pytest tests/test_offline.py        # offline, no key needed
YOOB_API_KEY=... uv run pytest tests/test_live.py
```

## License

MIT
