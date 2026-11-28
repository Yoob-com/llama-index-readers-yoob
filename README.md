# LlamaIndex Readers Integration: Yoob

Transcribe audio files into LlamaIndex documents with [Yoob](https://yoob.com) speech-to-text.

- `yoob-asr-pro-v1` (most accurate, the default) or `yoob-asr-turbo-v1` (fastest).
- One document per file, or one per segment with start/end seconds, emotion and sound tags (such as laughter) in the metadata.

## Install

```bash
pip install llama-index-readers-yoob
```

Set `YOOB_API_KEY` (get a key at [app.yoob.com](https://app.yoob.com)), or pass `api_key=`.

## Usage

```python
from llama_index.readers.yoob import YoobAudioReader

reader = YoobAudioReader(model="yoob-asr-pro-v1", language="en")
documents = reader.load_data("meeting.mp3")

# One document per segment
segments = YoobAudioReader(mode="segments").load_data("meeting.mp3")
```

As a file extractor for a folder of recordings:

```python
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.readers.yoob import YoobAudioReader

reader = YoobAudioReader(language="en")
documents = SimpleDirectoryReader(
    "calls/", file_extractor={".mp3": reader, ".wav": reader, ".m4a": reader}
).load_data()
index = VectorStoreIndex.from_documents(documents)
```

Options: `language` (a code such as `de`, a regional tag such as `de-DE`, or an English name; detected when left out), `vocabulary` (words and names to favour, comma separated), `emotion` (on by default), `mode` (`"text"` or `"segments"`), `base_url` (default `https://tts-api.yoob.com/v1`). `aload_data()` is the async version.

## Tests

```bash
uv sync
uv run pytest tests/test_offline.py          # offline, no key needed
YOOB_API_KEY=... uv run pytest tests/test_live.py
```

## License

MIT
