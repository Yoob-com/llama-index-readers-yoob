"""Offline tests: the Yoob API is replaced by an in-process mock."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from llama_index.core import SimpleDirectoryReader
from llama_index.core.readers.base import BaseReader

from llama_index.readers.yoob import YoobAPIError, YoobAudioReader, YoobClient

TRANSCRIPT = {
    "text": "Hello there. How are you?",
    "language": "english",
    "duration": 2.5,
    "segments": [
        {
            "start": 0.0,
            "end": 1.0,
            "text": "Hello there.",
            "emotion": "happy",
            "tags": ["laughing"],
        },
        {"start": 1.2, "end": 2.5, "text": "How are you?"},
    ],
}


def _handler(seen: list[httpx.Request]):
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        assert request.headers["authorization"] == "Bearer test-key"
        assert request.url.path.endswith("/audio/transcriptions")
        return httpx.Response(200, json=TRANSCRIPT)

    return handle


@pytest.fixture
def seen() -> list[httpx.Request]:
    return []


@pytest.fixture
def client(seen: list[httpx.Request]) -> YoobClient:
    return YoobClient(
        api_key="test-key",
        transport=httpx.MockTransport(_handler(seen)),
        async_transport=httpx.MockTransport(_handler(seen)),
    )


@pytest.fixture
def wav(tmp_path: Path) -> Path:
    path = tmp_path / "clip.wav"
    path.write_bytes(b"RIFF....WAVEfmt ")
    return path


def test_is_a_reader() -> None:
    assert BaseReader in YoobAudioReader.__mro__


def test_text_mode(client: YoobClient, wav: Path, seen: list[httpx.Request]) -> None:
    docs = YoobAudioReader(language="en", vocabulary="Yoob", client=client).load_data(
        wav, extra_info={"call_id": "42"}
    )
    assert len(docs) == 1
    assert docs[0].text == TRANSCRIPT["text"]
    assert docs[0].metadata == {
        "file_path": str(wav),
        "model": "yoob-asr-pro-v1",
        "call_id": "42",
        "language": "english",
        "duration": 2.5,
    }
    body = seen[0].content
    assert b'name="model"\r\n\r\nyoob-asr-pro-v1' in body
    assert b'name="language"\r\n\r\nen' in body
    assert b'name="vocabulary"\r\n\r\nYoob' in body


def test_segments_mode(client: YoobClient, wav: Path) -> None:
    docs = YoobAudioReader(model="yoob-asr-turbo-v1", mode="segments", client=client).load_data(wav)
    assert [d.text for d in docs] == ["Hello there.", "How are you?"]
    assert docs[0].metadata["emotion"] == "happy"
    assert docs[0].metadata["tags"] == ["laughing"]
    assert docs[1].metadata["start"] == 1.2


async def test_async(client: YoobClient, wav: Path) -> None:
    docs = await YoobAudioReader(client=client).aload_data(wav)
    assert docs[0].text == TRANSCRIPT["text"]


def test_simple_directory_reader(client: YoobClient, wav: Path) -> None:
    reader = SimpleDirectoryReader(
        input_dir=str(wav.parent), file_extractor={".wav": YoobAudioReader(client=client)}
    )
    docs = reader.load_data()
    assert docs[0].text == TRANSCRIPT["text"]


def test_bad_mode() -> None:
    with pytest.raises(ValueError):
        YoobAudioReader(mode="words")  # type: ignore[arg-type]


def test_missing_key(monkeypatch: pytest.MonkeyPatch, wav: Path) -> None:
    monkeypatch.delenv("YOOB_API_KEY", raising=False)
    with pytest.raises(ValueError, match="YOOB_API_KEY"):
        YoobAudioReader().load_data(wav)


def test_api_error(wav: Path) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "Slow down", "code": "rate_limited"}})

    client = YoobClient(api_key="k", transport=httpx.MockTransport(handle))
    with pytest.raises(YoobAPIError) as info:
        YoobAudioReader(client=client).load_data(wav)
    assert info.value.status_code == 429 and info.value.code == "rate_limited"
