"""Live tests against the Yoob API. Skipped unless YOOB_API_KEY is set."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from llama_index.readers.yoob import YoobAudioReader, YoobClient

pytestmark = pytest.mark.skipif(not os.environ.get("YOOB_API_KEY"), reason="YOOB_API_KEY not set")


@pytest.fixture(scope="module")
def spoken(tmp_path_factory: pytest.TempPathFactory) -> Path:
    audio = YoobClient().speak(
        "The quick brown fox jumps over the lazy dog.",
        model="yoob-tts-1",
        voice="w1243",
        response_format="wav",
    )
    path = tmp_path_factory.mktemp("yoob") / "fox.wav"
    path.write_bytes(audio)
    return path


@pytest.mark.parametrize("model", ["yoob-asr-turbo-v1", "yoob-asr-pro-v1"])
def test_round_trip(spoken: Path, model: str) -> None:
    docs = YoobAudioReader(model=model, language="en").load_data(spoken)
    words = {w.strip(".,!?").lower() for w in docs[0].text.split()}
    assert {"quick", "brown", "fox", "lazy", "dog"} <= words


def test_segments(spoken: Path) -> None:
    docs = YoobAudioReader(language="en", mode="segments").load_data(spoken)
    assert docs and all("start" in d.metadata for d in docs)
