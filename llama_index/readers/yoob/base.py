"""Yoob audio reader: transcribe audio files into LlamaIndex documents."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document

from llama_index.readers.yoob._client import YoobClient


class YoobAudioReader(BaseReader):
    """Transcribe audio files with Yoob speech-to-text.

    Works on its own or as a ``file_extractor`` for ``SimpleDirectoryReader``.

    Args:
        model: ``yoob-asr-pro-v1`` (most accurate, default) or ``yoob-asr-turbo-v1`` (fastest).
        language: Spoken language as a code (``de``), a regional tag (``de-DE``) or an
            English name. Detected when left out.
        vocabulary: Words and names to favour, comma separated.
        emotion: Return emotion, sound and speaker tags per segment (API default: on).
        mode: ``"text"`` for one document per file, ``"segments"`` for one per segment
            with ``start``/``end`` seconds, ``emotion`` and ``tags`` in the metadata.
        api_key: Yoob API key. Defaults to ``YOOB_API_KEY``.
        base_url: API base URL. Defaults to ``https://tts-api.yoob.com/v1``.

    Example:
        .. code-block:: python

            from llama_index.readers.yoob import YoobAudioReader

            docs = YoobAudioReader(language="en").load_data("meeting.mp3")
    """

    def __init__(
        self,
        *,
        model: str = "yoob-asr-pro-v1",
        language: str | None = None,
        vocabulary: str | None = None,
        emotion: bool | None = None,
        mode: Literal["text", "segments"] = "text",
        api_key: str | None = None,
        base_url: str | None = None,
        client: YoobClient | None = None,
    ) -> None:
        if mode not in ("text", "segments"):
            raise ValueError("mode must be 'text' or 'segments'")
        self.model = model
        self.language = language
        self.vocabulary = vocabulary
        self.emotion = emotion
        self.mode = mode
        self._api_key = api_key
        self._base_url = base_url
        self._client = client

    @property
    def client(self) -> YoobClient:
        if self._client is None:
            self._client = YoobClient(api_key=self._api_key, base_url=self._base_url)
        return self._client

    def _kwargs(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "language": self.language,
            "vocabulary": self.vocabulary,
            "emotion": self.emotion,
        }

    def _to_documents(
        self, file: str, result: dict[str, Any], extra_info: dict[str, Any] | None
    ) -> list[Document]:
        base: dict[str, Any] = {"file_path": file, "model": self.model, **(extra_info or {})}
        if result.get("language"):
            base["language"] = result["language"]
        if result.get("duration") is not None:
            base["duration"] = result["duration"]

        if self.mode == "text":
            return [Document(text=result.get("text", ""), metadata=base)]

        docs = []
        for seg in result.get("segments") or []:
            meta = dict(base, start=seg.get("start"), end=seg.get("end"))
            if seg.get("emotion"):
                meta["emotion"] = seg["emotion"]
            if seg.get("tags"):
                meta["tags"] = list(seg["tags"])
            docs.append(Document(text=seg.get("text", ""), metadata=meta))
        return docs

    def load_data(
        self, file: str | Path, extra_info: dict[str, Any] | None = None, **kwargs: Any
    ) -> list[Document]:
        """Transcribe one audio file."""
        result = self.client.transcribe(str(file), **self._kwargs())
        return self._to_documents(str(file), result, extra_info)

    async def aload_data(
        self, file: str | Path, extra_info: dict[str, Any] | None = None, **kwargs: Any
    ) -> list[Document]:
        """Transcribe one audio file (async)."""
        result = await self.client.atranscribe(str(file), **self._kwargs())
        return self._to_documents(str(file), result, extra_info)
