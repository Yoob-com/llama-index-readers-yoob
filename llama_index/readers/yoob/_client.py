"""Small HTTP client for the Yoob API (OpenAI-compatible audio endpoints)."""

from __future__ import annotations

import mimetypes
import os
from pathlib import Path
from typing import Any

import httpx

DEFAULT_BASE_URL = "https://tts-api.yoob.com/v1"
DEFAULT_TIMEOUT = 300.0

AudioInput = str | Path | bytes


class YoobAPIError(Exception):
    """An error answer from the Yoob API."""

    def __init__(self, message: str, *, status_code: int, code: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code


def resolve_api_key(api_key: str | None) -> str:
    key = api_key or os.environ.get("YOOB_API_KEY")
    if not key:
        raise ValueError(
            "No Yoob API key. Set YOOB_API_KEY or pass api_key (get a key at https://app.yoob.com)."
        )
    return key


def _raise_for_error(response: httpx.Response) -> None:
    if response.status_code < 400:
        return
    message = f"Yoob API error (HTTP {response.status_code})"
    code: str | None = None
    try:
        err = response.json().get("error") or {}
        if isinstance(err, dict):
            message = err.get("message") or message
            code = err.get("code")
    except ValueError:
        pass
    raise YoobAPIError(message, status_code=response.status_code, code=code)


def read_audio(audio: AudioInput) -> tuple[str, bytes, str]:
    """Return (filename, bytes, media type) for a path or raw bytes."""
    if isinstance(audio, (bytes, bytearray)):
        return "audio.wav", bytes(audio), "application/octet-stream"
    path = Path(audio)
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return path.name, path.read_bytes(), media_type


class YoobClient:
    """Calls ``/audio/transcriptions`` and ``/audio/speech``."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = resolve_api_key(api_key)
        self._base_url = (base_url or os.environ.get("YOOB_BASE_URL") or DEFAULT_BASE_URL).rstrip(
            "/"
        )
        self._timeout = timeout
        self._transport = transport
        self._async_transport = async_transport

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "User-Agent": "llama-index-readers-yoob",
        }

    @staticmethod
    def _transcription_form(
        model: str,
        language: str | None,
        vocabulary: str | None,
        emotion: bool | None,
    ) -> dict[str, str]:
        data = {"model": model, "response_format": "verbose_json"}
        if language:
            data["language"] = language
        if vocabulary:
            data["vocabulary"] = vocabulary
        if emotion is not None:
            data["emotion"] = "true" if emotion else "false"
        return data

    def transcribe(
        self,
        audio: AudioInput,
        *,
        model: str,
        language: str | None = None,
        vocabulary: str | None = None,
        emotion: bool | None = None,
    ) -> dict[str, Any]:
        name, content, media_type = read_audio(audio)
        with httpx.Client(timeout=self._timeout, transport=self._transport) as http:
            response = http.post(
                f"{self._base_url}/audio/transcriptions",
                headers=self._headers,
                data=self._transcription_form(model, language, vocabulary, emotion),
                files={"file": (name, content, media_type)},
            )
        _raise_for_error(response)
        result: dict[str, Any] = response.json()
        return result

    async def atranscribe(
        self,
        audio: AudioInput,
        *,
        model: str,
        language: str | None = None,
        vocabulary: str | None = None,
        emotion: bool | None = None,
    ) -> dict[str, Any]:
        name, content, media_type = read_audio(audio)
        async with httpx.AsyncClient(
            timeout=self._timeout, transport=self._async_transport
        ) as http:
            response = await http.post(
                f"{self._base_url}/audio/transcriptions",
                headers=self._headers,
                data=self._transcription_form(model, language, vocabulary, emotion),
                files={"file": (name, content, media_type)},
            )
        _raise_for_error(response)
        result: dict[str, Any] = response.json()
        return result

    @staticmethod
    def _speech_body(
        text: str,
        model: str,
        voice: str,
        response_format: str,
        instructions: str | None,
        speed: float | None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "voice": voice,
            "input": text,
            "response_format": response_format,
        }
        if instructions:
            body["instructions"] = instructions
        if speed is not None:
            body["speed"] = speed
        return body

    def speak(
        self,
        text: str,
        *,
        model: str,
        voice: str,
        response_format: str = "mp3",
        instructions: str | None = None,
        speed: float | None = None,
    ) -> bytes:
        with httpx.Client(timeout=self._timeout, transport=self._transport) as http:
            response = http.post(
                f"{self._base_url}/audio/speech",
                headers=self._headers,
                json=self._speech_body(text, model, voice, response_format, instructions, speed),
            )
        _raise_for_error(response)
        return response.content

    async def aspeak(
        self,
        text: str,
        *,
        model: str,
        voice: str,
        response_format: str = "mp3",
        instructions: str | None = None,
        speed: float | None = None,
    ) -> bytes:
        async with httpx.AsyncClient(
            timeout=self._timeout, transport=self._async_transport
        ) as http:
            response = await http.post(
                f"{self._base_url}/audio/speech",
                headers=self._headers,
                json=self._speech_body(text, model, voice, response_format, instructions, speed),
            )
        _raise_for_error(response)
        return response.content
