"""Single Groq client shared by chat, vision, speech-to-text and text-to-speech."""

from __future__ import annotations

import base64
import logging
import re
import threading
from typing import Iterator

from groq import Groq

import config

log = logging.getLogger("vroom.llm")

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class LLMError(RuntimeError):
    """Raised when Groq cannot produce a response."""


class GroqLLM:
    """Thin, thread-safe wrapper around the Groq SDK with sane per-model defaults."""

    def __init__(self, api_key: str = config.GROQ_API_KEY) -> None:
        self.api_key = api_key
        self._client: Groq | None = None
        self._lock = threading.Lock()

    # ── client ────────────────────────────────────────────────────────────
    @property
    def available(self) -> bool:
        return bool(self.api_key)

    @property
    def client(self) -> Groq:
        if not self.api_key:
            raise LLMError("No Groq API key configured in config.py.")
        if self._client is None:
            with self._lock:
                if self._client is None:
                    self._client = Groq(
                        api_key=self.api_key,
                        timeout=config.GROQ_TIMEOUT_SECONDS,
                        max_retries=config.GROQ_MAX_RETRIES,
                    )
        return self._client

    def ping(self) -> bool:
        try:
            self.client.models.list()
            return True
        except Exception as exc:  # noqa: BLE001 - health check only
            log.warning("Groq ping failed: %s", exc)
            return False

    # ── chat ──────────────────────────────────────────────────────────────
    @staticmethod
    def _model_kwargs(model: str) -> dict:
        if "gpt-oss" in model:
            return {"reasoning_effort": "low"}
        if "qwen3" in model:
            return {"reasoning_effort": "none"}
        return {}

    @staticmethod
    def clean(text: str | None) -> str:
        return _THINK_RE.sub("", text or "").strip()

    def chat(
        self,
        messages: list[dict],
        model: str = config.FAST_MODEL,
        temperature: float = 0.6,
        max_tokens: int = 1024,
    ) -> str:
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_completion_tokens=max_tokens,
                **self._model_kwargs(model),
            )
        except Exception as exc:
            log.error("Chat request failed (%s): %s", model, exc)
            raise LLMError(str(exc)) from exc
        return self.clean(response.choices[0].message.content)

    def stream_chat(
        self,
        messages: list[dict],
        model: str = config.FAST_MODEL,
        temperature: float = 0.6,
        max_tokens: int = 1024,
    ) -> Iterator[str]:
        """Yield text chunks as they arrive (lower time-to-first-word)."""
        try:
            stream = self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_completion_tokens=max_tokens,
                stream=True,
                **self._model_kwargs(model),
            )
            in_think = False
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content or ""
                # Drop any <think> blocks a reasoning model might stream.
                if "<think>" in delta:
                    in_think = True
                if in_think:
                    if "</think>" in delta:
                        in_think = False
                        delta = delta.split("</think>", 1)[1]
                    else:
                        continue
                if delta:
                    yield delta
        except Exception as exc:
            log.error("Streaming chat failed (%s): %s", model, exc)
            raise LLMError(str(exc)) from exc

    # ── vision ────────────────────────────────────────────────────────────
    def vision(self, prompt: str, image_png: bytes, model: str = config.VISION_MODEL) -> str:
        data_url = "data:image/jpeg;base64," + base64.b64encode(image_png).decode("ascii")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ]
        return self.chat(messages, model=model, temperature=0.2, max_tokens=700)

    # ── audio ─────────────────────────────────────────────────────────────
    def transcribe(self, wav_bytes: bytes, language: str = config.STT_LANGUAGE) -> str:
        try:
            result = self.client.audio.transcriptions.create(
                model=config.STT_MODEL,
                file=("speech.wav", wav_bytes),
                language=language,
                temperature=0.0,
                # Vocabulary hint: helps Whisper hear the wake/exit words and app names.
                prompt="V-ROOM voice assistant. Commands: room, shambles, open YouTube, ChatGPT, search.",
            )
        except Exception as exc:
            raise LLMError(str(exc)) from exc
        return (result.text or "").strip()

    def synthesize(self, text: str) -> bytes:
        try:
            response = self.client.audio.speech.create(
                model=config.TTS_MODEL,
                voice=config.TTS_VOICE,
                input=text[:1000],
                response_format="wav",
            )
            return response.read()
        except Exception as exc:
            raise LLMError(str(exc)) from exc


# Shared instance used across the app.
llm = GroqLLM()
