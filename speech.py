"""Speech in (microphone → text) and speech out (text → voice) for V-ROOM."""

from __future__ import annotations

import logging
import platform
import queue
import re
import shutil
import subprocess
import threading
from typing import Callable

import speech_recognition as sr

import config
from llm import LLMError, llm

log = logging.getLogger("vroom.speech")

IS_WINDOWS = platform.system() == "Windows"
if IS_WINDOWS:
    import winsound
else:  # pragma: no cover - non-Windows
    winsound = None


# ═════════════════════════════════════════════════════════════════════════════
# Text clean-up for speaking
# ═════════════════════════════════════════════════════════════════════════════
_CODE_BLOCK = re.compile(r"```.*?(```|$)", re.DOTALL)
_INLINE_CODE = re.compile(r"`([^`]*)`")
_URL = re.compile(r"https?://\S+")
_MARKDOWN = re.compile(r"[*_#>|~]+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def speakable(text: str) -> str:
    """Turn assistant text into something pleasant to hear."""
    had_code = bool(_CODE_BLOCK.search(text))
    text = _CODE_BLOCK.sub(" ", text)
    text = _INLINE_CODE.sub(r"\1", text)
    text = _URL.sub("the link", text)
    text = _MARKDOWN.sub("", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s+", " ", text).strip()
    if had_code:
        text = (text + " I've put the code on screen.").strip()
    return text


def split_sentences(buffer: str) -> tuple[list[str], str]:
    """Split streamed text into complete sentences plus the unfinished remainder."""
    parts = _SENTENCE_END.split(buffer)
    if len(parts) == 1:
        return [], buffer
    return [p for p in parts[:-1] if p.strip()], parts[-1]


# ═════════════════════════════════════════════════════════════════════════════
# Text-to-speech
# ═════════════════════════════════════════════════════════════════════════════
class _LocalVoice:
    """Windows SAPI voice (or a system fallback), owned by a single thread."""

    def __init__(self) -> None:
        self._sapi = None
        self._pyttsx = None
        if IS_WINDOWS:
            try:
                import pythoncom
                import win32com.client

                pythoncom.CoInitialize()
                self._sapi = win32com.client.Dispatch("SAPI.SpVoice")
                # SAPI rate is -10..10; map words-per-minute roughly onto it.
                self._sapi.Rate = max(-10, min(10, round((config.LOCAL_TTS_RATE - 175) / 20)))
                return
            except Exception as exc:  # noqa: BLE001
                log.warning("SAPI unavailable, trying pyttsx3: %s", exc)
        try:
            import pyttsx3

            self._pyttsx = pyttsx3.init()
            self._pyttsx.setProperty("rate", config.LOCAL_TTS_RATE)
        except Exception as exc:  # noqa: BLE001
            log.warning("pyttsx3 unavailable: %s", exc)

    def speak(self, text: str) -> None:
        if self._sapi is not None:
            self._sapi.Speak(text)
            return
        if self._pyttsx is not None:
            self._pyttsx.say(text)
            self._pyttsx.runAndWait()
            return
        for cmd in (["say", text], ["spd-say", "-w", text], ["espeak", text]):
            if shutil.which(cmd[0]):
                subprocess.run(cmd, check=False)
                return
        log.error("No text-to-speech backend available.")


class Speaker:
    """
    Non-blocking speech output.

    Text is queued and spoken in order by two background threads:
    one prepares audio (Groq voice) while the other plays the previous sentence,
    so there are no gaps between sentences.
    """

    def __init__(self, on_speaking: Callable[[bool], None] | None = None) -> None:
        self.enabled = True
        self._use_groq = config.TTS_ENGINE == "groq" and llm.available
        self._text_q: queue.Queue[str | None] = queue.Queue()
        self._audio_q: queue.Queue[tuple[str, object] | None] = queue.Queue()
        self._pending = 0
        self._cond = threading.Condition()
        self._on_speaking = on_speaking
        threading.Thread(target=self._prepare_loop, name="tts-prepare", daemon=True).start()
        threading.Thread(target=self._play_loop, name="tts-play", daemon=True).start()

    # public ────────────────────────────────────────────────────────────────
    def say(self, text: str) -> None:
        text = speakable(text)
        if not text or not self.enabled:
            return
        with self._cond:
            self._pending += 1
        self._text_q.put(text)

    def wait(self, timeout: float | None = 60) -> None:
        """Block until everything queued has been spoken."""
        with self._cond:
            self._cond.wait_for(lambda: self._pending == 0, timeout=timeout)

    @property
    def busy(self) -> bool:
        return self._pending > 0

    # workers ───────────────────────────────────────────────────────────────
    def _prepare_loop(self) -> None:
        while True:
            text = self._text_q.get()
            if text is None:
                return
            if self._use_groq:
                try:
                    self._audio_q.put(("wav", llm.synthesize(text)))
                    continue
                except LLMError as exc:
                    if "terms" in str(exc).lower():
                        log.warning(
                            "Groq voice needs its terms accepted once at "
                            "https://console.groq.com/playground?model=%s — using the Windows voice.",
                            config.TTS_MODEL,
                        )
                    else:
                        log.warning("Groq voice failed, using the Windows voice: %s", exc)
                    self._use_groq = False
            self._audio_q.put(("text", text))

    def _play_loop(self) -> None:
        local = _LocalVoice()
        while True:
            item = self._audio_q.get()
            if item is None:
                return
            kind, payload = item
            self._notify(True)
            try:
                if kind == "wav" and winsound is not None:
                    winsound.PlaySound(payload, winsound.SND_MEMORY)
                else:
                    local.speak(str(payload))
            except Exception as exc:  # noqa: BLE001
                log.error("Speech playback failed: %s", exc)
            finally:
                with self._cond:
                    self._pending -= 1
                    idle = self._pending == 0
                    self._cond.notify_all()
                if idle:
                    self._notify(False)

    def _notify(self, speaking: bool) -> None:
        if self._on_speaking:
            try:
                self._on_speaking(speaking)
            except Exception:  # noqa: BLE001
                pass


def play_sound(path) -> None:
    if not path.exists():
        return
    try:
        if winsound is not None:
            winsound.PlaySound(str(path), winsound.SND_FILENAME)
        elif shutil.which("afplay"):
            subprocess.run(["afplay", str(path)], check=False)
        elif shutil.which("aplay"):
            subprocess.run(["aplay", str(path)], check=False)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not play sound: %s", exc)


# ═════════════════════════════════════════════════════════════════════════════
# Speech-to-text
# ═════════════════════════════════════════════════════════════════════════════
class MicrophoneUnavailable(RuntimeError):
    pass


# Phrases Whisper tends to invent from pure noise.
_WHISPER_GHOSTS = {
    "", ".", "you", "bye", "thank you", "thanks", "thank you so much", "thanks for watching",
    "thank you for watching", "subtitles by the amara.org community", "okay",
}


class Listener:
    """Captures one phrase from the microphone and turns it into text."""

    def __init__(self) -> None:
        self.recognizer = sr.Recognizer()
        self.recognizer.pause_threshold = config.PAUSE_THRESHOLD
        self.recognizer.non_speaking_duration = min(0.5, config.PAUSE_THRESHOLD)
        # A fixed threshold (set once by calibrate) stops the mic from drifting up
        # mid-sentence and deciding you've stopped talking when you haven't.
        self.recognizer.dynamic_energy_threshold = False
        self._calibrated = False
        self._use_whisper = config.STT_ENGINE == "whisper" and llm.available

    def calibrate(self) -> None:
        try:
            with sr.Microphone() as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=config.CALIBRATION_SECONDS)
        except OSError as exc:
            raise MicrophoneUnavailable(str(exc)) from exc
        # Sit a little above the room's noise floor, but never so low that noise counts as speech.
        self.recognizer.energy_threshold = max(self.recognizer.energy_threshold * 1.15, 300)
        self._calibrated = True
        log.info("Microphone calibrated (energy threshold %.0f).", self.recognizer.energy_threshold)

    def listen(
        self,
        timeout: float = config.LISTEN_TIMEOUT,
        phrase_time_limit: float = config.PHRASE_TIME_LIMIT,
    ) -> str:
        """Return the recognised text, or "" when nothing understandable was said."""
        if not self._calibrated:
            self.calibrate()
        try:
            with sr.Microphone(sample_rate=16000) as source:
                audio = self.recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
        except sr.WaitTimeoutError:
            return ""
        except OSError as exc:
            raise MicrophoneUnavailable(str(exc)) from exc
        return self.transcribe(audio)

    def transcribe(self, audio: sr.AudioData) -> str:
        # Ignore clicks and very short blips.
        duration = len(audio.frame_data) / (audio.sample_rate * audio.sample_width)
        if duration < 0.35:
            return ""

        if self._use_whisper:
            try:
                text = llm.transcribe(audio.get_wav_data(convert_rate=16000, convert_width=2))
                cleaned = text.strip()
                if cleaned.lower().strip(" .!?,") in _WHISPER_GHOSTS:
                    return ""
                return cleaned
            except LLMError as exc:
                log.warning("Whisper failed, falling back to Google: %s", exc)

        try:
            return self.recognizer.recognize_google(audio, language="en-IN").strip()
        except sr.UnknownValueError:
            return ""
        except sr.RequestError as exc:
            log.error("Speech recognition service unavailable: %s", exc)
            return ""
