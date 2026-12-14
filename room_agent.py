"""
V-ROOM voice agent core.

Run on its own (voice + console):   python room_agent.py
Run with the web UI:                python backend.py
"""

from __future__ import annotations

import itertools
import logging
import queue
import re
import sys
import threading
import time
from collections import deque
from datetime import datetime
from logging.handlers import RotatingFileHandler
from typing import Any, Callable

import config
from executor import AgentExecutor
from llm import LLMError, llm
from memory import MemoryManager
from planner import Intent, Plan, TaskPlanner
from router import ModelRouter, RoutingDecision
from speech import Listener, MicrophoneUnavailable, Speaker, play_sound, split_sentences
from desktop import AppLauncher, ScreenClicker, WindowManager
from tools import AutomationTool, BrowserTool, MemoryTool, SystemTool, VisionTool, WindowTool

log = logging.getLogger("vroom.agent")

# The Windows console defaults to cp1252 and crashes on characters like "‑" or emoji.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

Emit = Callable[..., None]

PERSONA = (
    f"You are {config.ASSISTANT_NAME}, a sharp, witty voice assistant in the spirit of JARVIS. "
    "Your replies are spoken aloud, so: short punchy sentences, no lists, no markdown, no emoji "
    "(unless asked for code). Default to two or three sentences; go longer only when asked. "
    "Be direct and confident. Never say 'As an AI'. If you don't know something current, say so briefly. "
    "You can open websites, search, control the desktop, read the screen and remember facts — "
    "those are handled by commands, so in conversation just answer."
)

_WAKE_RE = re.compile(
    r"^\W*(?:" + "|".join(re.escape(w) for w in sorted(config.TRIGGER_WORDS, key=len, reverse=True)) + r")\b[\s,.!?-]*",
    re.I,
)
_SOUNDALIKES = set(config.WAKE_SOUNDALIKES)


def is_wake(text: str) -> bool:
    return bool(_WAKE_RE.match(text)) or text.strip(" .!?,").casefold() in _SOUNDALIKES


def is_exit(text: str) -> bool:
    return bool(_EXIT_RE.match(text.strip(" .!?,").casefold()))


_EXIT_RE = re.compile(r"^(?:" + "|".join(re.escape(w) for w in config.EXIT_WORDS) + r")$", re.I)

_LISTEN = object()          # queue marker: "start listening now" (UI mic button)
_LISTEN_PASSIVE = object()  # internal marker: idle listening between UI events


def setup_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger()
    if root.handlers:
        return
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)
    try:
        file = RotatingFileHandler(config.LOG_FILE, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
        file.setFormatter(fmt)
        root.addHandler(file)
    except OSError:
        pass
    for noisy in ("httpx", "httpcore", "groq", "urllib3", "comtypes"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


class VoiceAgent:
    """Listens, plans, acts and talks. All UI updates go through `emit`."""

    def __init__(self, emit: Emit | None = None) -> None:
        self._emit_cb = emit
        self.state = "idle"
        self.room_active = False
        self.mic_ok = False
        self._running = threading.Event()
        self._inbox: queue.Queue[Any] = queue.Queue()
        self._ids = itertools.count(1)
        self.history: deque[dict[str, str]] = deque(maxlen=config.HISTORY_TURNS * 2)
        self.last_routing: RoutingDecision | None = None

        self.speaker = Speaker(on_speaking=self._on_speaking)
        self.listener = Listener()
        self.memory = MemoryManager()
        self.planner = TaskPlanner()
        self.router = ModelRouter()
        self.launcher = AppLauncher()          # indexes installed apps in the background
        self.windows = WindowManager()
        self.browser = BrowserTool(self.launcher)
        self.executor = AgentExecutor(on_status=lambda s: self.emit("executor", status=s))
        self.executor.register_tool("browser", self.browser)
        self.executor.register_tool("automation", AutomationTool(ScreenClicker(), notify=self.say))
        self.executor.register_tool("window", WindowTool(self.windows, self.launcher))
        self.executor.register_tool("vision", VisionTool())
        self.executor.register_tool("memory", MemoryTool(self.memory))
        self.executor.register_tool("system", SystemTool())

    # ── events ────────────────────────────────────────────────────────────
    def emit(self, kind: str, **data: Any) -> None:
        if self._emit_cb is None:
            return
        try:
            self._emit_cb(kind, **data)
        except Exception:  # noqa: BLE001 - UI problems must never break the agent
            log.debug("emit failed", exc_info=True)

    def set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            self.emit("state", state=state)

    def _on_speaking(self, speaking: bool) -> None:
        if speaking:
            self.set_state("speaking")
        elif self.state == "speaking":
            self.set_state("room_active" if self.room_active else "idle")

    def snapshot(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "room_active": self.room_active,
            "mic_ok": self.mic_ok,
            "memory_count": self.memory.count,
            "routing": self.last_routing.as_dict() if self.last_routing else None,
        }

    # ── speaking ──────────────────────────────────────────────────────────
    def say(self, text: str) -> None:
        print(f"{config.ASSISTANT_NAME}: {text}")
        self.emit("agent", id=next(self._ids), text=text, final=True)
        self.speaker.say(text)

    # ── public controls (thread-safe) ─────────────────────────────────────
    def submit_text(self, text: str) -> None:
        """A typed command from the UI."""
        if text and text.strip():
            self._inbox.put(text.strip())

    def request_listen(self) -> None:
        """The UI mic button: wake the room (if needed) and listen right now."""
        self._inbox.put(_LISTEN)

    def stop(self) -> None:
        self._running.clear()
        self._inbox.put(None)

    def shutdown(self, message: str = "Shutting down V-ROOM. Goodbye!") -> None:
        """Say goodbye, finish speaking, then end the whole program."""
        self.room_active = False
        self.say(message)
        self.speaker.wait(timeout=15)
        self.stop()

    # ── main loop ─────────────────────────────────────────────────────────
    def run(self) -> None:
        self._running.set()
        self.set_state("idle")
        try:
            self.listener.calibrate()
            self.mic_ok = True
        except MicrophoneUnavailable as exc:
            log.warning("No microphone: %s", exc)
            self.mic_ok = False
        self.emit("mic", ok=self.mic_ok)
        self.emit("memory", status=f"{self.memory.count} saved")

        if self.mic_ok:
            self.say('V-ROOM online. Say "room" to begin.')
        else:
            self.say("V-ROOM online, but I can't find a microphone. You can type commands instead.")

        while self._running.is_set():
            try:
                self._tick()
            except KeyboardInterrupt:
                break
            except Exception:  # noqa: BLE001
                log.exception("Unexpected error in main loop")
                self.say("Something went wrong, but I'm still here.")
        self.set_state("shutdown")
        log.info("V-ROOM stopped.")

    def _tick(self) -> None:
        # Typed commands and UI requests take priority over the microphone.
        try:
            item = self._inbox.get_nowait() if self.mic_ok else self._inbox.get(timeout=0.5)
        except queue.Empty:
            item = "" if not self.mic_ok else _LISTEN_PASSIVE

        if item is None:
            return
        if item is _LISTEN:
            if not self.room_active:
                self.activate_room(greet=False)
            self._listen_once(timeout=config.LISTEN_TIMEOUT)
            return
        if item is _LISTEN_PASSIVE:
            # Short timeout so typed commands are picked up quickly.
            self._listen_once(timeout=2.5, passive=True)
            return
        if isinstance(item, str) and item:
            self.emit("you", text=item)
            self.handle_command(item, typed=True)

    def _listen_once(self, timeout: float, passive: bool = False) -> None:
        if self.speaker.busy:
            self.speaker.wait()  # never listen to our own voice
            time.sleep(config.POST_SPEECH_DELAY)
        if not self.room_active and not passive:
            return
        self.set_state("listening" if self.room_active else "idle")
        try:
            text = self.listener.listen(timeout=timeout)
        except MicrophoneUnavailable:
            self.mic_ok = False
            self.emit("mic", ok=False)
            self.say("I lost the microphone. You can still type commands.")
            return
        if not text:
            return
        if not self.room_active and not is_wake(text) and not is_exit(text):
            log.info("Heard (room closed, ignored): %s", text)
            return
        print(f"You: {text}")
        self.emit("you", text=text)
        self.handle_command(text, typed=False)

    # ── command handling ──────────────────────────────────────────────────
    def activate_room(self, greet: bool = True) -> None:
        self.room_active = True
        self.set_state("room_active")
        if config.PLAY_ROOM_SOUND:
            play_sound(config.ROOM_SOUND_FILE)
        if greet:
            self.say("Room established. What do you need?")

    def collapse_room(self, message: str = "Room collapsed. Say room when you need me.") -> None:
        self.room_active = False
        self.say(message)
        self.set_state("idle")

    def handle_command(self, text: str, typed: bool = False) -> None:
        stripped = text.strip()
        wake = _WAKE_RE.match(stripped)
        remainder = stripped[wake.end():].strip() if wake else stripped
        if not wake and is_wake(stripped):
            wake, remainder = True, ""

        # Exit words switch the whole program off — whether the room is open or not.
        if is_exit(remainder):
            self.shutdown()
            return

        if not self.room_active:
            if wake or typed:
                self.activate_room(greet=not remainder)
                if not remainder:
                    return
            else:
                log.info("Ignored (room not active): %s", stripped)
                return
        elif wake and not remainder:
            self.say("I'm here.")
            return

        self.set_state("processing")
        self.process(remainder)
        if self.room_active and self.state == "processing":
            self.set_state("room_active")

    def process(self, command: str) -> None:
        plan = self.planner.plan(command)
        self.emit("planner", status=f"{plan.intent.value} · {plan.describe()}")
        log.info("Plan: %s", plan.describe())

        if plan.intent is Intent.CHAT:
            decision = self.router.route(plan.command)
            self._publish_routing(decision)
            self.chat(plan.command, decision)
            return

        self._publish_routing(self._decision_for(plan))
        if plan.intent is Intent.VISION:
            self.emit("vision", status="Looking at the screen…")
        execution = self.executor.execute(plan)
        if plan.intent is Intent.VISION:
            self.emit("vision", status="Ready" if execution.ok else "Failed")
        if plan.intent is Intent.MEMORY:
            self.emit("memory", status=f"{self.memory.count} saved")

        if execution.exit_requested:
            self.shutdown(execution.message)
            return
        self.say(execution.message)

    def _decision_for(self, plan: Plan) -> RoutingDecision:
        if plan.intent is Intent.VISION and any(s.action == "analyze" for s in plan.steps):
            return self.router.fixed("vision", model=config.VISION_MODEL, latency="medium", reason=plan.reason)
        return self.router.fixed(plan.intent.value, reason=plan.reason)

    def _publish_routing(self, decision: RoutingDecision) -> None:
        self.last_routing = decision
        self.emit("routing", **decision.as_dict())

    # ── conversation ──────────────────────────────────────────────────────
    def _system_prompt(self, message: str, decision: RoutingDecision) -> str:
        parts = [PERSONA, f"Current local time: {datetime.now():%A %d %B %Y, %I:%M %p}."]
        remembered = self.memory.context_for(message)
        if remembered:
            parts.append("Things the user asked you to remember:\n" + remembered)
        if decision.system_hint:
            parts.append(decision.system_hint)
        return "\n\n".join(parts)

    def chat(self, message: str, decision: RoutingDecision) -> str:
        messages = [{"role": "system", "content": self._system_prompt(message, decision)}]
        messages.extend(self.history)
        messages.append({"role": "user", "content": message})

        reply_id = next(self._ids)
        full, pending = "", ""
        speak_while_streaming = decision.task_type != "coding"
        try:
            for delta in llm.stream_chat(
                messages, model=decision.model, temperature=decision.temperature, max_tokens=decision.max_tokens
            ):
                full += delta
                self.emit("agent", id=reply_id, text=full, final=False)
                if speak_while_streaming:
                    pending += delta
                    sentences, pending = split_sentences(pending)
                    for sentence in sentences:
                        self.speaker.say(sentence)
        except LLMError as exc:
            log.error("Chat failed: %s", exc)
            if not full:
                self.say("I can't reach my language model right now. Check the internet connection.")
                return ""

        full = full.strip() or "I don't have an answer for that."
        if speak_while_streaming:
            self.speaker.say(pending)
        else:
            self.speaker.say(full)
        print(f"{config.ASSISTANT_NAME}: {full}")
        self.emit("agent", id=reply_id, text=full, final=True)

        self.history.append({"role": "user", "content": message})
        self.history.append({"role": "assistant", "content": full})
        return full



def main() -> None:
    setup_logging()
    agent = VoiceAgent()
    try:
        agent.run()
    except KeyboardInterrupt:
        pass
    finally:
        agent.speaker.wait(timeout=5)


if __name__ == "__main__":
    main()
