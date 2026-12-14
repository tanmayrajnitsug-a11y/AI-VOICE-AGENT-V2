"""The things V-ROOM can actually do: browser, desktop automation, vision, system."""

from __future__ import annotations

import io
import logging
import os
import platform
import time
import urllib.parse
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import config
from desktop import AppLauncher, ScreenClicker, WindowManager, window_label
from llm import LLMError, llm
from memory import MemoryManager
from planner import Step

log = logging.getLogger("vroom.tools")
IS_WINDOWS = platform.system() == "Windows"

try:
    import pyautogui

    pyautogui.FAILSAFE = True   # slam the mouse into a screen corner to abort automation
    pyautogui.PAUSE = 0.05
except Exception as exc:  # noqa: BLE001 - e.g. no display
    pyautogui = None
    log.warning("Desktop automation unavailable: %s", exc)

try:
    import pyperclip
except ImportError:  # pragma: no cover
    pyperclip = None


@dataclass
class ToolResult:
    ok: bool
    message: str
    data: dict[str, Any] = field(default_factory=dict)
    exit_requested: bool = False


class ToolError(RuntimeError):
    """A tool could not do what was asked; the message is safe to speak."""


# ═════════════════════════════════════════════════════════════════════════════
# Browser
# ═════════════════════════════════════════════════════════════════════════════
SITES: dict[str, tuple[str, str, str]] = {
    # key: (display name, home URL, search URL with {q} or "")
    "google": ("Google", "https://www.google.com", "https://www.google.com/search?q={q}"),
    "youtube": ("YouTube", "https://www.youtube.com", "https://www.youtube.com/results?search_query={q}"),
    "chatgpt": ("ChatGPT", "https://chatgpt.com", "https://chatgpt.com/?q={q}"),
    "gmail": ("Gmail", "https://mail.google.com", "https://mail.google.com/mail/u/0/#search/{q}"),
    "github": ("GitHub", "https://github.com", "https://github.com/search?q={q}"),
    "spotify": ("Spotify", "https://open.spotify.com", "https://open.spotify.com/search/{q}"),
    "netflix": ("Netflix", "https://www.netflix.com", "https://www.netflix.com/search?q={q}"),
    "instagram": ("Instagram", "https://www.instagram.com", ""),
    "whatsapp": ("WhatsApp", "https://web.whatsapp.com", ""),
    "linkedin": ("LinkedIn", "https://www.linkedin.com", "https://www.linkedin.com/search/results/all/?keywords={q}"),
    "twitter": ("X", "https://x.com", "https://x.com/search?q={q}"),
    "maps": ("Google Maps", "https://www.google.com/maps", "https://www.google.com/maps/search/{q}"),
    "amazon": ("Amazon", "https://www.amazon.in", "https://www.amazon.in/s?k={q}"),
    "wikipedia": ("Wikipedia", "https://en.wikipedia.org", "https://en.wikipedia.org/w/index.php?search={q}"),
    "reddit": ("Reddit", "https://www.reddit.com", "https://www.reddit.com/search/?q={q}"),
    "claude": ("Claude", "https://claude.ai", "https://claude.ai/new?q={q}"),
}

DESKTOP_APPS: dict[str, tuple[str, str]] = {
    "notepad": ("Notepad", "notepad.exe"),
    "calculator": ("Calculator", "calc.exe"),
    "paint": ("Paint", "mspaint.exe"),
    "explorer": ("File Explorer", "explorer.exe"),
    "settings": ("Settings", "ms-settings:"),
    "taskmanager": ("Task Manager", "taskmgr.exe"),
}


class BrowserTool:
    def __init__(self, launcher: AppLauncher | None = None) -> None:
        self.current_app = ""
        self.launcher = launcher

    def __call__(self, step: Step) -> ToolResult:
        if step.action == "open":
            return self.open(step.params.get("app", ""))
        if step.action == "search":
            return self.search(step.params.get("query", ""), step.params.get("app", ""))
        raise ToolError(f"I don't know the browser action {step.action}.")

    # ── actions ───────────────────────────────────────────────────────────
    def open(self, app: str) -> ToolResult:
        app = (app or "google").strip()
        if app in DESKTOP_APPS and IS_WINDOWS:
            name, target = DESKTOP_APPS[app]
            os.startfile(target)  # noqa: S606 - fixed whitelist of Windows apps
            return ToolResult(True, f"Opening {name}.", {"app": app})

        # Prefer the installed desktop app over the website for these, when present.
        prefer_installed = app not in SITES or app in {"whatsapp", "spotify", "netflix"}
        if prefer_installed and self.launcher is not None:
            installed = self.launcher.find(app)
            if installed is not None:
                self.launcher.launch(installed)
                return ToolResult(True, f"Opening {installed.name}.", {"app": installed.name})

        if app in SITES:
            name, url, _ = SITES[app]
        elif "." in app and " " not in app:
            name, url = app, app if app.startswith("http") else f"https://{app}"
        else:
            # Unknown name: let Google find it (same as before).
            name, url = app, SITES["google"][2].format(q=urllib.parse.quote_plus(app))

        self._open_url(url, new_tab=True)
        self.current_app = app if app in SITES else ""
        return ToolResult(True, f"Opening {name}.", {"app": app, "url": url})

    def search(self, query: str, app: str = "") -> ToolResult:
        query = (query or "").strip()
        if not query:
            raise ToolError("What should I search for?")

        target = app or self.current_app or "google"
        if target not in SITES or not SITES[target][2]:
            target = "google"
        name, _, template = SITES[target]
        url = template.format(q=urllib.parse.quote_plus(query))

        # Reuse the tab if that site is already in front, otherwise open a new tab.
        reused = target == self.current_app and self._navigate_active_tab(url, SITES[target][0])
        if not reused:
            self._open_url(url, new_tab=True)
        self.current_app = target
        verb = "Asking" if target in {"chatgpt", "claude"} else "Searching"
        where = "" if target == "google" else f" on {name}"
        return ToolResult(True, f"{verb}{where}: {query}.", {"app": target, "query": query, "url": url})

    # ── helpers ───────────────────────────────────────────────────────────
    @staticmethod
    def _open_url(url: str, new_tab: bool) -> None:
        if not webbrowser.open(url, new=2 if new_tab else 0, autoraise=True):
            raise ToolError("I couldn't open the browser.")

    @staticmethod
    def _navigate_active_tab(url: str, expected_title: str) -> bool:
        """Type the URL into the focused tab — only if that tab really is the expected site."""
        if pyautogui is None:
            return False
        try:
            window = pyautogui.getActiveWindow()
            title = (window.title if window else "") or ""
        except Exception:  # noqa: BLE001
            return False
        if expected_title.lower() not in title.lower():
            return False
        try:
            pyautogui.hotkey("ctrl", "l")
            time.sleep(0.08)
            _paste_text(url)
            pyautogui.press("enter")
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("Same-tab navigation failed: %s", exc)
            return False


# ═════════════════════════════════════════════════════════════════════════════
# Desktop automation
# ═════════════════════════════════════════════════════════════════════════════
_KEY_ALIASES = {
    "control": "ctrl", "ctl": "ctrl", "windows": "win", "window": "win", "command": "win",
    "escape": "esc", "return": "enter", "delete": "delete", "del": "delete", "backspace": "backspace",
    "back space": "backspace", "space": "space", "spacebar": "space", "page up": "pageup",
    "page down": "pagedown", "arrow up": "up", "arrow down": "down", "arrow left": "left",
    "arrow right": "right", "up arrow": "up", "down arrow": "down", "left arrow": "left",
    "right arrow": "right", "caps lock": "capslock", "print screen": "printscreen", "plus": "+",
    "minus": "-", "option": "alt", "tab": "tab", "home": "home", "end": "end",
}

_HOTKEYS: dict[str, tuple[tuple[str, ...], str]] = {
    "copy": (("ctrl", "c"), "Copied."),
    "paste": (("ctrl", "v"), "Pasted."),
    "cut": (("ctrl", "x"), "Cut."),
    "select_all": (("ctrl", "a"), "Selected all."),
    "undo": (("ctrl", "z"), "Undone."),
    "redo": (("ctrl", "y"), "Redone."),
    "close_tab": (("ctrl", "w"), "Tab closed."),
    "new_tab": (("ctrl", "t"), "New tab."),
    "next_tab": (("ctrl", "tab"), "Next tab."),
    "prev_tab": (("ctrl", "shift", "tab"), "Previous tab."),
    "switch_window": (("alt", "tab"), "Switched window."),
    "back": (("alt", "left"), "Going back."),
    "forward": (("alt", "right"), "Going forward."),
    "refresh": (("f5",), "Refreshed."),
    "show_desktop": (("win", "d"), "Showing the desktop."),
    "fullscreen": (("f11",), "Toggled full screen."),
    "minimize": (("win", "down"), "Minimized."),
    "maximize": (("win", "up"), "Maximized."),
}
_MEDIA = {
    "volume_up": ("volumeup", 5, "Volume up."),
    "volume_down": ("volumedown", 5, "Volume down."),
    "mute": ("volumemute", 1, "Toggled mute."),
    "play_pause": ("playpause", 1, "Toggled playback."),
}


def _paste_text(text: str) -> None:
    """Type any text (including emoji / Hindi) by pasting it, then restore the clipboard."""
    if pyperclip is None:
        pyautogui.write(text, interval=0.01)
        return
    try:
        previous = pyperclip.paste()
    except Exception:  # noqa: BLE001
        previous = None
    pyperclip.copy(text)
    pyautogui.hotkey("ctrl", "v")
    time.sleep(0.1)
    if previous is not None:
        try:
            pyperclip.copy(previous)
        except Exception:  # noqa: BLE001
            pass


def parse_keys(spoken: str) -> list[str]:
    text = " " + spoken.casefold().replace("+", " ").replace("-", " ") + " "
    for phrase, key in sorted(_KEY_ALIASES.items(), key=lambda kv: -len(kv[0])):
        text = text.replace(f" {phrase} ", f" {key} ")
    keys = [k for k in text.split() if k not in {"and", "then", "key", "the"}]
    valid = set(pyautogui.KEYBOARD_KEYS) if pyautogui else set()
    bad = [k for k in keys if k not in valid]
    if not keys or bad:
        raise ToolError(f"I don't know the key {' '.join(bad) or spoken}.")
    return keys


class AutomationTool:
    def __init__(self, clicker: ScreenClicker | None = None, notify=None) -> None:
        self.clicker = clicker
        self.notify = notify or (lambda _text: None)

    def __call__(self, step: Step) -> ToolResult:
        if pyautogui is None:
            raise ToolError("Desktop control isn't available on this machine.")
        op, p = step.action, step.params
        try:
            if op == "click_on":
                return self.click_on(str(p.get("target", "")), str(p.get("kind", "left")))
            if op == "type":
                _paste_text(str(p.get("text", "")))
                return ToolResult(True, "Typed it.")
            if op == "press":
                keys = parse_keys(str(p.get("keys", "")))
                pyautogui.hotkey(*keys)
                return ToolResult(True, f"Pressed {' plus '.join(keys)}.")
            if op == "scroll":
                clicks = 600 * int(p.get("amount", 1))
                pyautogui.scroll(clicks if p.get("direction") == "up" else -clicks)
                return ToolResult(True, f"Scrolled {p.get('direction')}.")
            if op == "click":
                kind = p.get("kind", "left")
                if kind == "double":
                    pyautogui.doubleClick()
                elif kind == "right":
                    pyautogui.rightClick()
                else:
                    pyautogui.click()
                return ToolResult(True, "Clicked.")
            if op in _HOTKEYS:
                keys, message = _HOTKEYS[op]
                pyautogui.hotkey(*keys)
                return ToolResult(True, message)
            if op in _MEDIA:
                key, presses, message = _MEDIA[op]
                pyautogui.press(key, presses=presses, interval=0.03)
                return ToolResult(True, message)
        except pyautogui.FailSafeException as exc:
            raise ToolError("Automation stopped: the mouse is in a screen corner.") from exc
        raise ToolError(f"I can't do {op} yet.")

    def click_on(self, target: str, kind: str = "left") -> ToolResult:
        if not target or self.clicker is None:
            raise ToolError("What should I click?")
        spot = self.clicker.locate(target, on_slow_path=lambda: self.notify("Looking for it on screen."))
        if spot is None:
            raise ToolError(f"I can't find {target} on the screen.")
        pyautogui.moveTo(spot.x, spot.y, duration=0.15)
        if kind == "double":
            pyautogui.doubleClick()
        elif kind == "right":
            pyautogui.rightClick()
        else:
            pyautogui.click()
        label = spot.name if spot.source == "accessibility" else target
        return ToolResult(True, f"Clicked {label}.", {"x": spot.x, "y": spot.y, "source": spot.source})


# ═════════════════════════════════════════════════════════════════════════════
# Windows by name
# ═════════════════════════════════════════════════════════════════════════════
class WindowTool:
    def __init__(self, windows: WindowManager, launcher: AppLauncher) -> None:
        self.windows = windows
        self.launcher = launcher

    def __call__(self, step: Step) -> ToolResult:
        if not IS_WINDOWS:
            raise ToolError("Window control only works on Windows.")
        name = str(step.params.get("name", "")).strip()
        if step.action == "list":
            labels = sorted({window_label(w) for w in self.windows._windows() if w.width > 50 and w.height > 50})
            if not labels:
                return ToolResult(True, "No windows are open.")
            return ToolResult(True, "Open windows: " + ", ".join(labels[:10]) + ".")

        window = self.windows.find(name)
        if window is None:
            if step.action == "focus":
                # Not running yet? Start it instead.
                installed = self.launcher.find(name)
                if installed is not None:
                    self.launcher.launch(installed)
                    return ToolResult(True, f"{installed.name} wasn't open, so I'm starting it.")
            raise ToolError(f"I can't find a {name} window.")

        label = window_label(window)
        if step.action == "focus":
            self.windows.focus(window)
            return ToolResult(True, f"Switched to {label}.")
        if step.action == "close":
            self.windows.close(window)
            return ToolResult(True, f"Closing {label}.")
        if step.action == "minimize":
            self.windows.minimize(window)
            return ToolResult(True, f"Minimized {label}.")
        if step.action == "maximize":
            self.windows.maximize(window)
            return ToolResult(True, f"Maximized {label}.")
        raise ToolError(f"I don't know the window action {step.action}.")


# ═════════════════════════════════════════════════════════════════════════════
# Vision
# ═════════════════════════════════════════════════════════════════════════════
class VisionTool:
    MAX_WIDTH = 1600
    SCREENSHOT_DIR = Path.home() / "Pictures" / "V-ROOM"

    def __call__(self, step: Step) -> ToolResult:
        if pyautogui is None:
            raise ToolError("I can't capture the screen on this machine.")
        if step.action == "screenshot":
            return self.save_screenshot()
        if step.action == "analyze":
            return self.analyze(str(step.params.get("question", "")))
        raise ToolError(f"I don't know the vision action {step.action}.")

    def save_screenshot(self) -> ToolResult:
        self.SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
        path = self.SCREENSHOT_DIR / f"screenshot_{datetime.now():%Y%m%d_%H%M%S}.png"
        pyautogui.screenshot().save(path)
        return ToolResult(True, "Screenshot saved to your Pictures folder.", {"path": str(path)})

    def analyze(self, question: str) -> ToolResult:
        image = pyautogui.screenshot()
        if image.width > self.MAX_WIDTH:
            ratio = self.MAX_WIDTH / image.width
            image = image.resize((self.MAX_WIDTH, int(image.height * ratio)))
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=82)

        wants_full_text = any(w in question.lower() for w in ("read", "text", "transcribe"))
        prompt = (
            "This is a screenshot of the user's computer screen. "
            f"The user asked: \"{question or 'What is on my screen?'}\". "
            + (
                "Read out the relevant text accurately."
                if wants_full_text
                else "Answer in at most three short sentences suitable for speaking aloud. No markdown."
            )
        )
        try:
            answer = llm.vision(prompt, buffer.getvalue())
        except LLMError as exc:
            raise ToolError("I couldn't analyse the screen right now.") from exc
        return ToolResult(True, answer or "I couldn't make out the screen.")


# ═════════════════════════════════════════════════════════════════════════════
# Memory + system
# ═════════════════════════════════════════════════════════════════════════════
class MemoryTool:
    def __init__(self, memory: MemoryManager) -> None:
        self.memory = memory

    def __call__(self, step: Step) -> ToolResult:
        p = step.params
        if step.action == "save":
            return ToolResult(True, self.memory.remember(p.get("text", "")), {"count": self.memory.count})
        if step.action == "recall":
            return ToolResult(True, self.memory.recall(p.get("query") or None), {"count": self.memory.count})
        if step.action == "forget":
            return ToolResult(True, self.memory.forget(p.get("text", "")), {"count": self.memory.count})
        if step.action == "clear":
            return ToolResult(True, self.memory.clear_memory(), {"count": 0})
        raise ToolError(f"I don't know the memory action {step.action}.")


class SystemTool:
    def __call__(self, step: Step) -> ToolResult:
        if step.action == "exit":
            return ToolResult(True, "Shutting down V-ROOM. Goodbye!", exit_requested=True)
        if step.action == "status":
            online = llm.ping()
            return ToolResult(True, "All systems online." if online else "I'm running, but Groq isn't reachable.")
        if step.action == "time":
            return ToolResult(True, f"It's {datetime.now():%I:%M %p}.".replace(" 0", " "))
        if step.action == "date":
            return ToolResult(True, f"Today is {datetime.now():%A, %d %B %Y}.")
        if step.action == "stop":
            return ToolResult(True, "Okay.")
        raise ToolError(f"I don't know the system action {step.action}.")
