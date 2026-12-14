"""
Windows desktop control by name:
  • find and launch any installed app (everything in the Start menu)
  • switch to / close / minimize / maximize a window by its title
"""

from __future__ import annotations

import difflib
import json
import logging
import platform
import re
import subprocess
import threading
import time
from dataclasses import dataclass

log = logging.getLogger("vroom.desktop")
IS_WINDOWS = platform.system() == "Windows"

if IS_WINDOWS:
    import ctypes

    # Use real pixels everywhere (Windows display scaling would otherwise skew click positions).
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:  # noqa: BLE001 - already set, or older Windows
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:  # noqa: BLE001
            pass

    import pygetwindow as gw
    import win32api
    import win32con
    import win32gui
    import win32process
else:  # pragma: no cover
    gw = win32api = win32con = win32gui = win32process = None

_CREATE_NO_WINDOW = 0x08000000


def _norm(text: str) -> str:
    text = text.casefold().replace("&", " and ")
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def _score(query: str, candidate: str) -> float:
    """0..1 — how well a spoken name matches an app or window name."""
    q, c = _norm(query), _norm(candidate)
    if not q or not c:
        return 0.0
    if q == c:
        return 1.0
    words = c.split()
    if q in words or c.startswith(q + " "):
        return 0.93
    if all(w in words for w in q.split()):
        return 0.88
    if q.replace(" ", "") == c.replace(" ", ""):
        return 0.95
    if q in c:
        return 0.8
    return difflib.SequenceMatcher(None, q, c).ratio() * 0.85


# ═════════════════════════════════════════════════════════════════════════════
# Installed apps
# ═════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class InstalledApp:
    name: str
    app_id: str


# Spoken nicknames → the name Windows uses.
APP_NICKNAMES = {
    "vs code": "visual studio code", "vscode": "visual studio code", "code": "visual studio code",
    "ms word": "word", "microsoft word": "word", "ms excel": "excel", "microsoft excel": "excel",
    "powerpoint": "powerpoint", "ppt": "powerpoint", "edge": "microsoft edge",
    "store": "microsoft store", "terminal": "terminal", "cmd": "command prompt",
    "command line": "command prompt", "photos": "photos", "camera": "camera",
    "android": "android studio", "autocad": "autocad", "armoury": "armoury crate",
    "chrome browser": "google chrome",
}


class AppLauncher:
    """Knows every app in the Start menu and launches them by spoken name."""

    MIN_SCORE = 0.72
    # Start-menu entries that are never what someone means by "open X".
    _JUNK = re.compile(r"\b(uninstall|readme|help|documentation|release notes|website|license)\b", re.I)

    def __init__(self) -> None:
        self._apps: list[InstalledApp] = []
        self._ready = threading.Event()
        if IS_WINDOWS:
            threading.Thread(target=self.refresh, name="app-index", daemon=True).start()
        else:
            self._ready.set()

    def refresh(self) -> None:
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "Get-StartApps | Select-Object Name, AppID | ConvertTo-Json -Compress"],
                capture_output=True, text=True, timeout=30, creationflags=_CREATE_NO_WINDOW,
            ).stdout
            raw = json.loads(out or "[]")
            raw = raw if isinstance(raw, list) else [raw]
            self._apps = [
                InstalledApp(item["Name"], item["AppID"])
                for item in raw
                if item.get("Name") and item.get("AppID") and not self._JUNK.search(item["Name"])
            ]
            log.info("Indexed %d installed apps.", len(self._apps))
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not list installed apps: %s", exc)
        finally:
            self._ready.set()

    def find(self, name: str) -> InstalledApp | None:
        self._ready.wait(timeout=10)
        name = APP_NICKNAMES.get(_norm(name), name)
        best, best_score = None, 0.0
        for app in self._apps:
            score = _score(name, app.name)
            # Prefer shorter names on ties ("Spotify" over "Spotify Widget").
            score -= len(app.name) / 10_000
            if score > best_score:
                best, best_score = app, score
        return best if best_score >= self.MIN_SCORE else None

    @staticmethod
    def launch(app: InstalledApp) -> None:
        # shell:AppsFolder works for normal programs and Microsoft Store apps alike.
        subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{app.app_id}"], creationflags=_CREATE_NO_WINDOW)


# ═════════════════════════════════════════════════════════════════════════════
# Windows
# ═════════════════════════════════════════════════════════════════════════════
def _exe_name(hwnd: int) -> str:
    """Program name behind a window, e.g. 'Code' or 'chrome'."""
    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        handle = win32api.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        try:
            path = win32process.GetModuleFileNameEx(handle, 0)
        finally:
            win32api.CloseHandle(handle)
        return path.replace("/", "\\").rsplit("\\", 1)[-1].rsplit(".", 1)[0]
    except Exception:  # noqa: BLE001
        return ""


class WindowManager:
    MIN_SCORE = 0.6

    @staticmethod
    def _windows() -> list:
        result = []
        for w in gw.getAllWindows():
            title = (w.title or "").strip()
            if not title or title in {"Program Manager", "Windows Input Experience"}:
                continue
            try:
                if not win32gui.IsWindowVisible(w._hWnd):
                    continue
            except Exception:  # noqa: BLE001
                continue
            result.append(w)
        return result

    def find(self, name: str):
        """Best-matching visible window, matching both its title and its program name."""
        best, best_score = None, 0.0
        for w in self._windows():
            title_score = max(
                _score(name, w.title),
                # "Lofi beats - YouTube - Google Chrome": also try each " - " part.
                *(_score(name, part) for part in re.split(r"\s[-–—|]\s", w.title)),
            )
            score = max(title_score, _score(name, _exe_name(w._hWnd)) - 0.02)
            if score > best_score:
                best, best_score = w, score
        return best if best_score >= self.MIN_SCORE else None

    def list_titles(self) -> list[str]:
        return [w.title for w in self._windows()]

    @staticmethod
    def focus(window) -> None:
        hwnd = window._hWnd
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        try:
            win32gui.SetForegroundWindow(hwnd)
        except Exception:  # noqa: BLE001
            # Windows only lets the foreground app steal focus; a tap of Alt unlocks it.
            import pyautogui

            pyautogui.press("alt")
            win32gui.SetForegroundWindow(hwnd)
        time.sleep(0.15)

    @staticmethod
    def close(window) -> None:
        # WM_CLOSE: the polite close — apps still get to ask "save changes?".
        win32gui.PostMessage(window._hWnd, win32con.WM_CLOSE, 0, 0)

    @staticmethod
    def minimize(window) -> None:
        win32gui.ShowWindow(window._hWnd, win32con.SW_MINIMIZE)

    @staticmethod
    def maximize(window) -> None:
        win32gui.ShowWindow(window._hWnd, win32con.SW_MAXIMIZE)
        WindowManager.focus(window)


def window_label(window) -> str:
    """Short spoken name for a window, e.g. 'Google Chrome' instead of the full tab title."""
    parts = [p.strip() for p in re.split(r"\s[-–—|]\s", window.title) if p.strip()]
    return parts[-1] if parts else window.title


# ═════════════════════════════════════════════════════════════════════════════
# Click on-screen things by name
# ═════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class Target:
    name: str
    x: int
    y: int
    source: str          # "accessibility" or "vision"
    score: float = 1.0


# UI Automation control types, and how likely each is to be the thing you meant to click.
_CLICKABLE = {
    50000: 1.0,   # button
    50005: 1.0,   # hyperlink
    50011: 1.0,   # menu item
    50019: 1.0,   # tab item
    50002: 0.95,  # check box
    50013: 0.95,  # radio button
    50007: 0.95,  # list item
    50024: 0.95,  # tree item
    50004: 0.95,  # edit (text box / search bar)
    50003: 0.95,  # combo box
    50031: 0.9,   # split button
    50006: 0.85,  # image
    50020: 0.8,   # text
    50033: 0.7,   # pane
}


class ScreenClicker:
    """
    Finds a named thing on screen and returns where to click it.

    1. Windows UI Automation (what screen readers use): exact positions, ~0.1 s.
       Works for apps, browser toolbars and — in Chrome/Edge — web page buttons and links.
    2. Vision fallback: the screenshot is overlaid with a labelled grid; the vision
       model picks a cell, then a finer cell inside it. Slower but works on anything visible.
    """

    MIN_SCORE = 0.74

    def __init__(self) -> None:
        self._uia = None
        self._U = None

    # ── accessibility ─────────────────────────────────────────────────────
    def _automation(self):
        if self._uia is None:
            import comtypes.client

            comtypes.client.GetModule("UIAutomationCore.dll")
            from comtypes.gen import UIAutomationClient as U

            self._U = U
            self._uia = comtypes.client.CreateObject(U.CUIAutomation, interface=U.IUIAutomation)
        return self._uia, self._U

    def _scan(self, hwnd: int) -> list[tuple[str, int, tuple[int, int, int, int]]]:
        uia, U = self._automation()
        cache = uia.CreateCacheRequest()
        for pid in (U.UIA_NamePropertyId, U.UIA_ControlTypePropertyId, U.UIA_BoundingRectanglePropertyId):
            cache.AddProperty(pid)
        condition = uia.CreateAndCondition(
            uia.CreatePropertyCondition(U.UIA_IsOffscreenPropertyId, False), uia.ControlViewCondition
        )
        found = uia.ElementFromHandle(hwnd).FindAllBuildCache(U.TreeScope_Descendants, condition, cache)
        items = []
        for i in range(found.Length):
            el = found.GetElement(i)
            name = (el.CachedName or "").strip()
            r = el.CachedBoundingRectangle
            if name and r.right - r.left > 2 and r.bottom - r.top > 2 and r.left > -5000:
                items.append((name, el.CachedControlType, (r.left, r.top, r.right, r.bottom)))
        return items

    @staticmethod
    def _candidate_windows(limit: int = 4) -> list[int]:
        """The foreground window first, then the next visible windows in front-to-back order."""
        first = win32gui.GetForegroundWindow()
        order = [first] if first else []
        hwnd = win32gui.GetWindow(win32gui.GetDesktopWindow(), win32con.GW_CHILD)
        while hwnd and len(order) < limit:
            if (
                hwnd not in order
                and win32gui.IsWindowVisible(hwnd)
                and not win32gui.IsIconic(hwnd)
                and win32gui.GetWindowText(hwnd)
            ):
                l, t, r, b = win32gui.GetWindowRect(hwnd)
                if r - l > 200 and b - t > 150:
                    order.append(hwnd)
            hwnd = win32gui.GetWindow(hwnd, win32con.GW_HWNDNEXT)
        return order

    def find_accessible(self, target: str) -> Target | None:
        for hwnd in self._candidate_windows():
            found = self._find_in_window(hwnd, target)
            if found:
                if hwnd != win32gui.GetForegroundWindow():
                    try:
                        win32gui.SetForegroundWindow(hwnd)
                        time.sleep(0.15)
                    except Exception:  # noqa: BLE001
                        pass
                return found
        return None

    def _find_in_window(self, hwnd: int, target: str) -> Target | None:
        items = self._scan(hwnd)
        # Chrome/Edge build the page's accessibility tree on first request — ask again once.
        if len(items) < 40 and re.search(r"chrome|edge|brave|opera", win32gui.GetWindowText(hwnd), re.I):
            time.sleep(0.6)
            items = self._scan(hwnd)

        # "subscribe button" should match a button simply named "Subscribe".
        base = re.sub(r"\s+(?:button|link|icon|tab|option|menu|checkbox|field|box|bar)$", "", target.strip(), flags=re.I)
        best: Target | None = None
        for name, control_type, (l, t, r, b) in items:
            weight = _CLICKABLE.get(control_type, 0.6)
            score = max(_score(target, name), _score(base, name)) * weight
            # Small tie-breaker for smaller (more specific) elements.
            score -= ((r - l) * (b - t)) / 50_000_000
            if best is None or score > best.score:
                best = Target(name, (l + r) // 2, (t + b) // 2, "accessibility", score)
        if best and best.score >= self.MIN_SCORE:
            log.info("Accessibility match %r → %r (%.2f)", target, best.name, best.score)
            return best
        return None

    # ── vision fallback ───────────────────────────────────────────────────
    @staticmethod
    def _grid(image, cols: int, rows: int):
        from PIL import ImageDraw, ImageFont

        image = image.copy()
        draw = ImageDraw.Draw(image, "RGBA")
        cw, ch = image.width / cols, image.height / rows
        try:
            font = ImageFont.truetype("arialbd.ttf", 18)
        except OSError:
            font = ImageFont.load_default()
        for c in range(cols + 1):
            draw.line([(c * cw, 0), (c * cw, image.height)], fill=(255, 0, 80, 150), width=2)
        for r in range(rows + 1):
            draw.line([(0, r * ch), (image.width, r * ch)], fill=(255, 0, 80, 150), width=2)
        for r in range(rows):
            for c in range(cols):
                draw.rectangle((c * cw + 2, r * ch + 2, c * cw + 36, r * ch + 22), fill=(255, 0, 80, 200))
                draw.text((c * cw + 4, r * ch + 2), f"{chr(65 + r)}{c + 1}", fill="white", font=font)
        return image, cw, ch

    def _ask_cell(self, image, target: str, cols: int, rows: int):
        import io

        from llm import llm

        gridded, cw, ch = self._grid(image, cols, rows)
        buf = io.BytesIO()
        gridded.convert("RGB").save(buf, "JPEG", quality=85)
        prompt = (
            "This screenshot has a red grid. Each cell is labelled in its top-left corner like A1 "
            f"(rows A-{chr(64 + rows)}, columns 1-{cols}). "
            f'Which cell contains the CENTER of: "{target}"? '
            'Reply ONLY with JSON: {"found": true, "cell": "B7"} or {"found": false}.'
        )
        reply = llm.vision(prompt, buf.getvalue())
        match = re.search(r"\{.*?\}", reply, re.S)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        cell = re.fullmatch(r"([A-Z])(\d{1,2})", str(data.get("cell", "")).strip().upper())
        if not data.get("found") or not cell:
            return None
        row, col = ord(cell[1]) - 65, int(cell[2]) - 1
        if not (0 <= row < rows and 0 <= col < cols):
            return None
        return col * cw, row * ch, cw, ch

    def find_visual(self, target: str) -> Target | None:
        import pyautogui

        screen = pyautogui.screenshot()
        # Smaller image = fewer tokens = less waiting on Groq's free-tier rate limit.
        scale = min(1.0, 1280 / screen.width)
        small = screen.resize((int(screen.width * scale), int(screen.height * scale)))

        coarse = self._ask_cell(small, target, 12, 8)
        if coarse is None:
            return None
        x0, y0, cw, ch = coarse
        # Zoom into the chosen cell plus its neighbours, at full resolution, for a precise point.
        left, top = max(0, (x0 - cw) / scale), max(0, (y0 - ch) / scale)
        right, bottom = min(screen.width, (x0 + 2 * cw) / scale), min(screen.height, (y0 + 2 * ch) / scale)
        crop = screen.crop((int(left), int(top), int(right), int(bottom)))
        fine = self._ask_cell(crop, target, 6, 6)
        if fine is None:
            x, y = (x0 + cw / 2) / scale, (y0 + ch / 2) / scale
        else:
            fx, fy, fcw, fch = fine
            x, y = left + fx + fcw / 2, top + fy + fch / 2
        return Target(target, int(x), int(y), "vision", 0.7)

    # ── public ────────────────────────────────────────────────────────────
    def locate(self, target: str, allow_vision: bool = True, on_slow_path=None) -> Target | None:
        try:
            found = self.find_accessible(target)
            if found:
                return found
        except Exception as exc:  # noqa: BLE001
            log.warning("Accessibility lookup failed: %s", exc)
        if allow_vision:
            if on_slow_path:
                on_slow_path()
            try:
                return self.find_visual(target)
            except Exception as exc:  # noqa: BLE001
                log.warning("Vision lookup failed: %s", exc)
        return None
