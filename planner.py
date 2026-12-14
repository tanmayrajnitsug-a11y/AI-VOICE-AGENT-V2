"""
Turns a spoken/typed command into a Plan: an intent plus the steps to run.

Rules are ordered regular expressions — fast, offline and predictable.
Anything that is not a clear command falls through to a chat reply.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import config


class Intent(str, Enum):
    OPEN = "open"
    SEARCH = "search"
    MEMORY = "memory"
    VISION = "vision"
    AUTOMATION = "automation"
    SYSTEM = "system"
    CHAT = "chat"


@dataclass(frozen=True)
class Step:
    tool: str
    action: str
    params: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        detail = ", ".join(f"{k}={v}" for k, v in self.params.items() if v not in ("", None))
        return f"{self.tool}.{self.action}({detail})"


@dataclass(frozen=True)
class Plan:
    command: str
    intent: Intent
    steps: tuple[Step, ...]
    reason: str
    confidence: float = 0.9

    def describe(self) -> str:
        return " → ".join(step.describe() for step in self.steps)


# ── Text helpers ─────────────────────────────────────────────────────────────
_FILLER = re.compile(
    r"^(?:(?:hey |ok |okay )?(?:v ?-?room|room)[, ]+)?"
    r"(?:(?:please|kindly|just|now|can you|could you|would you|will you|i want you to|i want to|"
    r"i'd like to|let's|lets)\s+)*",
    re.I,
)


def clean_command(text: str) -> str:
    """Trim whitespace, trailing punctuation and polite filler words."""
    text = re.sub(r"\s+", " ", text or "").strip()
    text = text.strip(" .!?,;:\"'")
    text = _FILLER.sub("", text).strip()
    text = re.sub(r"\s+please$", "", text, flags=re.I)
    return text.strip(" .!?,")




# Apps the user can name. Spoken variants map onto one canonical key.
APP_ALIASES: dict[str, str] = {
    "chrome": "google", "google chrome": "google", "browser": "google", "google": "google",
    "youtube": "youtube", "you tube": "youtube",
    "chatgpt": "chatgpt", "chat gpt": "chatgpt", "chat g p t": "chatgpt", "gpt": "chatgpt",
    "gmail": "gmail", "mail": "gmail", "email": "gmail",
    "github": "github", "git hub": "github",
    "spotify": "spotify", "netflix": "netflix", "instagram": "instagram",
    "whatsapp": "whatsapp", "whats app": "whatsapp", "linkedin": "linkedin", "linked in": "linkedin",
    "twitter": "twitter", "x": "twitter", "maps": "maps", "google maps": "maps",
    "amazon": "amazon", "wikipedia": "wikipedia", "reddit": "reddit", "claude": "claude",
    "notepad": "notepad", "calculator": "calculator", "calc": "calculator", "paint": "paint",
    "file explorer": "explorer", "explorer": "explorer", "files": "explorer",
    "settings": "settings", "task manager": "taskmanager",
}
_APP_PATTERN = "|".join(sorted((re.escape(a) for a in APP_ALIASES), key=len, reverse=True))


def resolve_app(name: str) -> str:
    raw = name.strip().casefold()
    if re.fullmatch(r"[\w-]+(?:\.[\w-]+)+(?:/\S*)?", raw):
        return raw  # a website address such as example.com
    key =" ".join(name.casefold().replace(".", " ").split())
    key = re.sub(r"^(the|my)\s+", "", key)
    key = re.sub(r"\s+(app|website|site|tab|application)$", "", key)
    return APP_ALIASES.get(key, key)


# ── Rules ────────────────────────────────────────────────────────────────────
Builder = Callable[[re.Match, str], Plan]
_RULES: list[tuple[re.Pattern, Builder]] = []


def rule(pattern: str) -> Callable[[Builder], Builder]:
    def wrap(fn: Builder) -> Builder:
        _RULES.append((re.compile(pattern, re.I), fn))
        return fn

    return wrap


def _plan(command: str, intent: Intent, reason: str, *steps: Step, confidence: float = 0.92) -> Plan:
    return Plan(command=command, intent=intent, steps=tuple(steps), reason=reason, confidence=confidence)


# System ----------------------------------------------------------------------
_EXIT = "|".join(re.escape(w) for w in config.EXIT_WORDS)


@rule(rf"^(?:{_EXIT})(?: the room| now)?$|^(?:close|collapse|end) (?:the )?room$")
def _exit(m, cmd):
    return _plan(cmd, Intent.SYSTEM, "Exit command.", Step("system", "exit"))


@rule(r"^(?:system )?status$|^are you (?:online|there|working)$|^(?:run )?(?:a )?system check$")
def _status(m, cmd):
    return _plan(cmd, Intent.SYSTEM, "Status check.", Step("system", "status"))


@rule(r"^what(?:'s| is) the time$|^what time is it$|^(?:tell me )?the time$|^current time$")
def _time(m, cmd):
    return _plan(cmd, Intent.SYSTEM, "Time question.", Step("system", "time"))


@rule(r"^what(?:'s| is) (?:the |today's )?date(?: today)?$|^what day is (?:it|today)$")
def _date(m, cmd):
    return _plan(cmd, Intent.SYSTEM, "Date question.", Step("system", "date"))


@rule(r"^(?:stop|stop talking|be quiet|shut up|cancel|never ?mind)$")
def _stop(m, cmd):
    return _plan(cmd, Intent.SYSTEM, "Stop.", Step("system", "stop"))


# Memory ----------------------------------------------------------------------
@rule(r"^(?:clear|delete|erase|wipe) (?:all )?(?:of )?(?:your |my )?memor(?:y|ies)$|^forget everything$")
def _mem_clear(m, cmd):
    return _plan(cmd, Intent.MEMORY, "Clear memory.", Step("memory", "clear"))


@rule(r"^forget (?:that |about )?(?P<text>.+)$")
def _mem_forget(m, cmd):
    return _plan(cmd, Intent.MEMORY, "Forget a memory.", Step("memory", "forget", {"text": m["text"]}))


@rule(
    r"^(?:what do you (?:remember|know about me)|what(?:'s| is) in (?:your )?memory|"
    r"(?:list|show)(?: me)? (?:your |my )?memor(?:y|ies)|my memories|what have i told you)$"
)
def _mem_list(m, cmd):
    return _plan(cmd, Intent.MEMORY, "List memories.", Step("memory", "recall", {"query": ""}))


@rule(
    r"^(?:do you remember|recall|what did i (?:say|tell you) about|what do you (?:remember|know) about)"
    r" (?P<query>.+)$"
)
def _mem_recall(m, cmd):
    return _plan(cmd, Intent.MEMORY, "Recall a memory.", Step("memory", "recall", {"query": m["query"]}))


@rule(r"^(?:remember|note|make a note|note down|keep in mind|don't forget)(?: that| this)?[:,]? (?P<text>.+)$")
def _mem_save(m, cmd):
    return _plan(cmd, Intent.MEMORY, "Save a memory.", Step("memory", "save", {"text": m["text"]}))


# Vision ----------------------------------------------------------------------
@rule(r"^(?:take|grab|capture|save) (?:a )?screen ?shot$")
def _screenshot(m, cmd):
    return _plan(cmd, Intent.VISION, "Save a screenshot.", Step("vision", "screenshot"))


@rule(
    r"(?:(?<!full )\bscreen\b|\bscreenshot\b|what am i looking at|what(?:'s| is) this (?:error|page|window)|"
    r"read (?:this|the text|it)(?: for me| out| aloud)?$|look at (?:this|that|my))"
)
def _vision(m, cmd):
    return _plan(cmd, Intent.VISION, "Screen question.", Step("vision", "analyze", {"question": cmd}))


# Browser ---------------------------------------------------------------------
def _search_plan(cmd: str, query: str, app: str = "") -> Plan:
    query = query.strip(" .,?")
    app = resolve_app(app) if app else ""
    return _plan(cmd, Intent.SEARCH, f"Search on {app or 'current site'}.",
                 Step("browser", "search", {"query": query, "app": app}))


@rule(
    rf"^(?:open|launch|go to|start) (?:the )?(?P<app>{_APP_PATTERN})(?: app| website)? "
    r"and (?:search|look up|find|play|ask|type)(?: for| about)? (?P<query>.+)$"
)
def _open_and_search(m, cmd):
    return _search_plan(cmd, m["query"], m["app"])


@rule(
    rf"^(?:search|look up|find|google)(?: for| about)? (?P<query>.+?) (?:on|in|using) (?:the )?(?P<app>{_APP_PATTERN})$"
)
def _search_on(m, cmd):
    return _search_plan(cmd, m["query"], m["app"])


@rule(rf"^(?:search|look up)(?: on| in)? (?P<app>youtube|google|chatgpt|chat gpt|amazon|wikipedia|github|spotify)(?: for)? (?P<query>.+)$")
def _search_app_first(m, cmd):
    return _search_plan(cmd, m["query"], m["app"])


@rule(r"^(?:play|watch|put on) (?P<query>.+?)(?: on youtube)?$")
def _play(m, cmd):
    return _search_plan(cmd, m["query"], "youtube")


@rule(r"^ask (?:chat ?gpt|gpt)(?: about| to)? (?P<query>.+)$")
def _ask_chatgpt(m, cmd):
    return _search_plan(cmd, m["query"], "chatgpt")


@rule(r"^(?:search|google|look up)(?: for| about)? (?P<query>.+)$")
def _search(m, cmd):
    return _search_plan(cmd, m["query"])




# Automation ------------------------------------------------------------------
def _auto(cmd: str, op: str, **params) -> Plan:
    return _plan(cmd, Intent.AUTOMATION, f"Desktop action: {op}.", Step("automation", op, params))


@rule(r"^(?:type|type in)(?: out)?(?: the text)?[:,]? (?P<text>.+)$")
def _type(m, cmd):
    return _auto(cmd, "type", text=m["text"])


@rule(r"^(?:press|hit|push|tap)(?: on)?(?: the)? (?P<target>.+?) (?P<what>button|link|icon|tab|option|menu|checkbox)$")
def _press_named(m, cmd):
    key_words = {"enter", "escape", "esc", "space", "tab", "shift", "ctrl", "control", "alt", "windows", "delete", "backspace"}
    if m["target"].casefold() in key_words and m["what"] == "button":
        return _auto(cmd, "press", keys=m["target"])
    return _auto(cmd, "click_on", target=f"{m['target']} {m['what']}", kind="left")


@rule(r"^(?:press|hit|push)(?: the)? (?P<keys>[\w +-]+?)(?: key| button)?$")
def _press(m, cmd):
    return _auto(cmd, "press", keys=m["keys"])


@rule(r"^scroll (?P<dir>up|down)(?P<more> a lot| more| fast)?$")
def _scroll(m, cmd):
    return _auto(cmd, "scroll", direction=m["dir"], amount=3 if m["more"] else 1)


@rule(r"^(?P<kind>double |right |left )?click(?: here| it| that)?$")
def _click(m, cmd):
    return _auto(cmd, "click", kind=(m["kind"] or "left").strip())


_SIMPLE_AUTOMATION = {
    r"copy(?: that| this| it)?": "copy",
    r"paste(?: it| that)?": "paste",
    r"cut(?: that| this| it)?": "cut",
    r"select all": "select_all",
    r"undo(?: that)?": "undo",
    r"redo(?: that)?": "redo",
    r"minimi[sz]e(?: (?:the |this )?window| it| this)?": "minimize",
    r"maximi[sz]e(?: (?:the |this )?window| it| this)?": "maximize",
    r"(?:close|shut) (?:this |the )?tab": "close_tab",
    r"(?:open )?(?:a )?new tab": "new_tab",
    r"switch (?:window|windows|app|apps|tab)": "switch_window",
    r"(?:next|switch to next) tab": "next_tab",
    r"(?:previous|last) tab": "prev_tab",
    r"go back": "back",
    r"go forward": "forward",
    r"(?:refresh|reload)(?: (?:the |this )?page)?": "refresh",
    r"(?:turn )?(?:the )?volume up|louder|increase (?:the )?volume": "volume_up",
    r"(?:turn )?(?:the )?volume down|quieter|decrease (?:the )?volume": "volume_down",
    r"(?:un)?mute(?: the)?(?: volume| sound| audio)?": "mute",
    r"(?:pause|resume)(?: the)?(?: video| music| song)?": "play_pause",
    r"(?:show|go to) (?:the )?desktop": "show_desktop",
    r"(?:full ?screen|toggle full ?screen)": "fullscreen",
}
for _pattern, _op in _SIMPLE_AUTOMATION.items():
    rule(rf"^(?:{_pattern})$")(lambda m, cmd, _op=_op: _auto(cmd, _op))

# Click things and control windows by name ---------------------------------
@rule(r"^(?P<kind>double[ -]|right[ -]|left )?(?:click|tap|select)(?: on)? (?:the )?(?P<target>.+)$")
def _click_on(m, cmd):
    kind = (m["kind"] or "left").strip(" -")
    return _auto(cmd, "click_on", target=m["target"], kind=kind)


def _window(cmd: str, op: str, name: str) -> Plan:
    name = re.sub(r"\s+(?:window|app|application)$", "", name.strip(), flags=re.I)
    return _plan(cmd, Intent.AUTOMATION, f"Window {op}: {name}.", Step("window", op, {"name": name}))


@rule(r"^(?:switch|change|jump|flip) (?:over )?to (?:the |my )?(?P<name>.+)$|^(?:go to|bring up|show) (?:the |my )?(?P<name2>.+?) (?:window|app)$")
def _switch(m, cmd):
    return _window(cmd, "focus", m["name"] or m["name2"])


@rule(r"^(?:close|quit|exit|kill) (?:the |my )?(?P<name>.+?)(?: window| app| application)?$")
def _close(m, cmd):
    return _window(cmd, "close", m["name"])


@rule(r"^minimi[sz]e (?:the |my )?(?P<name>.+)$")
def _minimize_named(m, cmd):
    return _window(cmd, "minimize", m["name"])


@rule(r"^maximi[sz]e (?:the |my )?(?P<name>.+)$")
def _maximize_named(m, cmd):
    return _window(cmd, "maximize", m["name"])


@rule(r"^(?:what|which) (?:windows|apps) (?:are )?(?:open|running)$|^list (?:the )?(?:open )?windows$")
def _list_windows(m, cmd):
    return _plan(cmd, Intent.AUTOMATION, "List open windows.", Step("window", "list", {}))


# Generic "open X" goes last so automation phrases like "open new tab" win.
@rule(r"^(?:open|launch|go to|start|bring up|show me) (?:the |my )?(?P<app>[\w .'-]+?)(?: app| website| site)?$")
def _open(m, cmd):
    app = resolve_app(m["app"])
    return _plan(cmd, Intent.OPEN, f"Open {app}.", Step("browser", "open", {"app": app}))


# ── Planner ──────────────────────────────────────────────────────────────────
class TaskPlanner:
    """Matches a command against the ordered rules; falls back to chat."""

    def __init__(self) -> None:
        self.last_plan: Plan | None = None

    def plan(self, command: str) -> Plan:
        cleaned = clean_command(command)
        result: Plan | None = None
        if cleaned:
            for pattern, builder in _RULES:
                match = pattern.search(cleaned)
                if match:
                    result = builder(match, cleaned)
                    break
        if result is None:
            result = _plan(
                cleaned or command,
                Intent.CHAT,
                "No command matched — conversational reply.",
                Step("chat", "respond", {"message": cleaned or command}),
                confidence=0.6,
            )
        self.last_plan = result
        return result
