"""Long-term memory for V-ROOM, stored as JSON on disk."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config

log = logging.getLogger("vroom.memory")

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "my", "me", "i", "to", "of", "and", "or", "in", "on",
    "at", "for", "that", "this", "it", "about", "what", "do", "you", "your", "be", "have", "has",
}


@dataclass
class MemoryRecord:
    text: str
    timestamp: str
    category: str = "general"
    importance: int = 1
    tags: list[str] = field(default_factory=list)


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9+#']+", text.casefold()) if len(t) > 1 and t not in _STOPWORDS}


def _norm(text: str) -> str:
    return " ".join(str(text or "").split()).casefold()


class MemoryManager:
    """Thread-safe memory with an in-RAM cache and atomic writes."""

    def __init__(self, path: str | Path = config.MEMORY_FILE) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._items: list[MemoryRecord] = self._load()

    # ── storage ───────────────────────────────────────────────────────────
    def _load(self) -> list[MemoryRecord]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            return []
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8") or "{}")
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("Memory file unreadable (%s); starting empty and keeping a backup.", exc)
            try:
                self.path.replace(self.path.with_suffix(".corrupt.json"))
            except OSError:
                pass
            return []

        items = []
        for raw in payload.get("memories", []) if isinstance(payload, dict) else []:
            if isinstance(raw, dict) and str(raw.get("text", "")).strip():
                items.append(
                    MemoryRecord(
                        text=str(raw["text"]).strip(),
                        timestamp=str(raw.get("timestamp") or datetime.now(timezone.utc).isoformat()),
                        category=str(raw.get("category") or "general"),
                        importance=int(raw.get("importance") or 1),
                        tags=[str(t) for t in raw.get("tags") or []],
                    )
                )
        return items

    def _save(self) -> bool:
        tmp = self.path.with_suffix(".tmp")
        try:
            tmp.write_text(
                json.dumps({"memories": [asdict(m) for m in self._items]}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp, self.path)  # atomic: never leaves a half-written file
            return True
        except OSError as exc:
            log.error("Could not save memory: %s", exc)
            return False

    # ── public API ────────────────────────────────────────────────────────
    @property
    def count(self) -> int:
        return len(self._items)

    def remember(self, text: str, category: str = "general", importance: int = 1, tags: list[str] | None = None) -> str:
        cleaned = " ".join(str(text or "").split()).strip(" .")
        if len(cleaned) < 2:
            return "Tell me what to remember."
        with self._lock:
            if any(_norm(m.text) == _norm(cleaned) for m in self._items):
                return "I already remember that."
            self._items.append(
                MemoryRecord(
                    text=cleaned,
                    timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    category=category or "general",
                    importance=max(1, min(10, int(importance))),
                    tags=list(tags or []),
                )
            )
            if not self._save():
                self._items.pop()
                return "I couldn't save that memory."
        return f"Got it. I'll remember that {cleaned}."

    def search(self, query: str, limit: int = 5) -> list[MemoryRecord]:
        """Rank memories by word overlap with the query (plus importance)."""
        q = _tokens(query)
        if not q:
            return []
        scored = []
        with self._lock:
            for m in self._items:
                words = _tokens(f"{m.text} {m.category} {' '.join(m.tags)}")
                overlap = q & words
                if overlap:
                    score = len(overlap) / len(q) + len(overlap) / max(len(words), 1) + m.importance / 50
                    scored.append((score, m))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [m for _, m in scored[:limit]]

    def recall(self, query: str | None = None) -> str:
        with self._lock:
            if not self._items:
                return "I don't have any memories yet."
            if not query or not query.strip():
                items = self._items[-10:]
                prefix = "Here's what I remember: " if len(self._items) <= 10 else "Your latest memories: "
                return prefix + "; ".join(m.text for m in items) + "."
        matches = self.search(query, limit=3)
        if not matches:
            return f"I don't remember anything about {query}."
        return "; ".join(m.text for m in matches) + "."

    def forget(self, text: str) -> str:
        target = _norm(text).strip(" .")
        if not target:
            return "Tell me what to forget."
        with self._lock:
            keep = [m for m in self._items if target not in _norm(m.text)]
            if len(keep) == len(self._items):
                best = self.search(target, limit=1)
                if not best:
                    return "I couldn't find that memory."
                keep = [m for m in self._items if m is not best[0]]
            removed = len(self._items) - len(keep)
            old = self._items
            self._items = keep
            if not self._save():
                self._items = old
                return "I couldn't update my memory."
        return "Forgotten." if removed == 1 else f"Forgot {removed} memories."

    def clear_memory(self) -> str:
        with self._lock:
            old, self._items = self._items, []
            if not self._save():
                self._items = old
                return "I couldn't clear my memory."
        return "All memories cleared."

    def list_memories(self) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(m) for m in self._items]

    def context_for(self, query: str, limit: int = 4) -> str:
        """Memories worth telling the chat model about for this message."""
        with self._lock:
            if not self._items:
                return ""
            if len(self._items) <= limit:
                picked = list(self._items)
            else:
                picked = self.search(query, limit=limit) or self._items[-2:]
        return "\n".join(f"- {m.text}" for m in picked)
