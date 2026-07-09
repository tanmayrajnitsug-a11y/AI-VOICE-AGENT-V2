from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class MemoryRecord:
    """A single persisted memory item."""

    text: str
    timestamp: str
    category: str = "general"
    importance: int = 1
    tags: tuple[str, ...] = ()


class MemoryStore(Protocol):
    """Storage interface for future JSON, ChromaDB, or vector-backed memory."""

    def load(self) -> list[MemoryRecord]:
        """Load all memory records from storage."""

    def save(self, memories: list[MemoryRecord]) -> None:
        """Persist all memory records to storage."""


class JsonMemoryStore:
    """JSON-file storage backend for V-ROOM memories."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.logger = logging.getLogger(f"{__name__}.JsonMemoryStore")
        self._ensure_storage()

    def load(self) -> list[MemoryRecord]:
        """Load memory records from the configured JSON file."""
        self._ensure_storage()
        try:
            with self.path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
        except json.JSONDecodeError:
            self.logger.warning("Memory file is invalid JSON; resetting storage.")
            self.save([])
            return []
        except OSError as exc:
            self.logger.error("Could not read memory file: %s", exc)
            return []

        items = payload.get("memories", []) if isinstance(payload, dict) else []
        memories: list[MemoryRecord] = []

        for item in items:
            if not isinstance(item, dict):
                continue

            text = str(item.get("text", "")).strip()
            timestamp = str(item.get("timestamp", "")).strip()
            if text and timestamp:
                memories.append(
                    MemoryRecord(
                        text=text,
                        timestamp=timestamp,
                        category=str(item.get("category", "general")).strip() or "general",
                        importance=self._parse_importance(item.get("importance", 1)),
                        tags=self._parse_tags(item.get("tags", ())),
                    )
                )

        return memories

    def save(self, memories: list[MemoryRecord]) -> None:
        """Persist memory records to the configured JSON file."""
        self._ensure_storage()
        payload = {"memories": [asdict(memory) for memory in memories]}

        try:
            with self.path.open("w", encoding="utf-8") as file:
                json.dump(payload, file, indent=2, ensure_ascii=False)
        except OSError as exc:
            self.logger.error("Could not write memory file: %s", exc)
            raise

    def _ensure_storage(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with self.path.open("w", encoding="utf-8") as file:
                json.dump({"memories": []}, file, indent=2)

    @staticmethod
    def _parse_importance(value: Any) -> int:
        try:
            return min(max(int(value), 1), 10)
        except (TypeError, ValueError):
            return 1

    @staticmethod
    def _parse_tags(value: Any) -> tuple[str, ...]:
        if isinstance(value, str):
            raw_tags = value.split(",")
        elif isinstance(value, list | tuple | set):
            raw_tags = value
        else:
            raw_tags = ()

        tags: list[str] = []
        seen: set[str] = set()
        for tag in raw_tags:
            cleaned = " ".join(str(tag or "").strip().casefold().split())
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                tags.append(cleaned)
        return tuple(tags)


class MemoryManager:
    """
    Persistent memory manager for V-ROOM.

    The public API is intentionally storage-agnostic so vector memory can be
    introduced later without changing callers.
    """

    DEFAULT_MEMORY_PATH = Path(__file__).resolve().parent / "memory" / "memory.json"

    def __init__(self, store: MemoryStore | None = None, memory_path: str | Path | None = None) -> None:
        self.logger = logging.getLogger(f"{__name__}.MemoryManager")
        self.store = store or JsonMemoryStore(Path(memory_path) if memory_path else self.DEFAULT_MEMORY_PATH)

    def remember(
        self,
        text: str,
        category: str = "general",
        importance: int = 1,
        tags: list[str] | tuple[str, ...] | set[str] | str | None = None,
    ) -> str:
        """
        Store a new memory with a timestamp.

        Duplicate memories are ignored using normalized text comparison.
        Category, importance, and tags are optional to preserve compatibility
        with the original remember(text) API.
        """
        cleaned = self._clean_text(text)
        if not cleaned:
            return "I need something meaningful to remember."

        memories = self.store.load()
        normalized = self._normalize(cleaned)

        if any(self._normalize(memory.text) == normalized for memory in memories):
            return "I already remember that."

        memories.append(
            MemoryRecord(
                text=cleaned,
                timestamp=datetime.now(timezone.utc).isoformat(),
                category=self._normalize_category(category),
                importance=self._normalize_importance(importance),
                tags=self._normalize_tags(tags),
            )
        )
        if not self._save_safely(memories):
            return "I could not save that memory."

        return "Memory saved."

    def recall(self, query: str | None = None) -> str:
        """
        Recall stored memories.

        When a query is provided, returns memories containing the query terms.
        Without a query, returns all memories.
        """
        memories = self.store.load()
        if not memories:
            return "I do not have any memories yet."

        if query is None or not self._clean_text(query):
            return self._format_memories(memories)

        normalized_query = self._normalize(query)
        matches = [
            memory for memory in memories
            if normalized_query in self._normalize(memory.text)
        ]

        if not matches:
            return "I could not find a matching memory."

        return self._format_memories(matches)

    def semantic_search(
        self,
        query: str,
        limit: int = 5,
        category: str | None = None,
        tags: list[str] | tuple[str, ...] | set[str] | str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Return memories ranked by semantic-style relevance.

        This lightweight implementation uses token overlap across text,
        category, and tags, with importance as a small ranking boost. The
        method is designed so a vector backend can replace the scorer later
        without changing the public API.
        """
        cleaned_query = self._clean_text(query)
        if not cleaned_query:
            return []

        limit = max(int(limit or 1), 1)
        query_tokens = self._tokenize(cleaned_query)
        category_filter = self._normalize_category(category) if category else ""
        tag_filter = set(self._normalize_tags(tags))
        ranked: list[tuple[float, MemoryRecord]] = []

        for memory in self.store.load():
            if category_filter and memory.category != category_filter:
                continue
            if tag_filter and not tag_filter.intersection(memory.tags):
                continue

            score = self._semantic_score(memory, query_tokens)
            if score > 0:
                ranked.append((score, memory))

        ranked.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                **self._record_to_dict(memory),
                "score": round(score, 4),
            }
            for score, memory in ranked[:limit]
        ]

    def forget(self, text: str) -> str:
        """
        Remove memories that match the provided text.

        Matching is case-insensitive and supports exact text or contained text.
        """
        cleaned = self._clean_text(text)
        if not cleaned:
            return "Tell me what memory to forget."

        memories = self.store.load()
        if not memories:
            return "There is nothing to forget."

        normalized_target = self._normalize(cleaned)
        kept = [
            memory for memory in memories
            if (
                normalized_target != self._normalize(memory.text)
                and normalized_target not in self._normalize(memory.text)
            )
        ]

        removed_count = len(memories) - len(kept)
        if removed_count == 0:
            return "I could not find that memory."

        if not self._save_safely(kept):
            return "I could not update memory storage."

        if removed_count == 1:
            return "Memory forgotten."
        return f"{removed_count} memories forgotten."

    def clear_memory(self) -> str:
        """Remove every stored memory."""
        if not self._save_safely([]):
            return "I could not clear memory storage."
        return "All memories cleared."

    def list_memories(self) -> list[dict[str, Any]]:
        """Return all memories as serializable dictionaries."""
        return [self._record_to_dict(memory) for memory in self.store.load()]

    def _save_safely(self, memories: list[MemoryRecord]) -> bool:
        try:
            self.store.save(memories)
            return True
        except OSError:
            return False

    @staticmethod
    def _format_memories(memories: list[MemoryRecord]) -> str:
        lines = [f"{index}. {memory.text}" for index, memory in enumerate(memories, start=1)]
        return "\n".join(lines)

    @staticmethod
    def _record_to_dict(memory: MemoryRecord) -> dict[str, Any]:
        data = asdict(memory)
        data["tags"] = list(memory.tags)
        return data

    @classmethod
    def _semantic_score(cls, memory: MemoryRecord, query_tokens: set[str]) -> float:
        memory_tokens = cls._tokenize(
            f"{memory.text} {memory.category} {' '.join(memory.tags)}"
        )
        if not query_tokens or not memory_tokens:
            return 0.0

        overlap = query_tokens.intersection(memory_tokens)
        if not overlap:
            return 0.0

        coverage = len(overlap) / len(query_tokens)
        precision = len(overlap) / len(memory_tokens)
        importance_boost = memory.importance / 50
        tag_boost = 0.1 if overlap.intersection(memory.tags) else 0.0
        category_boost = 0.1 if memory.category in query_tokens else 0.0
        return coverage + precision + importance_boost + tag_boost + category_boost

    @staticmethod
    def _clean_text(text: Any) -> str:
        return " ".join(str(text or "").strip().split())

    @classmethod
    def _normalize(cls, text: Any) -> str:
        return cls._clean_text(text).casefold()

    @classmethod
    def _normalize_category(cls, category: Any) -> str:
        return cls._normalize(category) or "general"

    @staticmethod
    def _normalize_importance(importance: Any) -> int:
        try:
            return min(max(int(importance), 1), 10)
        except (TypeError, ValueError):
            return 1

    @classmethod
    def _normalize_tags(cls, tags: Any) -> tuple[str, ...]:
        if tags is None:
            return ()
        if isinstance(tags, str):
            raw_tags = tags.split(",")
        elif isinstance(tags, list | tuple | set):
            raw_tags = tags
        else:
            raw_tags = (tags,)

        normalized_tags: list[str] = []
        seen: set[str] = set()
        for tag in raw_tags:
            normalized = cls._normalize(tag)
            if normalized and normalized not in seen:
                seen.add(normalized)
                normalized_tags.append(normalized)
        return tuple(normalized_tags)

    @classmethod
    def _tokenize(cls, text: Any) -> set[str]:
        return {
            token
            for token in re.findall(r"[a-z0-9+#]+", cls._normalize(text))
            if len(token) > 1
        }
