"""Chooses which model (and generation settings) answers a conversational request."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import config


@dataclass(frozen=True)
class Route:
    task_type: str
    model: str
    temperature: float
    max_tokens: int
    latency: str
    system_hint: str
    keywords: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class RoutingDecision:
    task_type: str
    model: str
    temperature: float
    max_tokens: int
    estimated_latency: str
    confidence: float
    reason: str
    system_hint: str = ""
    matched_keywords: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict:
        return {
            "task_type": self.task_type,
            "model": self.model,
            "confidence": self.confidence,
            "estimated_latency": self.estimated_latency,
            "reason": self.reason,
            "keywords": list(self.matched_keywords),
        }


_ROUTES: tuple[Route, ...] = (
    Route(
        task_type="coding",
        model=config.SMART_MODEL,
        temperature=0.2,
        max_tokens=2048,
        latency="medium",
        system_hint=(
            "This is a coding request. Give a one or two sentence spoken explanation, "
            "then put any code in a single fenced markdown code block."
        ),
        keywords=(
            ("write python", 9), ("debug", 6), ("fix error", 7), ("fix this code", 8),
            ("python", 5), ("javascript", 5), ("typescript", 5), ("c\\+\\+", 5), ("java", 4),
            ("react", 4), ("sql", 4), ("html", 4), ("css", 4), ("function", 3), ("code", 4),
            ("program", 3), ("script", 3), ("exception", 4), ("bug", 4), ("regex", 5), ("api", 2),
        ),
    ),
    Route(
        task_type="reasoning",
        model=config.SMART_MODEL,
        temperature=0.3,
        max_tokens=1024,
        latency="medium",
        system_hint="Think it through carefully, but say only the conclusion and the key reason.",
        keywords=(
            ("pros and cons", 7), ("trade ?offs?", 7), ("compare", 5), ("difference between", 6),
            ("solve", 5), ("calculate", 5), ("math", 5), ("equation", 6), ("explain", 3),
            ("why", 3), ("analy[sz]e", 4), ("strategy", 4), ("algorithm", 5), ("should i", 4),
            ("how does", 3), ("plan", 3),
        ),
    ),
    Route(
        task_type="creative",
        model=config.SMART_MODEL,
        temperature=0.9,
        max_tokens=1024,
        latency="medium",
        system_hint="This is a creative request. Be vivid but keep it short enough to say aloud.",
        keywords=(
            ("poem", 7), ("story", 6), ("song", 5), ("lyrics", 5), ("rap", 5), ("joke", 5),
            ("speech", 5), ("caption", 5), ("brainstorm", 6), ("ideas? for", 4), ("rewrite", 4),
            ("write me", 4), ("slogan", 5), ("name ideas", 5),
        ),
    ),
)

_CONVERSATION = Route(
    task_type="conversation",
    model=config.FAST_MODEL,
    temperature=0.7,
    max_tokens=400,
    latency="very_low",
    system_hint="",
)

_COMPILED = tuple(
    (route, tuple((re.compile(rf"(?<!\w){kw}(?!\w)", re.I), kw.replace("\\", ""), w) for kw, w in route.keywords))
    for route in _ROUTES
)


class ModelRouter:
    """Keyword-weighted router; falls back to the fast conversational model."""

    THRESHOLD = 4.0

    def __init__(self) -> None:
        self.last: RoutingDecision | None = None
        self.requests = 0

    def route(self, command: str) -> RoutingDecision:
        best: tuple[float, Route, tuple[str, ...]] = (0.0, _CONVERSATION, ())
        for route, rules in _COMPILED:
            matched = tuple(label for pattern, label, _ in rules if pattern.search(command))
            score = sum(w for pattern, _, w in rules if pattern.search(command))
            if score > best[0]:
                best = (score, route, matched)

        score, route, matched = best
        if score < self.THRESHOLD:
            route, matched = _CONVERSATION, ()
            confidence = 0.6
            reason = "General conversation — fast model."
        else:
            confidence = round(min(0.99, 0.55 + score / (score + 10) * 0.45), 2)
            reason = f"{route.task_type.title()} request — smart model."

        decision = RoutingDecision(
            task_type=route.task_type,
            model=route.model,
            temperature=route.temperature,
            max_tokens=route.max_tokens,
            estimated_latency=route.latency,
            confidence=confidence,
            reason=reason,
            system_hint=route.system_hint,
            matched_keywords=matched,
        )
        self.last = decision
        self.requests += 1
        return decision

    @staticmethod
    def fixed(task_type: str, model: str = "rule engine", latency: str = "instant", reason: str = "") -> RoutingDecision:
        """Decision record for non-LLM tasks so the UI can still show what happened."""
        return RoutingDecision(
            task_type=task_type,
            model=model,
            temperature=0.0,
            max_tokens=0,
            estimated_latency=latency,
            confidence=0.95,
            reason=reason or f"{task_type.replace('_', ' ').title()} command.",
        )
