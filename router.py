from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar, Literal, Pattern


LatencyTier = Literal["very_low", "low", "medium", "high"]


class TaskType(str, Enum):
    """Supported V-ROOM task classifications."""

    QUICK_COMMAND = "quick_command"
    CODING = "coding"
    REASONING = "reasoning"
    CREATIVE = "creative"
    BROWSER = "browser"
    AUTOMATION = "automation"
    MEMORY = "memory"
    VISION = "vision"
    CONVERSATION = "conversation"


@dataclass(frozen=True)
class KeywordRule:
    """Weighted keyword or phrase used by the routing scorer."""

    text: str
    weight: float = 1.0
    boost: float = 0.0
    negative: bool = False


@dataclass(frozen=True)
class CompiledKeywordRule:
    """Precompiled representation of a keyword rule."""

    source: KeywordRule
    pattern: Pattern[str]


@dataclass(frozen=True)
class RouteConfig:
    """Configuration that maps a classified task to model settings."""

    task_type: TaskType
    model: str
    reason: str
    temperature: float
    max_tokens: int
    estimated_latency: LatencyTier
    priority: int
    keywords: tuple[KeywordRule, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class RouteScore:
    """Internal score result for a route."""

    route: RouteConfig
    score: float
    possible_score: float
    matched_keywords: tuple[str, ...]
    negative_keywords: tuple[str, ...]


@dataclass(frozen=True)
class RoutingDecision:
    """Full model routing decision for a V-ROOM command."""

    task_type: str
    model: str
    reason: str
    confidence: float
    temperature: float
    max_tokens: int
    estimated_latency: LatencyTier
    matched_keywords: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class RoutingStatistics:
    """Mutable aggregate metrics for router usage."""

    number_of_requests: int = 0
    task_counts: dict[str, int] = field(default_factory=dict)
    confidence_total: float = 0.0
    last_selected_model: str = ""
    last_task: str = ""

    @property
    def average_confidence(self) -> float:
        if self.number_of_requests == 0:
            return 0.0
        return round(self.confidence_total / self.number_of_requests, 4)


class ModelRouter:
    """
    Production-oriented, data-driven model router for V-ROOM.

    The router first classifies the task and then selects the configured model
    and generation settings for that task. Existing callers can keep using
    select_model() and get_reason().
    """

    QUICK_MODEL: ClassVar[str] = "llama-3.1-8b-instant"
    ADVANCED_MODEL: ClassVar[str] = "llama-3.3-70b-versatile"
    VISION_MODEL: ClassVar[str] = "llama-3.2-90b-vision-preview"

    DEFAULT_CONFIDENCE: ClassVar[float] = 0.48
    _LOGGER: ClassVar[logging.Logger] = logging.getLogger(__name__)

    ROUTES: ClassVar[dict[TaskType, RouteConfig]] = {
        TaskType.QUICK_COMMAND: RouteConfig(
            task_type=TaskType.QUICK_COMMAND,
            model=QUICK_MODEL,
            reason="Quick command keywords detected.",
            temperature=0.2,
            max_tokens=256,
            estimated_latency="very_low",
            priority=80,
            keywords=(
                KeywordRule("open chrome", 6),
                KeywordRule("open google", 6),
                KeywordRule("search youtube", 6),
                KeywordRule("open youtube", 6),
                KeywordRule("open chatgpt", 6),
                KeywordRule("open chat gpt", 6),
                KeywordRule("close room", 7),
                KeywordRule("exit", 8),
                KeywordRule("quit", 8),
                KeywordRule("stop", 4),
                KeywordRule("open", 1),
                KeywordRule("search", 1),
                KeywordRule("launch", 2),
            ),
        ),
        TaskType.CODING: RouteConfig(
            task_type=TaskType.CODING,
            model=ADVANCED_MODEL,
            reason="Coding keywords detected.",
            temperature=0.25,
            max_tokens=2048,
            estimated_latency="medium",
            priority=70,
            keywords=(
                KeywordRule("write python", 9, boost=1),
                KeywordRule("debug code", 9, boost=1),
                KeywordRule("fix error", 7),
                KeywordRule("python", 5),
                KeywordRule("javascript", 5),
                KeywordRule("typescript", 5),
                KeywordRule("c++", 5),
                KeywordRule("cpp", 4),
                KeywordRule("c#", 5),
                KeywordRule("java", 4),
                KeywordRule("react", 4),
                KeywordRule("sql", 4),
                KeywordRule("api", 3),
                KeywordRule("function", 3),
                KeywordRule("class", 3),
                KeywordRule("debug", 5),
                KeywordRule("code", 4),
                KeywordRule("program", 3),
                KeywordRule("script", 3),
                KeywordRule("exception", 4),
                KeywordRule("bug", 4),
                KeywordRule("poem", 4, negative=True),
                KeywordRule("story", 3, negative=True),
            ),
        ),
        TaskType.VISION: RouteConfig(
            task_type=TaskType.VISION,
            model=VISION_MODEL,
            reason="Vision keywords detected.",
            temperature=0.2,
            max_tokens=1024,
            estimated_latency="high",
            priority=100,
            keywords=(
                KeywordRule("what is on my screen", 10, boost=2),
                KeywordRule("what's on my screen", 10, boost=2),
                KeywordRule("analyze screenshot", 10, boost=2),
                KeywordRule("describe image", 8),
                KeywordRule("read image", 8),
                KeywordRule("look at", 5),
                KeywordRule("see this", 5),
                KeywordRule("screenshot", 8),
                KeywordRule("screen", 6),
                KeywordRule("image", 6),
                KeywordRule("photo", 5),
                KeywordRule("picture", 5),
                KeywordRule("vision", 5),
            ),
        ),
        TaskType.REASONING: RouteConfig(
            task_type=TaskType.REASONING,
            model=ADVANCED_MODEL,
            reason="Complex reasoning keywords detected.",
            temperature=0.35,
            max_tokens=2048,
            estimated_latency="medium",
            priority=50,
            keywords=(
                KeywordRule("quantum mechanics", 9),
                KeywordRule("compare databases", 9),
                KeywordRule("solve math", 9),
                KeywordRule("pros and cons", 7),
                KeywordRule("tradeoffs", 7),
                KeywordRule("explain", 4),
                KeywordRule("compare", 4),
                KeywordRule("solve", 4),
                KeywordRule("math", 5),
                KeywordRule("analyze", 4),
                KeywordRule("architecture", 5),
                KeywordRule("database", 4),
                KeywordRule("databases", 4),
                KeywordRule("algorithm", 5),
                KeywordRule("strategy", 4),
                KeywordRule("why", 3),
            ),
        ),
        TaskType.CREATIVE: RouteConfig(
            task_type=TaskType.CREATIVE,
            model=ADVANCED_MODEL,
            reason="Creative task keywords detected.",
            temperature=0.85,
            max_tokens=1536,
            estimated_latency="medium",
            priority=45,
            keywords=(
                KeywordRule("write poem", 9, boost=1),
                KeywordRule("write story", 8),
                KeywordRule("write speech", 8),
                KeywordRule("brainstorm ideas", 7),
                KeywordRule("poem", 6),
                KeywordRule("story", 6),
                KeywordRule("speech", 6),
                KeywordRule("song", 5),
                KeywordRule("rap", 5),
                KeywordRule("creative", 5),
                KeywordRule("caption", 4),
                KeywordRule("rewrite", 4),
                KeywordRule("draft", 4),
                KeywordRule("debug", 4, negative=True),
                KeywordRule("error", 3, negative=True),
            ),
        ),
        TaskType.BROWSER: RouteConfig(
            task_type=TaskType.BROWSER,
            model=QUICK_MODEL,
            reason="Browser navigation keywords detected.",
            temperature=0.2,
            max_tokens=384,
            estimated_latency="very_low",
            priority=40,
            keywords=(
                KeywordRule("open website", 6),
                KeywordRule("search for", 5),
                KeywordRule("search on youtube", 7),
                KeywordRule("browser", 4),
                KeywordRule("chrome", 4),
                KeywordRule("google", 4),
                KeywordRule("youtube", 4),
                KeywordRule("chatgpt", 4),
                KeywordRule("chat gpt", 4),
                KeywordRule("website", 4),
                KeywordRule("tab", 3),
                KeywordRule("url", 3),
            ),
        ),
        TaskType.AUTOMATION: RouteConfig(
            task_type=TaskType.AUTOMATION,
            model=QUICK_MODEL,
            reason="Automation keywords detected.",
            temperature=0.2,
            max_tokens=512,
            estimated_latency="low",
            priority=60,
            keywords=(
                KeywordRule("click", 5),
                KeywordRule("type", 4),
                KeywordRule("press", 4),
                KeywordRule("scroll", 4),
                KeywordRule("copy", 3),
                KeywordRule("paste", 3),
                KeywordRule("minimize", 4),
                KeywordRule("maximize", 4),
                KeywordRule("window", 3),
                KeywordRule("desktop", 3),
                KeywordRule("automate", 6),
            ),
        ),
        TaskType.MEMORY: RouteConfig(
            task_type=TaskType.MEMORY,
            model=ADVANCED_MODEL,
            reason="Memory keywords detected.",
            temperature=0.3,
            max_tokens=1024,
            estimated_latency="medium",
            priority=55,
            keywords=(
                KeywordRule("remember that", 9),
                KeywordRule("remember this", 9),
                KeywordRule("what did i say", 8),
                KeywordRule("what did you remember", 8),
                KeywordRule("forget", 6),
                KeywordRule("memory", 6),
                KeywordRule("remember", 5),
                KeywordRule("recall", 5),
                KeywordRule("note", 4),
                KeywordRule("notes", 4),
            ),
        ),
        TaskType.CONVERSATION: RouteConfig(
            task_type=TaskType.CONVERSATION,
            model=QUICK_MODEL,
            reason="General conversation fallback selected.",
            temperature=0.7,
            max_tokens=768,
            estimated_latency="low",
            priority=0,
            keywords=(
                KeywordRule("hello", 3),
                KeywordRule("hi", 3),
                KeywordRule("hey", 3),
                KeywordRule("how are you", 5),
                KeywordRule("what are you", 4),
                KeywordRule("tell me", 3),
                KeywordRule("thanks", 3),
                KeywordRule("thank you", 3),
            ),
        ),
    }

    _COMPILED_ROUTES: ClassVar[dict[TaskType, tuple[CompiledKeywordRule, ...]]] = {}

    def __init__(self) -> None:
        self._ensure_compiled_routes()
        self._statistics = RoutingStatistics()
        self._last_decision = self._default_decision("Router initialized.")

    def select_model(self, command: str) -> str:
        """
        Return the best model name for a user command.

        This compatibility method preserves the original V-ROOM router API.
        Use get_decision() after calling this method for full routing metadata.
        """
        decision = self._route(command)
        self._last_decision = decision
        self._record_statistics(decision)
        self._LOGGER.debug(
            "Routed command to task=%s model=%s confidence=%.2f",
            decision.task_type,
            decision.model,
            decision.confidence,
        )
        return decision.model

    def get_reason(self) -> str:
        """
        Return a human-readable explanation for the latest routing decision.

        The explanation includes task type, confidence, and matched keywords
        when available.
        """
        return self._last_decision.reason

    def get_task(self) -> str:
        """Return the task type selected for the latest command."""
        return self._last_decision.task_type

    def get_confidence(self) -> float:
        """Return the confidence score for the latest routing decision."""
        return self._last_decision.confidence

    def get_decision(self) -> RoutingDecision:
        """Return the full latest routing decision."""
        return self._last_decision

    def get_statistics(self) -> dict[str, object]:
        """Return aggregate routing metrics collected by this router."""
        return {
            "number_of_requests": self._statistics.number_of_requests,
            "task_counts": dict(self._statistics.task_counts),
            "average_confidence": self._statistics.average_confidence,
            "last_selected_model": self._statistics.last_selected_model,
            "last_task": self._statistics.last_task,
        }

    def reset_statistics(self) -> None:
        """Reset all aggregate routing metrics."""
        self._statistics = RoutingStatistics()

    @classmethod
    def _ensure_compiled_routes(cls) -> None:
        if cls._COMPILED_ROUTES:
            return

        compiled_routes: dict[TaskType, tuple[CompiledKeywordRule, ...]] = {}
        for task_type, route in cls.ROUTES.items():
            compiled_routes[task_type] = tuple(
                CompiledKeywordRule(rule, cls._compile_keyword(rule.text))
                for rule in route.keywords
            )
        cls._COMPILED_ROUTES = compiled_routes

    @classmethod
    def _compile_keyword(cls, keyword: str) -> Pattern[str]:
        normalized = cls._normalize(keyword)
        escaped = re.escape(normalized).replace(r"\ ", r"\s+")

        if re.search(r"^[\w\s]+$", normalized):
            pattern = rf"(?<!\w){escaped}(?!\w)"
        else:
            pattern = escaped

        return re.compile(pattern, re.IGNORECASE)

    def _route(self, command: str) -> RoutingDecision:
        normalized_command = self._normalize(command)
        if not normalized_command:
            return self._default_decision("Empty command; using conversation fallback.")

        scores = tuple(self._score_route(normalized_command, route) for route in self.ROUTES.values())
        best_score = max(
            scores,
            key=lambda item: (item.score, item.route.priority),
        )

        if best_score.score <= 0:
            conversation = self.ROUTES[TaskType.CONVERSATION]
            return self._build_decision(
                route=conversation,
                confidence=self.DEFAULT_CONFIDENCE,
                matched_keywords=(),
                reason="No strong keyword match. Task: Conversation. Confidence: 48%.",
            )

        confidence = self._calculate_confidence(best_score)
        reason = self._format_reason(best_score, confidence)
        return self._build_decision(
            route=best_score.route,
            confidence=confidence,
            matched_keywords=best_score.matched_keywords,
            reason=reason,
        )

    def _score_route(self, command: str, route: RouteConfig) -> RouteScore:
        score = 0.0
        possible_score = 0.0
        matched: list[str] = []
        negative: list[str] = []

        for compiled_rule in self._COMPILED_ROUTES[route.task_type]:
            rule = compiled_rule.source
            rule_value = rule.weight + rule.boost

            if not rule.negative:
                possible_score += max(rule_value, 0.0)

            if not compiled_rule.pattern.search(command):
                continue

            if rule.negative:
                score -= abs(rule_value)
                negative.append(rule.text)
                continue

            score += rule_value
            matched.append(rule.text)

        return RouteScore(
            route=route,
            score=max(score, 0.0),
            possible_score=max(possible_score, 1.0),
            matched_keywords=tuple(matched),
            negative_keywords=tuple(negative),
        )

    @staticmethod
    def _calculate_confidence(route_score: RouteScore) -> float:
        strength_ratio = route_score.score / (route_score.score + 5.0)
        density_ratio = min(len(route_score.matched_keywords) / 3, 1.0)
        raw_confidence = 0.35 + (strength_ratio * 0.55) + (density_ratio * 0.1)
        return round(min(max(raw_confidence, 0.0), 0.99), 2)

    @staticmethod
    def _format_reason(route_score: RouteScore, confidence: float) -> str:
        task_label = route_score.route.task_type.value.replace("_", " ").title()
        matched = ", ".join(route_score.matched_keywords) or "none"
        confidence_percent = int(round(confidence * 100))
        return (
            f"{route_score.route.reason} "
            f"Task: {task_label}. "
            f"Confidence: {confidence_percent}%. "
            f"Matched Keywords: {matched}."
        )

    @staticmethod
    def _build_decision(
        route: RouteConfig,
        confidence: float,
        matched_keywords: tuple[str, ...],
        reason: str,
    ) -> RoutingDecision:
        return RoutingDecision(
            task_type=route.task_type.value,
            model=route.model,
            reason=reason,
            confidence=confidence,
            temperature=route.temperature,
            max_tokens=route.max_tokens,
            estimated_latency=route.estimated_latency,
            matched_keywords=matched_keywords,
        )

    def _default_decision(self, reason: str) -> RoutingDecision:
        conversation = self.ROUTES[TaskType.CONVERSATION]
        return self._build_decision(
            route=conversation,
            confidence=self.DEFAULT_CONFIDENCE,
            matched_keywords=(),
            reason=reason,
        )

    def _record_statistics(self, decision: RoutingDecision) -> None:
        self._statistics.number_of_requests += 1
        self._statistics.task_counts[decision.task_type] = (
            self._statistics.task_counts.get(decision.task_type, 0) + 1
        )
        self._statistics.confidence_total += decision.confidence
        self._statistics.last_selected_model = decision.model
        self._statistics.last_task = decision.task_type

    @staticmethod
    def _normalize(command: str) -> str:
        text = str(command or "").casefold()
        text = re.sub(r"\s+", " ", text)
        return text.strip()
