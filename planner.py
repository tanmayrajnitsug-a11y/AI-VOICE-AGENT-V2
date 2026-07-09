from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, ClassVar


class TaskType(str, Enum):
    """Supported V-ROOM task types."""

    BROWSER = "browser"
    MEMORY = "memory"
    VISION = "vision"
    CHAT = "chat"
    CODING = "coding"
    SEARCH = "search"
    AUTOMATION = "automation"
    SYSTEM = "system"


@dataclass(frozen=True)
class PlannerAction:
    """A single executable step inside a task plan."""

    action_name: str
    parameters: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    priority: int = 100


@dataclass(frozen=True)
class TaskPlan:
    """A structured step-by-step plan for a user command."""

    command: str
    task_type: TaskType
    actions: tuple[PlannerAction, ...] = field(default_factory=tuple)
    confidence: float = 0.0
    reason: str = ""


@dataclass(frozen=True)
class PlannerRule:
    """Configurable rule for classifying a command."""

    task_type: TaskType
    keywords: tuple[str, ...]
    priority: int
    reason: str


class TaskPlanner:
    """
    Converts natural-language user commands into execution plans.

    The planner is rule-driven and action builders are isolated by task type,
    making it straightforward to add new task types or execution actions later.
    """

    RULES: ClassVar[tuple[PlannerRule, ...]] = (
        PlannerRule(
            task_type=TaskType.VISION,
            keywords=("screen", "screenshot", "what is on my screen", "read text", "describe screen", "analyze image"),
            priority=90,
            reason="Vision-related keywords detected.",
        ),
        PlannerRule(
            task_type=TaskType.MEMORY,
            keywords=("remember", "recall", "forget", "memory", "note", "what did i say"),
            priority=80,
            reason="Memory-related keywords detected.",
        ),
        PlannerRule(
            task_type=TaskType.BROWSER,
            keywords=("open youtube", "open google", "open chrome", "open browser", "website", "navigate", "youtube"),
            priority=70,
            reason="Browser navigation keywords detected.",
        ),
        PlannerRule(
            task_type=TaskType.SEARCH,
            keywords=("search", "find", "look up", "google"),
            priority=65,
            reason="Search keywords detected.",
        ),
        PlannerRule(
            task_type=TaskType.CODING,
            keywords=("python", "javascript", "c++", "code", "debug", "function", "class", "api", "error"),
            priority=60,
            reason="Coding keywords detected.",
        ),
        PlannerRule(
            task_type=TaskType.AUTOMATION,
            keywords=("click", "type", "press", "scroll", "copy", "paste", "automate", "window"),
            priority=55,
            reason="Automation keywords detected.",
        ),
        PlannerRule(
            task_type=TaskType.SYSTEM,
            keywords=("exit", "quit", "close room", "shutdown", "restart", "status"),
            priority=50,
            reason="System command keywords detected.",
        ),
        PlannerRule(
            task_type=TaskType.CHAT,
            keywords=("hello", "hi", "hey", "how are you", "tell me", "explain"),
            priority=10,
            reason="Conversation keywords detected.",
        ),
    )

    def __init__(self) -> None:
        self.logger = logging.getLogger(f"{__name__}.TaskPlanner")
        self._last_plan: TaskPlan | None = None
        self._builders: dict[TaskType, Callable[[str], list[PlannerAction]]] = {
            TaskType.BROWSER: self._build_browser_actions,
            TaskType.MEMORY: self._build_memory_actions,
            TaskType.VISION: self._build_vision_actions,
            TaskType.CHAT: self._build_chat_actions,
            TaskType.CODING: self._build_coding_actions,
            TaskType.SEARCH: self._build_search_actions,
            TaskType.AUTOMATION: self._build_automation_actions,
            TaskType.SYSTEM: self._build_system_actions,
        }

    def plan(self, command: str) -> TaskPlan:
        """
        Convert a user command into a validated step-by-step task plan.

        The returned plan may contain multiple actions and is stored as the
        latest plan for get_last_plan().
        """
        cleaned = self._clean(command)
        if not cleaned:
            plan = TaskPlan(
                command="",
                task_type=TaskType.CHAT,
                actions=(
                    PlannerAction(
                        action_name="request_command",
                        description="Ask the user for a command.",
                        priority=10,
                    ),
                ),
                confidence=0.0,
                reason="Empty command.",
            )
            self._last_plan = plan
            return plan

        task_type, confidence, reason = self._classify(cleaned)
        actions = self._builders[task_type](cleaned)
        plan = TaskPlan(
            command=cleaned,
            task_type=task_type,
            actions=tuple(sorted(actions, key=lambda action: action.priority)),
            confidence=confidence,
            reason=reason,
        )

        if not self.validate_plan(plan):
            self.logger.warning("Generated invalid plan for command: %s", cleaned)

        self._last_plan = plan
        return plan

    def get_last_plan(self) -> TaskPlan | None:
        """Return the most recently generated plan, if one exists."""
        return self._last_plan

    def clear_plan(self) -> None:
        """Clear the stored latest plan."""
        self._last_plan = None

    def validate_plan(self, plan: TaskPlan | None = None) -> bool:
        """
        Validate a task plan.

        If no plan is provided, the latest stored plan is validated.
        """
        target = plan or self._last_plan
        if target is None:
            return False
        if not isinstance(target.task_type, TaskType):
            return False
        if not target.actions:
            return False
        return all(
            bool(action.action_name)
            and isinstance(action.parameters, dict)
            and isinstance(action.priority, int)
            for action in target.actions
        )

    def _classify(self, command: str) -> tuple[TaskType, float, str]:
        best_rule = self.RULES[-1]
        best_score = 0
        matched_keywords: list[str] = []

        for rule in self.RULES:
            matches = [keyword for keyword in rule.keywords if self._contains(command, keyword)]
            score = sum(3 if " " in keyword else 1 for keyword in matches)
            if score > best_score or (score == best_score and score > 0 and rule.priority > best_rule.priority):
                best_rule = rule
                best_score = score
                matched_keywords = matches

        if best_score == 0:
            return TaskType.CHAT, 0.45, "No planner keywords matched; using chat plan."

        confidence = round(min(0.45 + (best_score / 10), 0.98), 2)
        reason = f"{best_rule.reason} Matched: {', '.join(matched_keywords)}."
        return best_rule.task_type, confidence, reason

    def _build_browser_actions(self, command: str) -> list[PlannerAction]:
        app = self._detect_app(command)
        query = self._extract_search_query(command)
        actions = [
            PlannerAction(
                action_name="open_browser",
                parameters={"app": app or "browser"},
                description="Open the browser or target web application.",
                priority=10,
            )
        ]

        if app:
            actions.append(
                PlannerAction(
                    action_name=f"navigate_{app.replace(' ', '_')}",
                    parameters={"app": app},
                    description=f"Navigate to {app}.",
                    priority=20,
                )
            )

        if query:
            actions.append(
                PlannerAction(
                    action_name=f"search_{self._slug(query)}",
                    parameters={"query": query, "app": app or "browser"},
                    description=f"Search for {query}.",
                    priority=30,
                )
            )

        return actions

    def _build_memory_actions(self, command: str) -> list[PlannerAction]:
        if self._contains(command, "forget"):
            return [
                PlannerAction(
                    action_name="forget_memory",
                    parameters={"text": self._strip_leading_phrase(command, ("forget", "forget that"))},
                    description="Remove a matching memory.",
                    priority=10,
                )
            ]

        if self._contains(command, "remember") or self._contains(command, "note"):
            return [
                PlannerAction(
                    action_name="save_memory",
                    parameters={"text": self._strip_leading_phrase(command, ("remember that", "remember", "note"))},
                    description="Store information in memory.",
                    priority=10,
                )
            ]

        return [
            PlannerAction(
                action_name="recall_memory",
                parameters={"query": self._extract_memory_query(command)},
                description="Recall relevant memories.",
                priority=10,
            )
        ]

    def _build_vision_actions(self, command: str) -> list[PlannerAction]:
        prompt = self._vision_prompt(command)
        return [
            PlannerAction(
                action_name="capture_screen",
                description="Capture the current screen.",
                priority=10,
            ),
            PlannerAction(
                action_name="analyze_screen",
                parameters={"prompt": prompt},
                description="Analyze the captured screen with a vision model.",
                priority=20,
            ),
        ]

    def _build_chat_actions(self, command: str) -> list[PlannerAction]:
        return [
            PlannerAction(
                action_name="chat_response",
                parameters={"message": command},
                description="Generate a conversational response.",
                priority=10,
            )
        ]

    def _build_coding_actions(self, command: str) -> list[PlannerAction]:
        return [
            PlannerAction(
                action_name="analyze_coding_request",
                parameters={"request": command},
                description="Analyze the coding task and required output.",
                priority=10,
            ),
            PlannerAction(
                action_name="generate_code_response",
                parameters={"request": command},
                description="Generate or debug code using the coding model path.",
                priority=20,
            ),
        ]

    def _build_search_actions(self, command: str) -> list[PlannerAction]:
        query = self._extract_search_query(command) or self._strip_leading_phrase(command, ("search for", "search", "find", "look up"))
        return [
            PlannerAction(
                action_name="prepare_search_query",
                parameters={"query": query},
                description="Prepare the search query.",
                priority=10,
            ),
            PlannerAction(
                action_name="execute_search",
                parameters={"query": query},
                description="Run the search.",
                priority=20,
            ),
        ]

    def _build_automation_actions(self, command: str) -> list[PlannerAction]:
        return [
            PlannerAction(
                action_name="parse_automation_command",
                parameters={"command": command},
                description="Parse UI automation intent.",
                priority=10,
            ),
            PlannerAction(
                action_name="execute_automation",
                parameters={"command": command},
                description="Execute the requested desktop automation.",
                priority=20,
            ),
        ]

    def _build_system_actions(self, command: str) -> list[PlannerAction]:
        action_name = "system_status"
        if any(self._contains(command, keyword) for keyword in ("exit", "quit", "close room")):
            action_name = "exit_room"
        elif self._contains(command, "shutdown"):
            action_name = "shutdown_system"
        elif self._contains(command, "restart"):
            action_name = "restart_system"

        return [
            PlannerAction(
                action_name=action_name,
                parameters={"command": command},
                description="Handle a system-level command.",
                priority=10,
            )
        ]

    @staticmethod
    def _clean(command: str) -> str:
        return " ".join(str(command or "").strip().split())

    @classmethod
    def _contains(cls, command: str, keyword: str) -> bool:
        normalized_command = command.casefold()
        normalized_keyword = keyword.casefold().strip()
        if " " in normalized_keyword:
            return normalized_keyword in normalized_command
        return re.search(rf"(?<!\w){re.escape(normalized_keyword)}(?!\w)", normalized_command) is not None

    @staticmethod
    def _detect_app(command: str) -> str:
        app_keywords = ("youtube", "google", "chrome", "chatgpt", "chat gpt")
        normalized = command.casefold()
        for app in app_keywords:
            if app in normalized:
                return app
        return ""

    @classmethod
    def _extract_search_query(cls, command: str) -> str:
        patterns = (
            r"\bsearch(?: for)?\s+(.+)$",
            r"\blook up\s+(.+)$",
            r"\bfind\s+(.+)$",
        )
        for pattern in patterns:
            match = re.search(pattern, command, flags=re.IGNORECASE)
            if match:
                query = cls._clean(match.group(1))
                return re.sub(r"^(on|in)\s+(youtube|google|chrome)\s+", "", query, flags=re.IGNORECASE).strip()
        return ""

    @classmethod
    def _strip_leading_phrase(cls, command: str, phrases: tuple[str, ...]) -> str:
        result = command
        for phrase in sorted(phrases, key=len, reverse=True):
            pattern = rf"^{re.escape(phrase)}\s*"
            result = re.sub(pattern, "", result, flags=re.IGNORECASE)
        return cls._clean(result)

    @classmethod
    def _extract_memory_query(cls, command: str) -> str:
        return cls._strip_leading_phrase(
            command,
            ("recall", "remember", "what did i say about", "what did you remember about"),
        )

    @staticmethod
    def _vision_prompt(command: str) -> str:
        normalized = command.casefold()
        if "read" in normalized or "text" in normalized:
            return "Extract every visible text from this screen."
        if "summarize" in normalized:
            return "Summarize the current screen."
        if "describe" in normalized:
            return "Describe everything visible on the screen."
        return command

    @staticmethod
    def _slug(text: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "_", text.casefold()).strip("_")
        return slug or "query"
