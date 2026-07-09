from __future__ import annotations

import logging
import time
import urllib.parse
import webbrowser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Protocol

from planner import PlannerAction, TaskPlan


class ExecutionStatus(str, Enum):
    """Possible execution states for a planner action."""

    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


class ToolName(str, Enum):
    """Built-in executor tool names."""

    BROWSER = "browser"
    MEMORY = "memory"
    VISION = "vision"
    CHAT = "chat"
    SYSTEM = "system"


@dataclass(frozen=True)
class ActionResult:
    """Result produced by executing a single planner action."""

    action_name: str
    success: bool
    status: ExecutionStatus
    output: Any = None
    error: str = ""
    execution_time: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionResult:
    """Aggregate result produced by executing a task plan."""

    success: bool
    total_execution_time: float
    actions_completed: int
    actions_failed: int
    results: tuple[ActionResult, ...] = field(default_factory=tuple)


class ToolHandler(Protocol):
    """Callable interface implemented by executor tools."""

    def __call__(self, action: PlannerAction) -> Any:
        """Execute a planner action and return any serializable output."""


@dataclass
class ExecutorStatistics:
    """Mutable execution metrics."""

    number_of_executions: int = 0
    actions_completed: int = 0
    actions_failed: int = 0
    tool_counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    last_success: bool = False


class AgentExecutor:
    """
    Executes TaskPlan objects by dispatching planner actions to registered tools.

    The executor intentionally keeps action orchestration separate from tool
    business logic. New modules can be plugged in through register_tool().
    """

    ACTION_TOOL_MAP: dict[str, ToolName] = {
        "open_browser": ToolName.BROWSER,
        "navigate_youtube": ToolName.BROWSER,
        "navigate_google": ToolName.BROWSER,
        "navigate_chrome": ToolName.BROWSER,
        "navigate_chatgpt": ToolName.BROWSER,
        "navigate_chat_gpt": ToolName.BROWSER,
        "prepare_search_query": ToolName.BROWSER,
        "execute_search": ToolName.BROWSER,
        "save_memory": ToolName.MEMORY,
        "recall_memory": ToolName.MEMORY,
        "forget_memory": ToolName.MEMORY,
        "capture_screen": ToolName.VISION,
        "analyze_screen": ToolName.VISION,
        "chat_response": ToolName.CHAT,
        "exit_room": ToolName.SYSTEM,
        "system_status": ToolName.SYSTEM,
        "shutdown_system": ToolName.SYSTEM,
        "restart_system": ToolName.SYSTEM,
    }

    def __init__(
        self,
        tools: dict[str, ToolHandler] | None = None,
        allow_parallel: bool = False,
        max_workers: int = 4,
    ) -> None:
        self.logger = logging.getLogger(f"{__name__}.AgentExecutor")
        self.allow_parallel = allow_parallel
        self.max_workers = max(max_workers, 1)
        self.tools: dict[str, ToolHandler] = {}
        self.history: list[ExecutionResult] = []
        self._statistics = ExecutorStatistics()

        self._register_default_tools()
        for name, handler in (tools or {}).items():
            self.register_tool(name, handler)

    def execute(self, plan: TaskPlan) -> ExecutionResult:
        """
        Execute every action in a task plan and return an aggregate result.

        Failures are recorded and execution continues when dependencies allow.
        """
        start = time.perf_counter()
        actions = list(plan.actions)

        if self.allow_parallel:
            results = self._execute_parallel(actions)
        else:
            results = self._execute_sequential(actions)

        completed = sum(1 for result in results if result.success)
        failed = sum(1 for result in results if not result.success)
        execution = ExecutionResult(
            success=failed == 0,
            total_execution_time=round(time.perf_counter() - start, 4),
            actions_completed=completed,
            actions_failed=failed,
            results=tuple(results),
        )

        self.history.append(execution)
        self._record_execution(execution)
        return execution

    def execute_action(self, action: PlannerAction) -> ActionResult:
        """
        Execute one planner action through its registered tool.

        The method never raises tool exceptions; failures are returned as
        ActionResult instances.
        """
        start = time.perf_counter()
        tool_name = self._resolve_tool_name(action)
        if tool_name is None:
            return ActionResult(
                action_name=action.action_name,
                success=False,
                status=ExecutionStatus.FAILED,
                error=f"No tool registered for action: {action.action_name}",
                execution_time=round(time.perf_counter() - start, 4),
            )

        handler = self.tools.get(tool_name)
        if handler is None:
            return ActionResult(
                action_name=action.action_name,
                success=False,
                status=ExecutionStatus.FAILED,
                error=f"Tool is not available: {tool_name}",
                execution_time=round(time.perf_counter() - start, 4),
                metadata={"tool": tool_name},
            )

        try:
            output = handler(action)
            if isinstance(output, ActionResult):
                return output
            return ActionResult(
                action_name=action.action_name,
                success=True,
                status=ExecutionStatus.SUCCESS,
                output=output,
                execution_time=round(time.perf_counter() - start, 4),
                metadata={"tool": tool_name},
            )
        except Exception as exc:
            self.logger.exception("Action execution failed: %s", action.action_name)
            return ActionResult(
                action_name=action.action_name,
                success=False,
                status=ExecutionStatus.FAILED,
                error=str(exc),
                execution_time=round(time.perf_counter() - start, 4),
                metadata={"tool": tool_name},
            )

    def register_tool(self, name: str | ToolName, handler: ToolHandler) -> None:
        """Register or replace a tool handler."""
        tool_name = self._normalize_tool_name(name)
        self.tools[tool_name] = handler

    def get_last_execution(self) -> ExecutionResult | None:
        """Return the most recent execution result."""
        if not self.history:
            return None
        return self.history[-1]

    def clear_history(self) -> None:
        """Clear execution history."""
        self.history.clear()

    def get_statistics(self) -> dict[str, Any]:
        """Return aggregate executor metrics."""
        return {
            "number_of_executions": self._statistics.number_of_executions,
            "actions_completed": self._statistics.actions_completed,
            "actions_failed": self._statistics.actions_failed,
            "tool_counts": dict(self._statistics.tool_counts),
            "last_success": self._statistics.last_success,
        }

    def _execute_sequential(self, actions: list[PlannerAction]) -> list[ActionResult]:
        results: list[ActionResult] = []
        completed_actions: set[str] = set()
        failed_actions: set[str] = set()

        for action in actions:
            dependencies = self._get_dependencies(action)
            if dependencies.intersection(failed_actions):
                result = ActionResult(
                    action_name=action.action_name,
                    success=False,
                    status=ExecutionStatus.SKIPPED,
                    error="Skipped because a dependency failed.",
                    metadata={"dependencies": sorted(dependencies)},
                )
            elif not dependencies.issubset(completed_actions):
                result = ActionResult(
                    action_name=action.action_name,
                    success=False,
                    status=ExecutionStatus.SKIPPED,
                    error="Skipped because dependencies were not completed.",
                    metadata={"dependencies": sorted(dependencies)},
                )
            else:
                result = self.execute_action(action)

            results.append(result)
            if result.success:
                completed_actions.add(action.action_name)
            else:
                failed_actions.add(action.action_name)

        return results

    def _execute_parallel(self, actions: list[PlannerAction]) -> list[ActionResult]:
        independent = [action for action in actions if not self._get_dependencies(action)]
        dependent = [action for action in actions if self._get_dependencies(action)]
        results: list[ActionResult] = []

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {pool.submit(self.execute_action, action): action for action in independent}
            for future in as_completed(futures):
                try:
                    results.append(future.result())
                except Exception as exc:
                    action = futures[future]
                    results.append(
                        ActionResult(
                            action_name=action.action_name,
                            success=False,
                            status=ExecutionStatus.FAILED,
                            error=str(exc),
                        )
                    )

        if dependent:
            completed = {result.action_name for result in results if result.success}
            remaining = [
                action for action in dependent
                if self._get_dependencies(action).issubset(completed)
            ]
            skipped = [
                action for action in dependent
                if not self._get_dependencies(action).issubset(completed)
            ]
            results.extend(self._execute_sequential(remaining))
            results.extend(
                ActionResult(
                    action_name=action.action_name,
                    success=False,
                    status=ExecutionStatus.SKIPPED,
                    error="Skipped because dependencies were not completed.",
                    metadata={"dependencies": sorted(self._get_dependencies(action))},
                )
                for action in skipped
            )

        return sorted(results, key=lambda result: self._action_priority(actions, result.action_name))

    def _register_default_tools(self) -> None:
        self.register_tool(ToolName.BROWSER, BrowserTool())
        self.register_tool(ToolName.MEMORY, MemoryTool())
        self.register_tool(ToolName.VISION, VisionTool())
        self.register_tool(ToolName.CHAT, ChatTool())
        self.register_tool(ToolName.SYSTEM, SystemTool())

    def _resolve_tool_name(self, action: PlannerAction) -> str | None:
        mapped = self.ACTION_TOOL_MAP.get(action.action_name)
        if mapped:
            return mapped.value

        for prefix, tool_name in (
            ("navigate_", ToolName.BROWSER),
            ("search_", ToolName.BROWSER),
            ("save_", ToolName.MEMORY),
            ("recall_", ToolName.MEMORY),
            ("forget_", ToolName.MEMORY),
            ("capture_", ToolName.VISION),
            ("analyze_", ToolName.VISION),
            ("chat_", ToolName.CHAT),
            ("system_", ToolName.SYSTEM),
        ):
            if action.action_name.startswith(prefix):
                return tool_name.value
        return None

    @staticmethod
    def _normalize_tool_name(name: str | ToolName) -> str:
        if isinstance(name, ToolName):
            return name.value
        return str(name).strip().casefold()

    @staticmethod
    def _get_dependencies(action: PlannerAction) -> set[str]:
        raw = action.parameters.get("depends_on") or action.parameters.get("dependencies") or ()
        if isinstance(raw, str):
            return {raw}
        if isinstance(raw, list | tuple | set):
            return {str(item) for item in raw if str(item).strip()}
        return set()

    @staticmethod
    def _action_priority(actions: list[PlannerAction], action_name: str) -> int:
        for action in actions:
            if action.action_name == action_name:
                return action.priority
        return 10_000

    def _record_execution(self, execution: ExecutionResult) -> None:
        self._statistics.number_of_executions += 1
        self._statistics.actions_completed += execution.actions_completed
        self._statistics.actions_failed += execution.actions_failed
        self._statistics.last_success = execution.success
        for result in execution.results:
            tool_name = str(result.metadata.get("tool", "unknown"))
            self._statistics.tool_counts[tool_name] += 1


class BrowserTool:
    """Browser tool backed by Python's webbrowser module."""

    URLS = {
        "youtube": "https://www.youtube.com",
        "google": "https://www.google.com",
        "chrome": "https://www.google.com",
        "chatgpt": "https://chat.openai.com",
        "chat gpt": "https://chat.openai.com",
        "browser": "https://www.google.com",
    }

    def __call__(self, action: PlannerAction) -> Any:
        if action.action_name.startswith("navigate_") or action.action_name == "open_browser":
            app = str(action.parameters.get("app", "browser")).strip().casefold()
            url = self.URLS.get(app, self.URLS["browser"])
            opened = webbrowser.open(url, new=2, autoraise=True)
            return {"opened": bool(opened), "url": url}

        if action.action_name in {"execute_search", "prepare_search_query"} or action.action_name.startswith("search_"):
            query = str(action.parameters.get("query", "")).strip()
            app = str(action.parameters.get("app", "google")).strip().casefold()
            if not query:
                return {"query": "", "message": "No search query provided."}
            if app == "youtube":
                url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(query)}"
            else:
                url = f"https://www.google.com/search?q={urllib.parse.quote_plus(query)}"
            opened = webbrowser.open(url, new=2, autoraise=True)
            return {"opened": bool(opened), "query": query, "url": url}

        return {"message": f"Browser action prepared: {action.action_name}"}


class MemoryTool:
    """Memory tool that delegates to memory.MemoryManager."""

    def __init__(self) -> None:
        self._manager = None

    def __call__(self, action: PlannerAction) -> Any:
        manager = self._get_manager()
        if action.action_name == "save_memory":
            return manager.remember(str(action.parameters.get("text", "")))
        if action.action_name == "recall_memory":
            query = action.parameters.get("query")
            return manager.recall(str(query) if query else None)
        if action.action_name == "forget_memory":
            return manager.forget(str(action.parameters.get("text", "")))
        return {"message": f"Memory action prepared: {action.action_name}"}

    def _get_manager(self) -> Any:
        if self._manager is None:
            from memory import MemoryManager

            self._manager = MemoryManager()
        return self._manager


class VisionTool:
    """Vision tool that delegates to vision.VisionManager."""

    def __init__(self) -> None:
        self._manager = None

    def __call__(self, action: PlannerAction) -> Any:
        manager = self._get_manager()
        if action.action_name == "capture_screen":
            return manager.capture_screen()
        if action.action_name == "analyze_screen":
            return manager.analyze_screen(action.parameters.get("prompt"))
        return {"message": f"Vision action prepared: {action.action_name}"}

    def _get_manager(self) -> Any:
        if self._manager is None:
            from vision import VisionManager

            self._manager = VisionManager()
        return self._manager


class ChatTool:
    """Chat tool placeholder for pluggable room_agent or model-backed chat."""

    def __call__(self, action: PlannerAction) -> Any:
        message = str(action.parameters.get("message", "")).strip()
        return {"message": message, "response": "Chat action ready for the conversation engine."}


class SystemTool:
    """System tool for safe V-ROOM system-level actions."""

    def __call__(self, action: PlannerAction) -> Any:
        if action.action_name == "exit_room":
            return {"exit_requested": True, "message": "Room exit requested."}
        if action.action_name == "system_status":
            return {"status": "ok"}
        return {"message": f"System action prepared: {action.action_name}"}
