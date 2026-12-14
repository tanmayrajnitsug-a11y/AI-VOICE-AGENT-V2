"""Runs a Plan's steps in order, timing each one and reporting progress."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable

from planner import Plan, Step
from tools import ToolError, ToolResult

log = logging.getLogger("vroom.executor")

ToolHandler = Callable[[Step], ToolResult]
StatusCallback = Callable[[str], None]


@dataclass
class StepOutcome:
    step: Step
    result: ToolResult
    seconds: float


@dataclass
class Execution:
    plan: Plan
    outcomes: list[StepOutcome] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(o.result.ok for o in self.outcomes)

    @property
    def message(self) -> str:
        for outcome in reversed(self.outcomes):
            if outcome.result.message:
                return outcome.result.message
        return "Done." if self.ok else "I couldn't do that."

    @property
    def exit_requested(self) -> bool:
        return any(o.result.exit_requested for o in self.outcomes)

    @property
    def seconds(self) -> float:
        return sum(o.seconds for o in self.outcomes)


class AgentExecutor:
    def __init__(self, on_status: StatusCallback | None = None) -> None:
        self._tools: dict[str, ToolHandler] = {}
        self._on_status = on_status or (lambda _s: None)
        self.runs = 0
        self.failures = 0

    def register_tool(self, name: str, handler: ToolHandler) -> None:
        self._tools[name] = handler

    def execute(self, plan: Plan) -> Execution:
        execution = Execution(plan)
        self.runs += 1
        for index, step in enumerate(plan.steps, start=1):
            self._on_status(f"Running {step.tool}.{step.action} ({index}/{len(plan.steps)})")
            started = time.perf_counter()
            result = self._run_step(step)
            elapsed = time.perf_counter() - started
            execution.outcomes.append(StepOutcome(step, result, elapsed))
            log.info("%s → ok=%s in %.2fs", step.describe(), result.ok, elapsed)
            if not result.ok:
                self.failures += 1
                self._on_status(f"Failed: {step.tool}.{step.action}")
                break
        else:
            self._on_status(f"Done in {execution.seconds:.2f}s")
        return execution

    def _run_step(self, step: Step) -> ToolResult:
        handler = self._tools.get(step.tool)
        if handler is None:
            return ToolResult(False, f"I don't have a {step.tool} tool.")
        try:
            return handler(step)
        except ToolError as exc:
            return ToolResult(False, str(exc))
        except Exception as exc:  # noqa: BLE001 - never let one tool crash the agent
            log.exception("Tool %s crashed", step.tool)
            return ToolResult(False, f"Something went wrong: {exc}")
