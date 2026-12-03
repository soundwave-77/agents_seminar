"""Deterministic orchestration with turn-local state and SDK tracing."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from agents import Agent, RunConfig, TResponseInputItem

type Workflow = Callable[
    [list[TResponseInputItem], RunConfig, int | None], Awaitable[str]
]


@dataclass
class WorkflowAgent(Agent):
    """An Agent whose stages are dispatched by travel_agent.runner."""

    workflow: Workflow | None = None
