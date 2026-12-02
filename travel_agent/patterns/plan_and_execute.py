import json
from datetime import date
from typing import Annotated, Literal

import agents
import openai.types.shared
from agents import Agent
from agents.mcp import MCPServer
from agents.run import DEFAULT_MAX_TURNS
from agents.run_config import RunOptions
from agents.tool_context import ToolContext
from pydantic import BaseModel, Field, StringConstraints

from travel_agent.patterns.helper import read_instruction

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class PlanStep(BaseModel):
    source: Literal["fli", "pilotplans", "keenable", "weather", "dialogue"]
    task: NonEmptyText
    expected_result: NonEmptyText


class StepResult(BaseModel):
    needs_clarification: bool
    answer: NonEmptyText


@agents.function_tool
def ask_traveler(question: NonEmptyText) -> StepResult:
    """Останавливает план и передаёт путешественнику вопрос о недостающих условиях."""
    return StepResult(needs_clarification=True, answer=question)


def create_plan_and_execute_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Create a planner whose tool executes the validated steps in order."""
    model = agents.OpenAIProvider(use_responses=False).get_model(model_name)
    model_settings = agents.ModelSettings(
        top_p=1,
        temperature=0,
        reasoning=openai.types.shared.Reasoning(effort="medium"),
    )

    servers_by_name = {server.name: server for server in servers}

    executor = Agent(
        name="executor",
        instructions=read_instruction("executor.md"),
        model=model,
        model_settings=model_settings,
        tools=[ask_traveler],
        tool_use_behavior={"stop_at_tool_names": [ask_traveler.name]},
    )

    writer = Agent(
        name="travel_answer",
        instructions=read_instruction("react.md")
        + "\nСобери ответ из результатов выполненных шагов. Сохрани ссылки и условия.",
        model=model,
        model_settings=model_settings,
    )

    @agents.function_tool(failure_error_function=None)
    async def execute_plan(
        ctx: ToolContext[RunOptions | None],
        conditions: str,
        steps: Annotated[list[PlanStep], Field(min_length=1)],
    ) -> str:
        """Выполняет упорядоченные шаги с учётом условий поездки и истории диалога."""
        max_turns = (ctx.context or {}).get("max_turns", DEFAULT_MAX_TURNS)
        results = []
        for step in steps:
            step_servers = (
                [] if step.source == "dialogue" else [servers_by_name[step.source]]
            )
            step_input = {
                "current_date": date.today().isoformat(),
                "conditions": conditions,
                "step": step.model_dump(),
                "previous_results": results,
            }

            run = await agents.Runner.run(
                executor.clone(mcp_servers=step_servers),
                json.dumps(step_input, ensure_ascii=False),
                max_turns=max_turns,
                run_config=ctx.run_config,
            )

            for item in run.new_items:
                if isinstance(item, agents.ToolCallOutputItem) and isinstance(
                    item.output, StepResult
                ):
                    results.append({"task": step.task, "answer": item.output.answer})
                    return "\n\n".join(item["answer"] for item in results)

            result = run.final_output
            results.append({"task": step.task, "answer": result})
            if len(steps) == 1:
                return result

        summary = await agents.Runner.run(
            writer,
            json.dumps(
                {"conditions": conditions, "results": results}, ensure_ascii=False
            ),
            max_turns=max_turns,
            run_config=ctx.run_config,
        )
        return str(summary.final_output)

    return Agent(
        name="planner",
        instructions=read_instruction("planner.md"),
        model=model,
        model_settings=model_settings.resolve(
            agents.ModelSettings(tool_choice="execute_plan", parallel_tool_calls=False),
        ),
        tools=[execute_plan],
        tool_use_behavior="stop_on_first_tool",
    )
