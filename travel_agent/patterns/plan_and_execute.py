import datetime
import json
import logging
import pathlib
from dataclasses import dataclass, field, replace

import agents
import openai
from agents import Agent, RunConfig, Session
from agents.mcp import MCPServer
from opentelemetry import trace as otel_trace
from pydantic import BaseModel, Field, model_validator

from travel_agent.patterns import react

MAX_PLAN_STEPS = 3
MAX_STEP_TURNS = 4
INSTRUCTIONS_DIR = pathlib.Path(__file__).parent / "instructions"
logger = logging.getLogger(__name__)


def _record_trace_value(kind: str, value: str, config: RunConfig, mime: str) -> None:
    # OpenInference creates CustomSpanData spans but does not export their data.
    # Explicit I/O attributes keep the saved plan and results visible in Langfuse.
    if not config.tracing_disabled:
        span = otel_trace.get_current_span()
        span.set_attribute(f"{kind}.value", value)
        span.set_attribute(f"{kind}.mime_type", mime)


class TravelPlan(BaseModel):
    clarification: str = Field(
        description="Краткий вопрос пользователю, если данных недостаточно, иначе пустая строка."
    )
    steps: list[str] = Field(
        max_length=MAX_PLAN_STEPS,
        description="Последовательные задачи исполнителю; пустой список при уточнении.",
    )

    @model_validator(mode="after")
    def validate_route(self) -> "TravelPlan":
        self.clarification = self.clarification.strip()
        self.steps = [step.strip() for step in self.steps]
        if any(not step for step in self.steps):
            raise ValueError("Шаг плана не может быть пустым.")
        if bool(self.clarification) == bool(self.steps):
            raise ValueError("Нужен либо вопрос, либо непустой план, но не оба сразу.")
        return self


@dataclass
class PlanAndExecuteAgent(Agent):
    """An executor with separate planning and final-answer agents."""

    planner: Agent = field(kw_only=True)
    finalizer: Agent = field(kw_only=True)


@dataclass
class ExecutionState:
    """One saved plan and its accumulated results, local to a single user turn."""

    plan: TravelPlan
    results: list[dict[str, object]] = field(default_factory=list)


def create_plan_and_execute_agent(
    servers: list[MCPServer],
    model_name: str,
) -> PlanAndExecuteAgent:
    """Build a fixed-plan workflow using the baseline model and settings."""
    base = react.create_react_agent(servers, model_name)
    planner = Agent(
        name="travel_planner",
        instructions=(INSTRUCTIONS_DIR / "plan_planner.md").read_text(encoding="utf-8"),
        model=base.model,
        model_settings=base.model_settings,
        output_type=TravelPlan,
    )
    finalizer = Agent(
        name="travel_finalizer",
        instructions=base.instructions
        + "\n\n"
        + (INSTRUCTIONS_DIR / "plan_finalizer.md").read_text(encoding="utf-8"),
        model=base.model,
        model_settings=base.model_settings,
    )
    return PlanAndExecuteAgent(
        name="travel_executor",
        instructions=base.instructions
        + "\n\n"
        + (INSTRUCTIONS_DIR / "plan_executor.md").read_text(encoding="utf-8"),
        model=base.model,
        model_settings=base.model_settings,
        tools=base.tools,
        mcp_servers=servers,
        planner=planner,
        finalizer=finalizer,
    )


async def _make_plan(planner: Agent, payload: str, config: RunConfig) -> TravelPlan:
    # One retry of an invalid/timed-out plan, without executing any steps yet.
    for attempt in range(2):
        try:
            result = await agents.Runner.run(
                planner, payload, max_turns=1, run_config=config
            )
            return result.final_output_as(TravelPlan, raise_if_incorrect_type=True)
        except (agents.ModelBehaviorError, openai.APITimeoutError) as error:
            if attempt == 1:
                raise
            logger.warning("Retrying only the planner after %s", type(error).__name__)
            if isinstance(error, agents.ModelBehaviorError):
                payload += (
                    '\nПредыдущий ответ не разобрался. Верни JSON с полями "clarification" '
                    '(строка) и "steps" (список не более трёх непустых строк). '
                    "Заполни только вопрос или только шаги, без Markdown и рассуждений."
                )
    raise AssertionError("Unreachable")


async def _execute_step(
    agent: PlanAndExecuteAgent,
    payload: str,
    max_turns: int | None,
    config: RunConfig,
) -> str:
    budget = min(MAX_STEP_TURNS, max_turns) if max_turns is not None else MAX_STEP_TURNS
    if budget < 1:
        raise ValueError("max_turns должен быть положительным.")
    inputs: list[agents.TResponseInputItem] = [{"role": "user", "content": payload}]
    if budget > 1:
        try:
            result = await agents.Runner.run(
                agent, inputs, max_turns=budget - 1, run_config=config
            )
            return str(result.final_output)
        except agents.MaxTurnsExceeded as error:
            if error.run_data is None:
                raise
            inputs = [
                *error.run_data.input,
                *(item.to_input_item() for item in error.run_data.new_items),
            ]
    # Reserve the final turn for reporting results rather than another search.
    result = await agents.Runner.run(
        agent.clone(tools=[], mcp_servers=[]),
        [
            *inputs,
            {
                "role": "user",
                "content": (
                    "Лимит поиска для этого шага исчерпан. Верни найденные данные "
                    "со ссылками и условиями. Явно перечисли, что подтвердить не "
                    "удалось. Новые инструменты недоступны; не выдумывай результаты."
                ),
            },
        ],
        max_turns=1,
        run_config=config,
    )
    return str(result.final_output)


async def run_plan_and_execute(
    agent: PlanAndExecuteAgent,
    message: str,
    session: Session,
    *,
    max_turns: int | None,
    run_config: RunConfig,
) -> str:
    """Plan once, execute in order, synthesize; save only the public exchange."""
    if max_turns is not None and max_turns < 1:
        raise ValueError("max_turns должен быть положительным.")
    conversation = [*await session.get_items(), {"role": "user", "content": message}]
    context = {"today": datetime.date.today().isoformat(), "conversation": conversation}
    config = replace(run_config, tool_not_found_behavior="return_error_to_model")
    with agents.trace(
        "plan_and_execute",
        group_id=session.session_id,
        disabled=config.tracing_disabled,
    ):
        state = ExecutionState(
            plan=await _make_plan(
                agent.planner, json.dumps(context, ensure_ascii=False), config
            )
        )
        # Preserve the validated plan in the trace before any step starts.
        with agents.custom_span("travel_plan", data=state.plan.model_dump()):
            _record_trace_value(
                "input", state.plan.model_dump_json(), config, "application/json"
            )
            if state.plan.clarification:
                answer = state.plan.clarification
            else:
                for index, task in enumerate(state.plan.steps, start=1):
                    with agents.custom_span(
                        "plan_step", data={"number": index, "task": task}
                    ) as span:
                        _record_trace_value(
                            "input",
                            json.dumps(
                                {"number": index, "task": task}, ensure_ascii=False
                            ),
                            config,
                            "application/json",
                        )
                        result = await _execute_step(
                            agent,
                            json.dumps(
                                {
                                    **context,
                                    "plan": state.plan.steps,
                                    "step_number": index,
                                    "task": task,
                                    "previous_results": state.results,
                                },
                                ensure_ascii=False,
                            ),
                            max_turns,
                            config,
                        )
                        span.span_data.data["result"] = result
                        _record_trace_value("output", result, config, "text/plain")
                        state.results.append(
                            {"number": index, "task": task, "result": result}
                        )
                final = await agents.Runner.run(
                    agent.finalizer,
                    json.dumps(
                        {**context, "plan": state.plan.steps, "results": state.results},
                        ensure_ascii=False,
                    ),
                    max_turns=1,
                    run_config=config,
                )
                answer = str(final.final_output)
        await session.add_items(
            [
                {"role": "user", "content": message},
                {"role": "assistant", "content": answer},
            ]
        )
    return answer
