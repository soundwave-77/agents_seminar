import json
from pathlib import Path

import agents
from agents import Agent
from agents.mcp import MCPServer
from pydantic import BaseModel, Field

from travel_agent.patterns.react import create_react_agent
from travel_agent.patterns.workflow import (
    SEARCH_GUIDANCE,
    JsonOutputSchema,
    WorkflowAgent,
    run_stage,
    structured_instructions,
)

MAX_PLAN_STEPS = 4


class Plan(BaseModel):
    constraints: str = Field(
        description="Цель и все актуальные ограничения пользователя."
    )
    clarification: str = Field(
        description="Если не хватает обязательных данных — вопрос пользователю, иначе ''."
    )
    steps: list[str] = Field(
        max_length=MAX_PLAN_STEPS,
        description="Не более четырёх последовательных исполнимых шагов; при вопросе [].",
    )


def create_plan_and_execute_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Create a travel agent that plans and executes a sequence of steps."""
    base = create_react_agent(servers, model_name)
    planner = base.clone(
        name="travel_planner",
        instructions=structured_instructions(
            (Path(__file__).parent / "instructions/planner.md").read_text(
                encoding="utf-8"
            ),
            Plan,
        ),
        tools=[*base.tools],
        mcp_servers=[],
        output_type=JsonOutputSchema(Plan),
    )
    executor = base.clone(
        name="travel_executor", instructions=base.instructions + SEARCH_GUIDANCE
    )
    synthesizer = base.clone(name="travel_synthesizer", tools=[], mcp_servers=[])

    async def plan_and_execute(history, config, max_turns):
        planned = await run_stage(planner, history, config, max_turns)
        plan = planned.final_output_as(Plan, raise_if_incorrect_type=True)
        # Plan and results are local to this invocation, safe for concurrent dialogues.
        with agents.custom_span(
            "travel_plan",
            {"plan": plan.model_dump(), "results": []},
            disabled=config.tracing_disabled,
        ) as span:
            if plan.clarification.strip():
                return plan.clarification
            if not plan.steps:
                raise ValueError(
                    "Планировщик вернул пустой план без уточняющего вопроса"
                )
            results = []
            for index, step in enumerate(plan.steps, start=1):
                task = json.dumps(
                    {
                        "constraints": plan.constraints,
                        "plan": plan.steps,
                        "current_step": index,
                        "task": step,
                        "previous_results": results,
                    },
                    ensure_ascii=False,
                )
                result = await run_stage(
                    executor,
                    [
                        *history,
                        {
                            "role": "user",
                            "content": (
                                "Выполни только текущий шаг сохранённого плана. "
                                "Учитывай исходный запрос и результаты предыдущих "
                                "шагов. Используй инструменты для поиска. "
                                "Сохрани конкретные варианты, ссылки, цены, условия "
                                "и ограничения источников для сборки ответа. "
                                "Не выдумывай результат при сбое инструмента.\n" + task
                            ),
                        },
                    ],
                    config,
                    max_turns,
                )
                results.append({"step": step, "result": str(result.final_output)})
                span.span_data.data["results"] = list(results)
            final = await run_stage(
                synthesizer,
                [
                    *history,
                    {
                        "role": "user",
                        "content": (
                            "Собери итоговый ответ по исходному запросу из "
                            "результатов выполненного плана. Проверь общий бюджет, "
                            "даты, совместимость вариантов и полноту ответа. "
                            "Сохрани ссылки и единицы цен. Не добавляй "
                            "неподтверждённые предложения и цены. Явно укажи, "
                            "что осталось неизвестным. Не показывай внутренний план.\n"
                            + json.dumps(
                                {"plan": plan.model_dump(), "results": results},
                                ensure_ascii=False,
                            )
                        ),
                    },
                ],
                config,
                max_turns,
            )
            return str(final.final_output)

    return WorkflowAgent(
        name="plan_and_execute_travel_agent",
        model=base.model,
        model_settings=base.model_settings,
        instructions=base.instructions,
        workflow=plan_and_execute,
    )
