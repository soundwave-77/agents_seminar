import json
import re
from dataclasses import dataclass, field

from agents import (
    Agent,
    RunConfig,
    Runner,
    Session,
    custom_span,
)
from agents.mcp import MCPServer
from pydantic import BaseModel, field_validator

from travel_agent.patterns.bounded import run_tool_phase
from travel_agent.patterns.react import create_react_agent

AGENT_NAME = "plan_and_execute_travel_agent"
MAX_PLAN_STEPS = 3


class Plan(BaseModel):
    steps: list[str]

    @field_validator("steps")
    @classmethod
    def check_steps(cls, steps: list[str]) -> list[str]:
        if not 1 <= len(steps) <= MAX_PLAN_STEPS or any(not step.strip() for step in steps):
            raise ValueError("A plan needs one to three nonempty steps")
        return steps


def parse_plan(text: str) -> Plan:
    steps = re.findall(r"<step>\s*(.*?)\s*</step>", text, flags=re.DOTALL)
    # A plain-text reply can still be executed as one bounded step.
    return Plan(steps=[step.strip() for step in (steps or [text]) if step.strip()][:MAX_PLAN_STEPS])


@dataclass
class ExecutionState:
    plan: Plan
    results: list[dict[str, str]] = field(default_factory=list)


def create_plan_and_execute_agent(servers: list[MCPServer], model_name: str) -> Agent:
    """Keep the baseline model/settings; execute a saved plan in Python."""
    return create_react_agent(servers, model_name).clone(name=AGENT_NAME)


async def run_plan_and_execute(
    agent: Agent,
    message: str,
    session: Session,
    *,
    max_turns: int,
    run_config: RunConfig,
) -> str:
    history = await session.get_items()
    user_turn = {"role": "user", "content": message}
    dialogue = [*history, user_turn]
    planner = agent.clone(
        name="travel_planner",
        tools=[],
        mcp_servers=[],
        instructions=(
            "Составь короткий план ответа помощника по путешествиям. "
            "Ответь обычным текстом: каждый шаг внутри <step>...</step>, "
            "без вступления. Например: <step>Уточнить даты</step>. "
            "Учитывай весь диалог и уже найденные варианты. "
            "Верни от одного до трёх конкретных шагов в порядке зависимостей. "
            "Каждый шаг должен помогать выполнить текущий запрос, "
            "без повторного выполнения уже решённых частей. "
            "Если не хватает обязательных данных, достаточно одного шага: "
            "уточнить только эти данные. Не планируй поиск с выдуманными датами. "
            "Не выполняй сам поиск и не придумывай цены."
        ),
    )
    planned = await Runner.run(
        planner, dialogue, max_turns=max_turns, run_config=run_config
    )
    state = ExecutionState(plan=parse_plan(str(planned.final_output)))
    # Keep the immutable plan both in workflow state and in the Langfuse trace.
    with custom_span("saved_travel_plan", data=state.plan.model_dump()):
        pass
    executor = agent.clone(
        name="travel_executor",
        instructions=(
            str(agent.instructions)
            + "\nТы выполняешь один шаг сохранённого плана. Получишь исходный "
            "диалог, текущий шаг и результаты предыдущих шагов. "
            "Выполни только текущий шаг, сохраняя исходные ограничения. "
            "Используй нужные MCP-инструменты, не повторяй готовые поиски. "
            "Верни конкретный результат шага с источниками, ценами и условиями "
            "или честно укажи, какие сведения получить не удалось. "
            "Пиши как ответ пользователю, без служебных пометок о выполнении шага."
        ),
    )
    for step in state.plan.steps:
        result = await run_tool_phase(
            executor,
            json.dumps(
                {"dialogue": dialogue, "step": step, "previous_results": state.results},
                ensure_ascii=False,
                default=str,
            ),
            max_turns=max_turns,
            run_config=run_config,
        )
        state.results.append({"step": step, "result": str(result.final_output)})
    if len(state.results) == 1:
        answer = state.results[0]["result"]
    else:
        composer = agent.clone(
            name="travel_composer",
            mcp_servers=[],
            tools=[],
            instructions=(
                str(agent.instructions)
                + "\nСобери один итоговый ответ по исходному диалогу, сохранённому "
                "плану и результатам шагов. Нового поиска не выполняй. "
                "Сохрани важные ограничения, ссылки и пояснения к ценам. "
                "Проверь общую сумму; не превращай неизвестные расходы в ноль. "
                "Если нужны уточнения, задай только необходимые вопросы. "
                "Не показывай пользователю внутренний план и служебные отчёты."
            ),
        )
        final = await Runner.run(
            composer,
            json.dumps(
                {
                    "dialogue": dialogue,
                    "plan": state.plan.steps,
                    "results": state.results,
                },
                ensure_ascii=False,
                default=str,
            ),
            max_turns=max_turns,
            run_config=run_config,
        )
        answer = str(final.final_output)
    await session.add_items([user_turn, {"role": "assistant", "content": answer}])
    return answer
