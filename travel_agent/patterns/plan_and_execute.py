import pathlib

import agents
import openai.types.shared
from agents import Agent
from agents.mcp import MCPServer

from travel_agent import tools


def _model_settings() -> agents.ModelSettings:
    return agents.ModelSettings(
        top_p=1,
        temperature=0,
        reasoning=openai.types.shared.Reasoning(effort="medium"),
    )


def _travel_instructions() -> str:
    path = pathlib.Path(__file__).parent / "instructions" / "react.md"
    return path.read_text(encoding="utf-8")


def create_plan_and_execute_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Create a travel agent that plans and executes a sequence of steps."""
    model = agents.OpenAIProvider(use_responses=False).get_model(model_name)

    planner = Agent(
        name="travel_planner",
        instructions=(
            "Ты планировщик помощника по путешествиям. По запросу пользователя и "
            "истории диалога составь краткий нумерованный план из 1–5 выполнимых "
            "шагов. Укажи, какие сведения нужно найти и в каком порядке их "
            "использовать. Если данных не хватает, первым шагом добавь конкретный "
            "уточняющий вопрос. Не отвечай пользователю, не используй инструменты "
            "и не выдумывай факты."
        ),
        model=model,
        model_settings=_model_settings(),
    )
    executor = Agent(
        name="travel_plan_executor",
        instructions=(
            f"{_travel_instructions()}\n\n"
            "Тебе переданы исходный запрос, история и планировочный план. Выполняй "
            "план последовательно: используй результаты предыдущих шагов при поиске "
            "и проверяй, что выполнены все условия пользователя. Затем верни только "
            "итоговый ответ пользователю. Не упоминай сам план, роли агентов или "
            "внутренний процесс."
        ),
        model=model,
        model_settings=_model_settings(),
        mcp_servers=servers,
        tools=[tools.get_current_date],
    )

    planner.plan_executor = executor
    return planner
