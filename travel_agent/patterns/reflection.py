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


def create_reflection_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Create a travel agent that critiques and revises its draft."""
    model = agents.OpenAIProvider(use_responses=False).get_model(model_name)
    common_instructions = _travel_instructions()

    author = Agent(
        name="reflection_author",
        instructions=(
            f"{common_instructions}\n\n"
            "Сначала подготовь полноценный черновик ответа. Используй инструменты "
            "для фактов о поездке; не описывай пользователю внутренний процесс проверки."
        ),
        model=model,
        model_settings=_model_settings(),
        mcp_servers=servers,
        tools=[tools.get_current_date],
    )
    critic = Agent(
        name="reflection_critic",
        instructions=(
            "Ты критик ответа помощника по путешествиям. Проверь черновик только "
            "по запросу пользователя: полноту, соблюдение условий, фактическую "
            "обоснованность, даты, цены, ссылки и понятность.\n"
            "Если исправления не нужны, ответь ровно `OK`. Иначе начни ответ с "
            "`ISSUES:` и перечисли короткие, конкретные исправления. Не отвечай "
            "пользователю и не предлагай новые варианты поездки."
        ),
        model=model,
        model_settings=_model_settings(),
    )
    reviser = Agent(
        name="reflection_reviser",
        instructions=(
            f"{common_instructions}\n\n"
            "Тебе переданы исходный запрос, черновик и замечания критика. Верни "
            "только исправленный окончательный ответ пользователю. Исправляй только "
            "обоснованные замечания. При необходимости используй инструменты, "
            "но не упоминай черновик, критика или процесс проверки."
        ),
        model=model,
        model_settings=_model_settings(),
        mcp_servers=servers,
        tools=[tools.get_current_date],
    )


    author.reflection_critic = critic
    author.reflection_reviser = reviser
    return author
