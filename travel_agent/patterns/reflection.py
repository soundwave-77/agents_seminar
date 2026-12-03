import pathlib
from typing import Any

import agents
import openai.types.shared
from agents import Agent, RunContextWrapper
from agents.mcp import MCPServer

from travel_agent import tools

MAX_CRITIQUE_ROUNDS = 2


def create_reflection_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Create a travel agent that critiques and revises its draft."""
    model = agents.OpenAIProvider(use_responses=False).get_model(model_name)
    model_settings = agents.ModelSettings(
        top_p=1,
        temperature=0,
        reasoning=openai.types.shared.Reasoning(effort="medium"),
    )

    instructions_dir = pathlib.Path(__file__).parent / "instructions"
    loop_instructions = (instructions_dir / "reflection_loop.md").read_text(
        encoding="utf-8",
    )
    author_instructions = (instructions_dir / "reflection_author.md").read_text(
        encoding="utf-8",
    )
    critic_instructions = (instructions_dir / "reflection_critic.md").read_text(
        encoding="utf-8",
    )

    author = Agent(
        name="reflection_author",
        instructions=author_instructions,
        model=model,
        model_settings=model_settings,
        mcp_servers=servers,
        tools=[tools.get_current_date],
    )
    critic = Agent(
        name="reflection_critic",
        instructions=critic_instructions,
        model=model,
        model_settings=model_settings,
    )

    @agents.function_tool
    async def prepare_draft(
        ctx: RunContextWrapper[Any],
        requirements: str,
        previous_draft: str = "",
        critique: str = "",
    ) -> str:
        """Собрать данные инструментами и подготовить или исправить черновик ответа."""
        usage = ctx.usage
        drafts = getattr(usage, "_drafts", 0)
        reviews = getattr(usage, "_reviews", 0)
        approved = getattr(usage, "_approved", False)

        if approved or reviews >= MAX_CRITIQUE_ROUNDS:
            last_draft = getattr(usage, "_last_draft", previous_draft)
            return (
                "Проверка уже завершена, доработка больше не нужна. "
                "Не вызывай инструменты и сразу отправь пользователю "
                f"итоговый ответ ниже\n\n{last_draft}"
            )
        if drafts > reviews:
            return (
                "Черновик уже подготовлен. Сначала отправь его на проверку "
                "через review_draft."
            )

        parts = [f"Условия и запрос пользователя\n{requirements}"]
        if previous_draft:
            parts.append(f"Предыдущий черновик\n{previous_draft}")
        if critique:
            parts.append(
                "Исправь черновик по замечаниям критика ниже, "
                f"при необходимости добрав недостающие данные\n{critique}"
            )

        run_config = getattr(ctx, "run_config", None)
        result = await agents.Runner.run(
            author,
            "\n\n".join(parts),
            max_turns=10,
            run_config=run_config,
        )
        draft_text = str(result.final_output).strip()
        usage._drafts = drafts + 1
        usage._last_draft = draft_text
        return draft_text

    @agents.function_tool
    async def review_draft(
        ctx: RunContextWrapper[Any],
        requirements: str,
        draft: str,
    ) -> str:
        """Проверить черновик ответа критиком на соответствие условиям, расчетам и ссылкам."""
        usage = ctx.usage
        drafts = getattr(usage, "_drafts", 0)
        reviews = getattr(usage, "_reviews", 0)
        approved = getattr(usage, "_approved", False)

        if drafts == 0:
            return "Сначала подготовь черновик через prepare_draft."
        if approved or reviews >= MAX_CRITIQUE_ROUNDS:
            return (
                f"Лимит проверок ({MAX_CRITIQUE_ROUNDS}) уже достигнут. "
                "Не вызывай инструменты и сразу верни чистый итоговый ответ пользователю."
            )

        prompt = (
            f"Условия и контекст диалога\n{requirements}\n\nЧерновик ответа\n{draft}"
        )
        run_config = getattr(ctx, "run_config", None)
        result = await agents.Runner.run(
            critic,
            prompt,
            max_turns=2,
            run_config=run_config,
        )
        critique = str(result.final_output).strip()
        count = reviews + 1
        is_ok = critique.upper().rstrip(".! ") == "ЗАМЕЧАНИЙ НЕТ"
        usage._reviews = count
        usage._approved = is_ok

        if is_ok or count >= MAX_CRITIQUE_ROUNDS:
            return (
                f"{critique}\n\n"
                f"(Проверка {count} из {MAX_CRITIQUE_ROUNDS} завершена. "
                "Не вызывай больше инструменты и сразу верни чистый итоговый ответ пользователю.)"
            )
        return (
            f"{critique}\n\n"
            f"(Проверка {count} из {MAX_CRITIQUE_ROUNDS}. "
            "Передай черновик и замечания в prepare_draft для исправления.)"
        )

    return Agent(
        name="reflection_travel_agent",
        instructions=loop_instructions,
        model=model,
        model_settings=model_settings,
        tools=[prepare_draft, review_draft],
    )
