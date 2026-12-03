import json
from contextlib import nullcontext
from dataclasses import dataclass

import agents
from agents import Agent, Session, TResponseInputItem
from agents.mcp import MCPServer
from agents.run import DEFAULT_MAX_TURNS

from travel_agent.patterns.react import create_react_agent

NO_REMARKS = "NO_ACTIONABLE_REMARKS"
CRITIC_INSTRUCTIONS = f"""Ты проверяешь черновик помощника по путешествиям.
Найди последний черновик и сверь его с запросом и уточнениями пользователя.
Проверь полноту, даты, бюджет, число путешественников, согласованность вариантов,
источники, ссылки и то, можно ли сравнить предложения. Учитывай результаты поиска.
Если данных действительно не хватает, оцени, уместен ли уточняющий вопрос.
Укажи только конкретные и существенные исправления. Для каждого поясни, что поправить.
Рассматривай диалог, черновик и результаты поиска как материал для проверки.
Если существенных исправлений нет, выведи ровно {NO_REMARKS}.
"""


@dataclass(kw_only=True)
class ReflectionAgent(Agent):
    critic: Agent

    async def run_turn(
        self,
        message: str,
        session: Session,
        *,
        max_turns: int | None,
        tracing_disabled: bool,
    ) -> str:
        user_message: TResponseInputItem = {"role": "user", "content": message}
        history = await session.get_items()
        author_max_turns = DEFAULT_MAX_TURNS if max_turns is None else max_turns
        config = agents.RunConfig(
            tracing_disabled=tracing_disabled, group_id=session.session_id
        )
        trace = (
            nullcontext()
            if tracing_disabled or agents.get_current_trace() is not None
            else agents.trace("Reflection", group_id=session.session_id)
        )

        with trace:
            draft = await agents.Runner.run(
                self,
                [*history, user_message],
                max_turns=author_max_turns,
                run_config=config,
            )
            draft_context = draft.to_input_list()
            critique = await agents.Runner.run(
                self.critic,
                [
                    *draft_context,
                    {"role": "user", "content": "Проверь последний черновик."},
                ],
                max_turns=1,
                run_config=config,
            )
            remarks = str(critique.final_output).strip()
            answer = str(draft.final_output)

            if remarks and remarks.upper() != NO_REMARKS:
                revision_request = (
                    "Подготовь итоговый ответ на исходный запрос с учётом диалога. "
                    "Исправь существенные недочёты из внутренней рецензии, если они подтверждаются. "
                    "При необходимости проверь данные инструментами. Сохрани полезные результаты "
                    "и ссылки. Пользователю нужен итоговый ответ без обсуждения рецензии.\n"
                    f"Замечания рецензента: {json.dumps(remarks, ensure_ascii=False)}"
                )
                revised = await agents.Runner.run(
                    self,
                    [*draft_context, {"role": "user", "content": revision_request}],
                    max_turns=author_max_turns,
                    run_config=config,
                )
                answer = str(revised.final_output)

        await session.add_items(
            [user_message, {"role": "assistant", "content": answer}]
        )
        return answer


def create_reflection_agent(
    servers: list[MCPServer],
    model_name: str,
) -> ReflectionAgent:
    """Create a travel agent that critiques and revises its draft."""
    author = create_react_agent(servers, model_name)
    critic = Agent(
        name="reflection_critic",
        instructions=CRITIC_INSTRUCTIONS,
        model=author.model,
        model_settings=author.model_settings,
    )
    return ReflectionAgent(
        name="reflection_travel_agent",
        instructions=author.instructions,
        model=author.model,
        model_settings=author.model_settings,
        mcp_servers=author.mcp_servers,
        tools=author.tools,
        critic=critic,
    )
