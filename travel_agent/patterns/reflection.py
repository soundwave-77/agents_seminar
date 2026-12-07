from dataclasses import dataclass

from agents import Agent, RunConfig, Runner, Session, trace
from agents.mcp import MCPServer

from travel_agent.patterns.react import create_react_agent

NO_ISSUES = "OK"


@dataclass(kw_only=True)
class ReflectionAgent(Agent):
    critic: Agent

    async def respond(
        self,
        message: str,
        session: Session,
        run_config: RunConfig,
        max_turns: int | None,
    ) -> str:
        user_message = {"role": "user", "content": message}
        history = await session.get_items()
        with trace(
            self.name,
            group_id=session.session_id,
            disabled=run_config.tracing_disabled,
        ):
            draft = await Runner.run(
                self,
                [*history, user_message],
                max_turns=max_turns,
                run_config=run_config,
            )
            draft_history = draft.to_input_list()
            review = await Runner.run(
                self.critic,
                draft_history,
                max_turns=1,
                run_config=run_config,
            )
            result = draft
            feedback = str(review.final_output).strip()
            if feedback and feedback != NO_ISSUES:
                result = await Runner.run(
                    self,
                    [
                        *draft_history,
                        {
                            "role": "user",
                            "content": (
                                f"Исходный запрос пользователя: {message}\n"
                                "Замечания к черновику:\n"
                                + feedback
                                + "\nОтветь прямо на исходный запрос. Учти только "
                                "замечания, которые подтверждаются перепиской "
                                "или результатами инструментов. Не упоминай черновик."
                            ),
                        },
                    ],
                    max_turns=max_turns,
                    run_config=run_config,
                )
        answer = str(result.final_output)
        await session.add_items(
            [user_message, {"role": "assistant", "content": answer}]
        )
        return answer


def create_reflection_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Create a travel agent that critiques and revises its draft."""
    author = create_react_agent(servers, model_name)
    critic = Agent(
        name="travel_draft_critic",
        model=author.model,
        model_settings=author.model_settings,
        instructions=(
            "Последний ответ помощника в переписке — черновик. Проверь его "
            "по исходному запросу и последующим уточнениям пользователя. "
            "Укажи конкретные пропуски, противоречия, ошибки в ценах, датах, "
            "условиях и ссылках. Сверяй факты с результатами инструментов. "
            "Если данных объективно не хватает, оцени, "
            "уместен ли уточняющий вопрос. Верни только конкретные замечания. "
            f"Если правки не нужны, верни только {NO_ISSUES}."
        ),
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
