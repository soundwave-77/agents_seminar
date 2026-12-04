from dataclasses import dataclass

from agents import Agent, RunConfig, Runner, Session
from agents.mcp import MCPServer

from travel_agent.patterns import react


@dataclass(kw_only=True)
class ReflectionAgent(Agent):
    critic: Agent

    async def run_turn(
        self, message: str, session: Session, max_turns: int | None, config: RunConfig
    ) -> str:
        history = await session.get_items()
        question = {"role": "user", "content": message}
        draft = await Runner.run(
            self, [*history, question], max_turns=max_turns, run_config=config
        )
        # The critic sees the dialogue, search results and the author's draft.
        draft_items = draft.to_input_list()
        review = await Runner.run(
            self.critic,
            [*draft_items, {"role": "user", "content": "Проверь последний ответ."}],
            max_turns=1,
            run_config=config,
        )
        feedback = str(review.final_output).strip()
        answer = str(draft.final_output)
        if feedback != "OK":
            revision = {
                "role": "user",
                "content": f"Исправь ответ по замечаниям критика.\n{feedback}",
            }
            revised = await Runner.run(
                self, [*draft_items, revision], max_turns=max_turns, run_config=config
            )
            answer = str(revised.final_output)

        # Keep only the conversation the user saw, after the whole turn succeeds.
        await session.add_items([question, {"role": "assistant", "content": answer}])
        return answer


def create_reflection_agent(
    servers: list[MCPServer], model_name: str
) -> ReflectionAgent:
    author = react.create_react_agent(servers, model_name)
    critic = Agent(
        name="travel_critic",
        model=author.model,
        model_settings=author.model_settings,
        instructions=(
            "Проверь черновик автора по запросу и истории разговора. Учтены ли даты, "
            "бюджет, состав группы и все части запроса? Подтверждены ли предложения, "
            "цены и ссылки результатами поиска? Верны ли суммы и удобно ли сравнивать "
            "варианты? Если данных мало, уместен короткий уточняющий вопрос. "
            "Если всё в порядке, верни ровно OK. Иначе перечисли конкретные исправления."
        ),
    )
    return ReflectionAgent(
        name="reflection_author",
        model=author.model,
        model_settings=author.model_settings,
        instructions=author.instructions,
        tools=author.tools,
        mcp_servers=servers,
        critic=critic,
    )
