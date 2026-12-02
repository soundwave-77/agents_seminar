from agents import Agent, TResponseInputItem
from agents.mcp import MCPServer

from travel_agent.patterns.react import create_react_agent
from travel_agent.runner import RunStep, WorkflowAgent


def create_reflection_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Create a travel agent that critiques and revises its draft."""
    author = create_react_agent(servers, model_name).clone(name="travel_author")
    critic = Agent(
        name="travel_critic",
        model=author.model,
        model_settings=author.model_settings,
        instructions=(
            "Проверь последний черновик автора по всей переписке и результатам поиска. "
            "Учтены ли даты, бюджет, состав группы, поправки и все части задачи? "
            "Проверь расчёты и ссылки. Уместный уточняющий вопрос допустим. "
            "Если существенных ошибок нет, ответь ровно OK. Иначе перечисли только "
            "конкретные исправления. Не требуй отсутствующих у пользователя данных."
        ),
    )

    async def respond(history: list[TResponseInputItem], run: RunStep) -> str:
        draft = await run(author, history)
        evidence = draft.to_input_list()
        task = f"Запрос путешественника:\n{history[-1]['content']}\n\nЧерновик:\n{draft.final_output}"
        review = await run(critic, [*evidence, {"role": "user", "content": task}])
        feedback = review.final_output.strip()
        if feedback == "OK":
            return draft.final_output
        revision = await run(
            author,
            [
                *evidence,
                {
                    "role": "user",
                    "content": (
                        f"{task}\n\nЗамечания критика:\n{feedback}\n\n"
                        "Верни только исправленный ответ самому путешественнику. "
                        "Редакторские материалы уже приведены выше."
                    ),
                },
            ],
        )
        return revision.final_output

    return WorkflowAgent(
        name="Reflection",
        model=author.model,
        model_settings=author.model_settings,
        respond=respond,
    )
