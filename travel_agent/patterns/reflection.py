from dataclasses import dataclass

from agents import Agent, RunConfig, Runner
from agents.items import TResponseInputItem
from agents.mcp import MCPServer

from travel_agent.patterns._search import run_search
from travel_agent.patterns.react import create_react_agent


@dataclass(kw_only=True)
class ReflectionAgent(Agent):
    critic: Agent

    async def run_turn(
        self,
        items: list[TResponseInputItem],
        *,
        max_turns: int | None,
        run_config: RunConfig,
    ) -> str:
        draft = await run_search(
            self, items, max_turns=max_turns, run_config=run_config
        )
        draft_items = draft.to_input_list()
        review = await Runner.run(
            self.critic,
            [
                *draft_items,
                {"role": "user", "content": "Проверь последний черновик автора."},
            ],
            max_turns=1,
            run_config=run_config,
        )
        feedback = str(review.final_output).strip()
        if feedback == "OK":
            return str(draft.final_output)

        revised = await run_search(
            self,
            [
                *draft_items,
                {
                    "role": "user",
                    "content": (
                        "Доработай черновик по замечаниям критика. Учти исходные условия "
                        "запроса, переписку и результаты инструментов. Верни самостоятельный "
                        "ответ на исходный запрос без упоминания черновика или правок."
                        f"\n\nЗамечания критика\n{feedback}"
                    ),
                },
            ],
            max_turns=max_turns,
            run_config=run_config,
        )
        return str(revised.final_output)


def create_reflection_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    author = create_react_agent(servers, model_name)
    critic = Agent(
        name="reflection_critic",
        model=author.model,
        model_settings=author.model_settings,
        instructions=(
            "Ты проверяешь черновик помощника по путешествиям. Сверь ответ с текущим "
            "запросом, предыдущими репликами и результатами инструментов. Ищи "
            "пропущенные требования, несогласованные суммы и даты, неподтверждённые "
            "цены и доступность. Проверь ссылки на предложенные билеты, жильё и места, "
            "удобство сравнения, валюту, число людей и период для каждой цены. Если "
            "для ответа не хватает данных, точный уточняющий вопрос считается "
            "подходящим ответом. Верни короткий список конкретных исправлений. Если "
            "исправления не нужны, верни ровно OK."
        ),
    )
    return ReflectionAgent(
        name="reflection_travel_agent",
        instructions=(
            f"{author.instructions}\n\n"
            "При ошибке поиска попробуй другой запрос один раз, если это может помочь. "
            "Затем возвращай подтверждённые варианты и укажи оставшиеся пробелы в данных."
        ),
        model=author.model,
        model_settings=author.model_settings,
        mcp_servers=author.mcp_servers,
        tools=author.tools,
        critic=critic,
    )
