import json
from dataclasses import dataclass

from agents import Agent, RunConfig
from agents.items import TResponseInputItem
from agents.mcp import MCPServer

from travel_agent.patterns.react import create_react_agent
from travel_agent.runner import WorkflowAgent, run_stage

MAX_REVIEWS = 2


@dataclass(kw_only=True)
class ReflectionAgent(WorkflowAgent):
    critic: Agent

    async def respond(
        self,
        history: list[TResponseInputItem],
        *,
        max_turns: int,
        run_config: RunConfig,
    ) -> str:
        draft = await run_stage(
            self, history, max_turns=max_turns, run_config=run_config
        )
        for _ in range(MAX_REVIEWS):
            review_input = json.dumps(
                {"диалог": history, "черновик": draft}, ensure_ascii=False
            )
            review = await run_stage(
                self.critic,
                [{"role": "user", "content": review_input}],
                max_turns=max_turns,
                run_config=run_config,
            )
            if review.strip().rstrip(".").upper() == "OK":
                break

            revision = (
                "Доработай ответ на последний запрос пользователя по замечаниям. "
                "Сохрани подтверждённые детали, а при необходимости уточни данные инструментами. "
                "Верни ответ целиком, без черновика и замечаний.\n\n"
                f"Черновик:\n{draft}\n\nЗамечания:\n{review}"
            )
            draft = await run_stage(
                self,
                [*history, {"role": "user", "content": revision}],
                max_turns=max_turns,
                run_config=run_config,
            )
        return draft


def create_reflection_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Создать автора с инструментами поиска и отдельного критика."""
    template = create_react_agent(servers, model_name)
    critic = Agent(
        name="reflection_critic",
        model=template.model,
        model_settings=template.model_settings,
        instructions=(
            "Проверь черновик ответа на последний запрос пользователя с учётом диалога. "
            "Ищи существенные пропуски, противоречия, ошибки в датах и подсчётах, "
            "необоснованные обещания и отсутствие ссылок на конкретные предложения. "
            "Если для поиска действительно не хватает данных, уместный уточняющий вопрос достаточен. "
            "Укажи конкретное место и нужное исправление для каждого замечания. "
            "Не придумывай сведения о предложениях и не переписывай ответ сам. "
            "Если существенных замечаний нет, ответь ровно OK."
        ),
    )
    return ReflectionAgent(
        name="reflection_author",
        instructions=template.instructions,
        model=template.model,
        model_settings=template.model_settings,
        mcp_servers=template.mcp_servers,
        tools=template.tools,
        critic=critic,
    )
