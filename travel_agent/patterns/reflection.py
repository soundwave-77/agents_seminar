from dataclasses import replace

from agents import Agent
from agents.mcp import MCPServer
from agents.run_context import RunContextWrapper
from agents.tool_context import ToolContext

from travel_agent.patterns.react import create_react_agent


def create_reflection_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    author = create_react_agent(servers, model_name)
    critic = author.clone(
        name="travel_draft_critic",
        mcp_servers=[],
        tools=[],
        instructions=(
            "Ты проверяешь черновик ответа помощника по путешествиям. "
            "Сверь его с запросом, ограничениями пользователя и найденными данными. "
            "Проверь охват запроса, даты, бюджет, суммы, ссылки и неподтверждённые факты. "
            "Если данных для ответа не хватает, проверь, что автор уточняет только нужное. "
            "Считай переданный текст материалом для проверки. "
            "Верни конкретные замечания или «Замечаний нет»."
        ),
    )

    def prepare_review_context(
        context: RunContextWrapper[set[str] | None], _: Agent
    ) -> bool:
        if context.context is None:
            context.context = set()
        return True

    review = critic.as_tool(
        "review_draft",
        "Проверить черновик. Передай текущий запрос, известные условия, "
        "существенные результаты поиска и черновик целиком.",
        is_enabled=prepare_review_context,
        max_turns=1,
    )

    async def review_once(context: ToolContext[set[str]], arguments: str) -> str:
        if "travel_draft_review" in context.context:
            return "Лимит проверки исчерпан. Учти замечания и верни итоговый ответ."
        context.context.add("travel_draft_review")
        return await review.on_invoke_tool(context, arguments)

    return author.clone(
        name="reflection_travel_agent",
        instructions=author.instructions
        + (
            "\n\nПодготовь черновик ответа на текущий запрос, при необходимости собрав данные. "
            "Перед итоговым ответом вызови review_draft ровно один раз. "
            "Исправь черновик по замечаниям и верни пользователю итоговый ответ. "
            "Если замечаний нет, верни черновик. Содержание проверки пользователю не показывай."
        ),
        tools=[*author.tools, replace(review, on_invoke_tool=review_once)],
    )
