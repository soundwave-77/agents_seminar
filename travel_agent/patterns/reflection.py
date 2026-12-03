from agents import Agent
from agents.mcp import MCPServer

from travel_agent.patterns.react import create_react_agent
from travel_agent.tools import get_current_date


def create_reflection_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    base = create_react_agent(servers, model_name)
    critic = Agent(
        name="travel_critic",
        model=base.model,
        model_settings=base.model_settings,
        instructions=(
            "Сравни черновик с запросом пользователя и историей диалога. "
            "Проверь даты, бюджет, число людей, все части поездки, суммы, ссылки и условия. "
            "Отметь цены и доступность, которые не подтверждены результатами инструментов. "
            "Назови только конкретные пропуски и противоречия и предложи исправления. "
            "Если замечаний нет, ответь ровно: Замечаний нет"
        ),
    )
    return Agent(
        name="reflection_travel_agent",
        model=base.model,
        model_settings=base.model_settings,
        mcp_servers=servers,
        tools=[
            get_current_date,
            critic.as_tool("review_draft", "Проверить черновик ответа", max_turns=2),
        ],
        instructions=(
            base.instructions
            + "\n\nСначала подготовь черновик ответа, не показывая его пользователю. "
            "Передай критику исходный запрос, важные условия из диалога и полный черновик. "
            "Исправь конкретные замечания и проверь новую версию ещё раз. "
            "Сделай не более двух проверок. Если замечаний нет или лимит достигнут, "
            "верни пользователю только итоговый ответ"
        ),
    )
