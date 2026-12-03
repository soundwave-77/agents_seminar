from agents import Agent
from agents.mcp import MCPServer

from travel_agent import tools
from travel_agent.patterns import common


def create_reflection_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    critic = common.build_agent(
        name="travel_critic",
        instructions=common.load_instructions("reflection_critic"),
        model_name=model_name,
    )
    critic_tool = critic.as_tool(
        tool_name="critic",
        tool_description=(
            "Проверяет черновик ответа. Вход: условия пользователя, текущий "
            "запрос и полный текст черновика. Возвращает `OK` или список замечаний."
        ),
    )
    return common.build_agent(
        name="reflection_travel_agent",
        instructions=common.load_instructions("react", "reflection_author"),
        model_name=model_name,
        servers=servers,
        tools=[tools.get_current_date, critic_tool],
    )
