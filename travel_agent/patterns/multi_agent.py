from agents import Agent
from agents.mcp import MCPServer

from travel_agent.patterns.react import create_react_agent


def create_multi_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Create a travel agent that coordinates specialists."""
    coordinator = create_react_agent([], model_name)
    specialists = []
    for name, description, server_names in (
        ("find_flights", "Найди и сравни перелёты.", {"fli"}),
        ("find_stays", "Найди и сравни жильё.", {"pilotplans"}),
        (
            "plan_activities",
            "Спланируй досуг с учётом погоды.",
            {"keenable", "weather"},
        ),
    ):
        specialist = coordinator.clone(
            name=name,
            instructions=(
                f"{coordinator.instructions}\n\n{description} "
                "Выполняй только порученную часть. Верни координатору "
                "варианты, источники и известные ограничения."
            ),
            mcp_servers=[server for server in servers if server.name in server_names],
        )
        specialists.append(specialist.as_tool(name, description, max_turns=8))

    return coordinator.clone(
        name="multi_agent_travel_agent",
        instructions=(
            f"{coordinator.instructions}\n\n"
            "Поручай поиск профильным специалистам. Вызывай только тех, "
            "кто нужен для текущего запроса. Передавай даты, бюджет и другие "
            "условия из диалога. Если одному специалисту нужен результат другого, "
            "сначала дождись этого результата и передай его в поручении. "
            "Сверь полученные данные и собери "
            "из них единый ответ пользователю."
        ),
        tools=[*coordinator.tools, *specialists],
    )
