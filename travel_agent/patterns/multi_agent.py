from agents import Agent
from agents.mcp import MCPServer

from travel_agent.patterns.react import create_react_agent


def create_multi_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    coordinator = create_react_agent(servers, model_name)
    specialists = (
        ("search_flights", ("fli",), "Подбери и сравни авиабилеты."),
        ("search_stays", ("pilotplans",), "Подбери и сравни варианты жилья."),
        (
            "plan_activities",
            ("keenable", "weather"),
            "Подбери места и составь маршрут с учётом погоды.",
        ),
    )
    specialist_tools = [
        coordinator.clone(
            name=name,
            mcp_servers=[server for server in servers if server.name in server_names],
            instructions=coordinator.instructions
            + (
                f"\n\n{task} Решай только эту часть задачи. "
                "Передай координатору результаты, прямые ссылки и ограничения. "
                "Если поиск не дал результатов, укажи, что проверено и чего не хватает."
            ),
        ).as_tool(
            name,
            f"{task} Передай специалисту все известные условия, относящиеся к его задаче.",
            max_turns=8,
        )
        for name, server_names, task in specialists
    ]
    return coordinator.clone(
        name="multi_agent_travel_coordinator",
        mcp_servers=[],
        instructions=coordinator.instructions
        + (
            "\n\nРаздели запрос на части и вызови нужных специалистов. "
            "Если части независимы, делегируй их одновременно. "
            "Для зависимой части передай уже найденные даты, цены и прочие условия. "
            "Объедини результаты в один ответ, сохрани ссылки и проверь общий бюджет, "
            "совместимость дат и условия каждого предложения."
        ),
        tools=[*coordinator.tools, *specialist_tools],
    )
