from agents import Agent
from agents.mcp import MCPServer

from travel_agent.patterns.react import create_react_agent


def create_multi_agent(servers: list[MCPServer], model_name: str) -> Agent:
    """Coordinate specialists with domain-specific access to travel sources."""
    coordinator = create_react_agent([], model_name)
    coordinator.name = "travel_coordinator"
    base = coordinator.instructions
    roles = [
        ("find_transport", "Билеты, перелёты и стыковки", {"fli"}),
        ("find_stays", "Жильё и условия размещения", {"pilotplans"}),
        ("plan_activities", "Досуг, маршрут и погода", {"keenable", "weather"}),
    ]
    for name, topic, sources in roles:
        specialist = create_react_agent(
            [server for server in servers if server.name in sources], model_name
        )
        specialist.name = name
        specialist.instructions = f"""{base}
Твоя область: {topic}. Работай только по поручению координатора. Верни ему
конкретные результаты с источниками, единицами цен и ограничениями поиска."""
        coordinator.tools.append(specialist.as_tool(name, topic))
    coordinator.instructions = f"""{base}
Распредели запрос между нужными специалистами. Каждому передай цель,
даты, географию, состав группы, бюджет и относящиеся к нему пожелания
из диалога. Не вызывай специалиста, если его область не нужна или результат
уже известен. Если не хватает критичных условий, уточни их у пользователя.
Согласуй результаты по датам, географии и бюджету и верни единый ответ."""
    return coordinator
