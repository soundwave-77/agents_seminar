from agents import Agent
from agents.mcp import MCPServer

from travel_agent.patterns import react


def create_multi_agent(servers: list[MCPServer], model_name: str) -> Agent:
    manager = react.create_react_agent([], model_name)
    manager.name = "travel_coordinator"
    manager.instructions += (
        "\nРаздели запрос на части и вызови только нужных специалистов. "
        "Передай каждому его задачу, даты, бюджет, состав группы и нужные детали "
        "из переписки. Если результат уже есть и условия не менялись, используй его. "
        "Объедини результаты в один ответ: согласуй даты, сверь общую стоимость "
        "с бюджетом, сохрани ссылки и обозначь непроверенные условия."
    )
    specialties = {
        "fli": "Искать перелёты и сравнивать условия билетов",
        "pilotplans": "Подбирать жильё и проверять условия проживания",
        "keenable": "Искать места и занятия для маршрута",
        "weather": "Проверять прогноз погоды для места и дат поездки",
    }
    for server in servers:
        task = specialties[server.name]
        specialist = Agent(
            name=f"{server.name}_specialist",
            model=manager.model,
            model_settings=manager.model_settings,
            mcp_servers=[server],
            instructions=(
                f"Твоя задача — {task.lower()}. Используй свой инструмент поиска. "
                "Верни координатору подходящие варианты с датами, ссылками из "
                "источника, ценами и условиями, если они известны. Если источник "
                "не подтвердил важную деталь, укажи, какую именно."
            ),
        )
        manager.tools.append(specialist.as_tool(f"ask_{server.name}", task))
    return manager
