from agents import Agent
from agents.mcp import MCPServer

from travel_agent.patterns.react import create_react_agent
from travel_agent.tools import get_current_date


def create_multi_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    base = create_react_agent(servers, model_name)

    def specialist(name: str, task: str, server_names: set[str]) -> Agent:
        return Agent(
            name=name,
            model=base.model,
            model_settings=base.model_settings,
            mcp_servers=[server for server in servers if server.name in server_names],
            tools=[get_current_date],
            instructions=(
                base.instructions + "\n\nТвоя часть задачи: " + task + ". "
                "Получай условия поездки из поручения. Возвращай найденные варианты "
                "с ценами, условиями, датами и ссылками. Если данных нет, скажи об этом. "
                "Не придумывай цены, сроки продажи и причины отсутствия вариантов. "
                "Не составляй общий ответ за других специалистов"
            ),
        )

    flights = specialist("flights", "найти перелёты", {"fli"})
    
    stays = specialist("stays", "найти жильё", {"pilotplans"})
    
    activities = specialist(
        "activities", "найти места, маршрут и погоду", {"keenable", "weather"}
    )

    return Agent(
        name="multi_agent_travel_agent",
        model=base.model,
        model_settings=base.model_settings,
        tools=[
            flights.as_tool("find_flights", "Найти билеты", max_turns=6),
            stays.as_tool("find_stays", "Найти жильё", max_turns=6),
            activities.as_tool("find_activities", "Найти места, маршрут и погоду", max_turns=6),
        ],
        instructions=(
            base.instructions
            + "\n\nТы координатор. Передай специалистам только нужные части запроса. "
            "В каждом поручении укажи даты, бюджет, число путешественников и другие "
            "известные условия. Собери результаты в один согласованный ответ: "
            "сверь даты и общую стоимость, не добавляй непроверенных вариантов. "
            "Если специалист не нашёл данных, не придумывай цены и причины. "
            "Если данных недостаточно, уточни их у пользователя"
        ),
    )
