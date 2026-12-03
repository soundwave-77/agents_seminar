import pathlib

from agents import Agent
from agents.mcp import MCPServer

from travel_agent import tools
from travel_agent.patterns import react

INSTRUCTIONS = pathlib.Path(__file__).parent / "instructions"

SPECIALISTS = {
    "search_flights": (
        ("fli",),
        (
            "Найти и сравнить авиабилеты. Передай города, даты или диапазон дат, "
            "число и состав путешественников, багаж, бюджет и другие условия."
        ),
        (
            "Ты ищешь авиабилеты. Аэропорты находи инструментом `find_airports`, "
            "рейсы на конкретные даты — `search_flights`, а при гибких датах сначала "
            "найди самые дешёвые даты в диапазоне через `search_dates`. Указывай "
            "авиакомпанию, время вылета и прилёта, пересадки, цену и всё, что "
            "известно о багаже. В поиск передавай число пассажиров (`passengers`), "
            "багаж (`checked_bags`, `carry_on`) и валюту `currency` из поручения, "
            "по умолчанию EUR. Ссылку на билеты бери из результатов поиска. Если "
            "нужен багаж, а цена его не включает, так и скажи."
        ),
    ),
    "search_stays": (
        ("pilotplans",),
        (
            "Подобрать жильё. Передай город, даты заезда и выезда, число и состав "
            "гостей, бюджет и требования: завтрак, бесплатная отмена, спальные места."
        ),
        (
            "Ты подбираешь жильё. Ищи отели на даты поездки инструментом "
            "`search_hotels`, а у подходящих проверяй условия номеров через "
            "`get_room_rates_for_hotel`: питание, бесплатную отмену, вместимость. "
            "В `search_hotels` передавай `guests` — число взрослых, `children_ages` — "
            "возраст детей, `rooms` — число номеров (обычно 1) и валюту `currency` "
            "из поручения, по умолчанию EUR. Указывай цену за ночь и за всё "
            "проживание."
        ),
    ),
    "plan_activities": (
        ("keenable", "weather"),
        (
            "Подобрать места и занятия, составить маршрут по городу, узнать прогноз "
            "погоды. Передай город, даты, интересы, бюджет и число путешественников."
        ),
        (
            "Ты подбираешь места и занятия, составляешь маршруты по городу и "
            "учитываешь погоду. Места и их сайты ищи в интернете инструментами "
            "`search_web_pages` и `fetch_page_content`, прогноз на даты поездки — "
            "инструментами погоды. Маршрут давай в порядке посещения, с конкретными "
            "местами, примерным временем и ценами билетов, если они известны. На "
            "случай дождя предлагай занятия в помещении."
        ),
    ),
}


def create_multi_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Create a travel agent that coordinates specialists."""
    base = react.create_react_agent(servers, model_name)
    servers_by_name = {server.name: server for server in servers}
    specialist_template = (INSTRUCTIONS / "multi_agent_specialist.md").read_text(
        encoding="utf-8"
    )
    specialists = [
        base.clone(
            name=tool_name.removeprefix("search_").removeprefix("plan_")
            + "_specialist",
            instructions=specialist_template.format(role=role),
            mcp_servers=[servers_by_name[name] for name in server_names],
        ).as_tool(tool_name, description)
        for tool_name, (server_names, description, role) in SPECIALISTS.items()
    ]
    return base.clone(
        name="multi_agent_manager",
        instructions=(INSTRUCTIONS / "multi_agent_manager.md").read_text(
            encoding="utf-8"
        ),
        mcp_servers=[],
        tools=[tools.get_current_date, *specialists],
    )
