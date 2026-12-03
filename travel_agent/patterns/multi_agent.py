from agents import Agent
from agents.mcp import MCPServer

from travel_agent import tools
from travel_agent.patterns import common

_SPECIALISTS = (
    (
        "flights_specialist",
        ("fli",),
        (
            "Ты специалист по авиабилетам: ищешь перелёты и сравниваешь варианты по "
            "цене, времени и пересадкам."
        ),
        "Ищет перелёты. Вход: города, даты, число пассажиров, бюджет и пожелания.",
    ),
    (
        "lodging_specialist",
        ("pilotplans",),
        (
            "Ты специалист по жилью: подбираешь отели и апартаменты под даты, "
            "бюджет, число гостей и пожелания."
        ),
        "Ищет жильё. Вход: город, даты, число гостей, бюджет и пожелания.",
    ),
    (
        "activities_specialist",
        ("keenable",),
        (
            "Ты специалист по местам и досугу: находишь достопримечательности, "
            "рестораны и занятия и выстраиваешь из них маршрут с порядком посещения."
        ),
        "Ищет места и занятия, составляет маршрут. Вход: город, число дней, интересы.",
    ),
    (
        "weather_specialist",
        ("weather",),
        (
            "Ты специалист по погоде: сообщаешь прогноз или типичную погоду для "
            "города и дат и кратко говоришь, как она влияет на планы."
        ),
        "Сообщает погоду. Вход: город и даты.",
    ),
)


def create_multi_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Create a travel agent that coordinates specialists."""
    specialist_tools = []
    for tool_name, server_names, role, description in _SPECIALISTS:
        specialist = common.build_agent(
            name=tool_name,
            instructions=f"{role}\n{common.load_instructions('specialist_common')}",
            model_name=model_name,
            servers=common.pick_servers(servers, *server_names),
            tools=[tools.get_current_date],
        )
        specialist_tools.append(
            specialist.as_tool(tool_name=tool_name, tool_description=description)
        )

    return common.build_agent(
        name="multi_agent_travel_coordinator",
        instructions=common.load_instructions("react", "multi_orchestrator"),
        model_name=model_name,
        tools=[tools.get_current_date, *specialist_tools],
    )
