import pathlib

import agents
import openai.types.shared
from agents import Agent
from agents.mcp import MCPServer

from travel_agent import tools

KNOWN_SERVER_NAMES = frozenset({"fli", "pilotplans", "keenable", "weather"})


def _select_servers(
    servers_by_name: dict[str, MCPServer],
    *names: str,
) -> list[MCPServer]:
    return [
        server for name in names if (server := servers_by_name.get(name)) is not None
    ]


def create_multi_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Create a travel agent that coordinates specialists."""
    model = agents.OpenAIProvider(use_responses=False).get_model(model_name)
    model_settings = agents.ModelSettings(
        top_p=1,
        temperature=0,
        reasoning=openai.types.shared.Reasoning(effort="medium"),
    )

    instructions_dir = pathlib.Path(__file__).parent / "instructions"
    servers_by_name = {server.name: server for server in servers}
    extra_servers = [
        server for server in servers if server.name not in KNOWN_SERVER_NAMES
    ]

    flights_agent = Agent(
        name="flights_specialist",
        instructions=(instructions_dir / "multi_flights.md").read_text(
            encoding="utf-8",
        ),
        model=model,
        model_settings=model_settings,
        mcp_servers=_select_servers(servers_by_name, "fli", "keenable"),
        tools=[tools.get_current_date],
    )
    stays_agent = Agent(
        name="stays_specialist",
        instructions=(instructions_dir / "multi_stays.md").read_text(
            encoding="utf-8",
        ),
        model=model,
        model_settings=model_settings,
        mcp_servers=_select_servers(servers_by_name, "pilotplans"),
        tools=[tools.get_current_date],
    )
    leisure_agent = Agent(
        name="leisure_specialist",
        instructions=(instructions_dir / "multi_leisure.md").read_text(
            encoding="utf-8",
        ),
        model=model,
        model_settings=model_settings,
        mcp_servers=_select_servers(servers_by_name, "keenable"),
        tools=[tools.get_current_date],
    )
    weather_agent = Agent(
        name="weather_specialist",
        instructions=(instructions_dir / "multi_weather.md").read_text(
            encoding="utf-8",
        ),
        model=model,
        model_settings=model_settings,
        mcp_servers=_select_servers(servers_by_name, "weather"),
        tools=[tools.get_current_date],
    )

    coordinator_instructions = (instructions_dir / "multi_coordinator.md").read_text(
        encoding="utf-8"
    )

    return Agent(
        name="multi_travel_coordinator",
        instructions=coordinator_instructions,
        model=model,
        model_settings=model_settings,
        mcp_servers=extra_servers,
        tools=[
            tools.get_current_date,
            flights_agent.as_tool(
                tool_name="find_flights",
                tool_description=(
                    "Подобрать авиарейсы, гибкие даты и тарифы с учетом багажа "
                    "и получить ссылки на сайты авиакомпаний"
                ),
                max_turns=8,
            ),
            stays_agent.as_tool(
                tool_name="find_stays",
                tool_description=(
                    "Подобрать отели и жилье с проверкой номеров, завтраков, "
                    "бесплатной отмены и прямыми ссылками"
                ),
                max_turns=8,
            ),
            leisure_agent.as_tool(
                tool_name="find_activities",
                tool_description=(
                    "Подобрать достопримечательности, музеи, кафе и маршруты "
                    "с реальными ссылками"
                ),
                max_turns=6,
            ),
            weather_agent.as_tool(
                tool_name="check_weather",
                tool_description=(
                    "Узнать текущую погоду и почасовой прогноз по городу и датам"
                ),
                max_turns=5,
            ),
        ],
    )
