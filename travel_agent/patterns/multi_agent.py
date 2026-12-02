
import agents
import openai.types.shared
from agents import Agent
from agents.mcp import MCPServer

from travel_agent import tools
from travel_agent.patterns.helper import read_instruction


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

    specialist_tools = []
    for server in servers:
        instructions = read_instruction(f"{server.name}.md")
        description = read_instruction(f"{server.name}_tool.md")
        specialist = Agent(
            name=f"{server.name}_agent",
            instructions=instructions,
            model=model,
            model_settings=model_settings,
            mcp_servers=[server],
            tools=[tools.get_current_date],
        )
        specialist_tool = specialist.as_tool(
            tool_name=f"{server.name}_agent",
            tool_description=description,
        )
        specialist_tools.append(specialist_tool)

    manager_instructions = read_instruction("manager.md")
    return Agent(
        name="Travel agents manager",
        instructions=manager_instructions,
        model=model,
        model_settings=model_settings,
        tools=specialist_tools,
    )
