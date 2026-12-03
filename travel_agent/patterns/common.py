import pathlib

import agents
import openai.types.shared
from agents import Agent
from agents.mcp import MCPServer

INSTRUCTIONS_DIR = pathlib.Path(__file__).parent / "instructions"


def load_instructions(*names: str) -> str:
    return "\n\n".join(
        (INSTRUCTIONS_DIR / f"{name}.md").read_text(encoding="utf-8") for name in names
    )


def build_agent(
    *,
    name: str,
    instructions: str,
    model_name: str,
    servers: list[MCPServer] | None = None,
    tools: list | None = None,
    handoff_description: str | None = None,
) -> Agent:
    model = agents.OpenAIProvider(use_responses=False).get_model(model_name)
    return Agent(
        name=name,
        instructions=instructions,
        handoff_description=handoff_description,
        model=model,
        model_settings=agents.ModelSettings(
            top_p=1,
            temperature=0,
            reasoning=openai.types.shared.Reasoning(effort="medium"),
        ),
        mcp_servers=servers or [],
        tools=tools or [],
    )


def pick_servers(servers: list[MCPServer], *names: str) -> list[MCPServer]:
    return [server for server in servers if server.name in names]
