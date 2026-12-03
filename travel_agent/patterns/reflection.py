import pathlib
from typing import Any

import agents
from agents import Agent
from agents.mcp import MCPServer
from agents.tool_context import ToolContext

from travel_agent import tools
from travel_agent.patterns import react

INSTRUCTIONS = pathlib.Path(__file__).parent / "instructions"
MAX_REVIEWS = 2
APPROVED = "ЗАМЕЧАНИЙ НЕТ"


def _dialogue(items: list[Any]) -> str:
    lines = []
    for item in items:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
            continue
        content = item.get("content")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        if content:
            author = "Пользователь" if item["role"] == "user" else "Помощник"
            lines.append(f"{author}: {content}")
    return "\n\n".join(lines)


def create_reflection_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Create a travel agent that critiques and revises its draft."""
    author = react.create_react_agent(servers, model_name)
    critic = author.clone(
        name="reflection_critic",
        instructions=(INSTRUCTIONS / "reflection_critic.md").read_text(
            encoding="utf-8"
        ),
        mcp_servers=[],
        tools=[tools.get_current_date],
    )

    @agents.function_tool
    async def review_draft(ctx: ToolContext, draft: str) -> str:
        reviews = getattr(ctx.usage, "reflection_reviews", 0)
        if reviews >= MAX_REVIEWS:
            return (
                "Лимит проверок исчерпан. Отправь пользователю ответ, исправленный "
                "по последним замечаниям, без новой проверки."
            )
        ctx.usage.reflection_reviews = reviews + 1
        result = await agents.Runner.run(
            critic,
            f"## Диалог\n\n{_dialogue(ctx.turn_input)}\n\n## Черновик ответа\n\n{draft}",
            max_turns=3,
        )
        remarks = str(result.final_output).strip()
        if remarks.startswith(APPROVED):
            return f"{APPROVED}. Отправь пользователю этот черновик без изменений."
        if reviews + 1 >= MAX_REVIEWS:
            return (
                f"{remarks}\n\nЭто была последняя проверка: исправь ответ по "
                "замечаниям и отправь его пользователю без новой проверки."
            )
        return (
            f"{remarks}\n\nИсправь ответ по замечаниям и снова отправь его на проверку."
        )

    return author.clone(
        name="reflection_author",
        instructions=author.instructions
        + (INSTRUCTIONS / "reflection_author.md").read_text(encoding="utf-8"),
        tools=[*author.tools, review_draft],
    )
