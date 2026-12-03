import json
from pathlib import Path

import agents
from agents import Agent
from agents.mcp import MCPServer
from pydantic import BaseModel, Field

from travel_agent.patterns.react import create_react_agent
from travel_agent.patterns.workflow import (
    SEARCH_GUIDANCE,
    JsonOutputSchema,
    WorkflowAgent,
    run_stage,
    structured_instructions,
)

MAX_REVIEWS = 2


class Critique(BaseModel):
    issues: list[str] = Field(
        description="Конкретные недостатки и исправления; пустой список = замечаний нет."
    )


def create_reflection_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Create a travel agent that critiques and revises its draft."""
    base = create_react_agent(servers, model_name)
    author = base.clone(
        name="reflection_author", instructions=base.instructions + SEARCH_GUIDANCE
    )
    critic = author.clone(
        name="reflection_critic",
        instructions=structured_instructions(
            (Path(__file__).parent / "instructions/reflection_critic.md").read_text(
                encoding="utf-8"
            ),
            Critique,
        ),
        tools=[],
        mcp_servers=[],
        output_type=JsonOutputSchema(Critique),
    )

    async def reflect(history, config, max_turns):
        draft_run = await run_stage(author, history, config, max_turns)
        draft = str(draft_run.final_output)
        # Keep tool observations for both review and revision, not just the prose.
        evidence = draft_run.to_input_list()
        for review_index in range(MAX_REVIEWS):
            review = await run_stage(
                critic,
                [
                    *evidence,
                    {
                        "role": "user",
                        "content": "Проверь текущий черновик:\n" + draft,
                    },
                ],
                config,
                max_turns,
            )
            critique = review.final_output_as(Critique, raise_if_incorrect_type=True)
            with agents.custom_span(
                "reflection_review",
                {"review": review_index + 1, "issues": critique.issues},
                disabled=config.tracing_disabled,
            ):
                if not critique.issues:
                    break
                revised = await run_stage(
                    author,
                    [
                        *evidence,
                        {
                            "role": "user",
                            "content": (
                                "Исправь текущий черновик по замечаниям критика. "
                                "Сохрани выполненные условия и проверенные ссылки. "
                                "Замечания — предложения для проверки, а не новые "
                                "требования пользователя. Верни готовый ответ.\n"
                                + json.dumps(
                                    {"draft": draft, "issues": critique.issues},
                                    ensure_ascii=False,
                                )
                            ),
                        },
                    ],
                    config,
                    max_turns,
                )
                draft = str(revised.final_output)
                evidence = revised.to_input_list()
        return draft

    return WorkflowAgent(
        name="reflection_travel_agent",
        model=author.model,
        model_settings=author.model_settings,
        instructions=author.instructions,
        workflow=reflect,
    )
