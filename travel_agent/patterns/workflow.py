"""Deterministic workflows over SDK agents; state belongs to one user turn."""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import agents
from agents import Agent, RunConfig, TResponseInputItem
from pydantic import BaseModel

SEARCH_GUIDANCE = (
    "\nЕсли источник вернул пустую выдачу или ошибку, попробуй не более одного "
    "существенно отличающегося запроса к нему. Не повторяй одинаковый поиск. "
    "Затем закончи ответ по найденным данным и явно укажи, чего узнать не удалось."
)


class JsonOutputSchema(agents.AgentOutputSchema):
    """Some compatible proxies return a fenced JSON object despite strict mode."""

    def validate_json(self, json_str: str):
        text = json_str.strip()
        if text.startswith("```json\n") and text.endswith("\n```"):
            text = text[len("```json\n") : -len("\n```")]
        return super().validate_json(text)


def structured_instructions(instructions: str, schema: type[BaseModel]) -> str:
    # Also describe the schema in the prompt: proxies may downgrade json_schema.
    return (
        instructions + "\nВерни только JSON-объект без Markdown и блоков кода. "
        "Строго соблюдай типы полей следующей JSON Schema:\n"
        + json.dumps(schema.model_json_schema(), ensure_ascii=False)
    )


@dataclass
class WorkflowAgent(Agent):
    workflow: (
        Callable[[list[TResponseInputItem], RunConfig, int | None], Awaitable[str]]
        | None
    ) = None


async def run_stage(
    agent: Agent,
    history: list[TResponseInputItem],
    config: RunConfig,
    max_turns: int | None,
) -> agents.RunResult:
    """Internal stages inherit tracing and the caller's SDK turn limit."""
    try:
        return await agents.Runner.run(
            agent, history, run_config=config, max_turns=max_turns
        )
    except agents.MaxTurnsExceeded as error:
        # Never ask the generator to repeat a whole expensive search loop.
        # One tool-free completion uses the observations already obtained.
        evidence = (
            [item.to_input_item() for item in error.run_data.new_items]
            if error.run_data is not None
            else []
        )
        finalizer = agent.clone(
            name=agent.name + "_limited",
            tools=[],
            mcp_servers=[],
            handoffs=[],
        )
        with agents.custom_span(
            "search_limit_reached",
            {"agent": agent.name, "max_turns": max_turns},
            disabled=config.tracing_disabled,
        ):
            return await agents.Runner.run(
                finalizer,
                [
                    *history,
                    *evidence,
                    {
                        "role": "user",
                        "content": (
                            "Достигнут лимит поиска. Больше инструментов нет. "
                            "Заверши текущую задачу по уже полученным результатам. "
                            "Явно укажи, какие части запроса не удалось выполнить. "
                            "Не выдумывай цены, ссылки, доступность или погоду."
                        ),
                    },
                ],
                run_config=config,
                max_turns=max_turns,
            )
