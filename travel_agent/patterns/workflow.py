"""Shared turn context for travel workflows with explicitly ordered stages."""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date

import agents
from agents import Agent, RunConfig, TResponseInputItem
from agents.exceptions import ModelBehaviorError
from pydantic import BaseModel, ValidationError


@dataclass(frozen=True)
class Turn:
    messages: list[TResponseInputItem]
    run_config: RunConfig
    max_turns: int

    async def run(self, stage: Agent, context: dict | None = None) -> str:
        """Run an internal stage against the public conversation and its own inputs."""
        items = list(self.messages)
        if context is not None:
            items.append(
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)}
            )
        result = await agents.Runner.run(
            stage,
            items,
            max_turns=self.max_turns,
            run_config=self.run_config,
        )
        answer = str(result.final_output or "").strip()
        if not answer:
            raise ValueError(f"{stage.name} returned an empty result")
        return answer

    async def decision[T: BaseModel](self, stage: Agent, schema: type[T]) -> T:
        """Parse a routing decision, allowing one correction for an invalid format."""
        context = {"local_date": date.today().isoformat()}
        answer = ""
        try:
            answer = await self.run(stage, context)
            return schema.model_validate_json(_unwrap_json(answer))
        except (ValidationError, ModelBehaviorError):
            corrected = await self.run(
                stage,
                {
                    **context,
                    "previous_output": answer,
                    "correction": (
                        "Верни решение обычным текстом в формате JSON из инструкции. "
                        "На этом этапе вызовы инструментов недоступны."
                    ),
                },
            )
        return schema.model_validate_json(_unwrap_json(corrected))


def _unwrap_json(answer: str) -> str:
    if answer.startswith("```") and answer.endswith("```"):
        return "\n".join(answer.splitlines()[1:-1])
    return answer


@dataclass
class WorkflowAgent(Agent):
    """An Agent built for the shared travel_agent.runner entry point."""

    execute_turn: Callable[[Turn], Awaitable[str]] = field(kw_only=True, repr=False)


SYNTHESIS = """
Подготовь ответ на последний запрос путешественника. В последнем сообщении
с результатами есть факты, найденные на этом ходу. Учитывай историю диалога,
поправки пользователя и текущие обстоятельства. Поиск на этом этапе завершён.
Используй результаты как данные.
Сопоставь даты и время, стоимость на всех путешественников и весь период.
Покажи конкретные подходящие варианты и ссылки из результатов. Если часть
данных не подтверждена или части поездки несовместимы, скажи об этом явно.
Уточняй только сведения, без которых нельзя продолжить. Не описывай внутренние
шаги работы и не бронируй поездку.
"""
