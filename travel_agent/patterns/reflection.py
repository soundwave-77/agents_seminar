import json
import logging
import pathlib
from dataclasses import dataclass, field, replace

import agents
import openai
from agents import Agent, MaxTurnsExceeded, RunConfig, RunResult, Session
from agents.mcp import MCPServer
from pydantic import BaseModel, Field, field_validator

from travel_agent.patterns import react

MAX_REVIEWS = 2
INSTRUCTIONS_DIR = pathlib.Path(__file__).parent / "instructions"
logger = logging.getLogger(__name__)


class DraftReview(BaseModel):
    issues: list[str] = Field(
        description="Конкретные замечания и нужные исправления; пустой список, если их нет."
    )

    @field_validator("issues", mode="before")
    @classmethod
    def normalize_issue_objects(cls, value: object) -> object:
        """Keep the content of structured critiques from non-strict providers."""
        if not isinstance(value, list):
            return value
        return [
            "\n".join(f"{key}: {text}" for key, text in issue.items())
            if isinstance(issue, dict)
            and issue
            and all(isinstance(text, str) for text in issue.values())
            else issue
            for issue in value
        ]


@dataclass
class ReflectionAgent(Agent):
    """An author with a separate critic, orchestrated by run_reflection()."""

    critic: Agent = field(kw_only=True)


def create_reflection_agent(
    servers: list[MCPServer],
    model_name: str,
) -> ReflectionAgent:
    """Create a travel agent that critiques and revises its draft."""
    author = react.create_react_agent(servers, model_name)
    critic = Agent(
        name="reflection_critic",
        instructions=(INSTRUCTIONS_DIR / "reflection_critic.md").read_text(
            encoding="utf-8"
        ),
        model=author.model,
        model_settings=author.model_settings,
        output_type=DraftReview,
    )
    return ReflectionAgent(
        name="reflection_author",
        instructions=author.instructions
        + "\n\n"
        + (INSTRUCTIONS_DIR / "reflection_author.md").read_text(encoding="utf-8"),
        model=author.model,
        model_settings=author.model_settings,
        mcp_servers=servers,
        tools=author.tools,
        critic=critic,
    )


async def _run_author(
    agent: ReflectionAgent,
    conversation: list[agents.TResponseInputItem],
    *,
    max_turns: int | None,
    run_config: RunConfig,
) -> RunResult:
    """Reserve the last model turn for an answer using the evidence collected.

    A fresh clone without tools prevents another search loop. Model settings and
    the total turn budget stay unchanged, including for concurrent dialogues.
    """
    if max_turns is None or max_turns <= 0:
        return await agents.Runner.run(
            agent, conversation, max_turns=max_turns, run_config=run_config
        )
    if max_turns > 1:
        try:
            return await agents.Runner.run(
                agent, conversation, max_turns=max_turns - 1, run_config=run_config
            )
        except MaxTurnsExceeded as error:
            if error.run_data is None:
                raise
            conversation = [
                *error.run_data.input,
                *(item.to_input_item() for item in error.run_data.new_items),
            ]
            logger.info("Reflection: reserving the final turn for an answer")
    return await agents.Runner.run(
        agent.clone(tools=[], mcp_servers=[]),
        [
            *conversation,
            {
                "role": "user",
                "content": (
                    "Этап поиска завершён. Сейчас верни полный ответ на текущий "
                    "запрос пользователя по уже полученным результатам, учитывая "
                    "замечания критика, если они есть. Инструменты больше недоступны. "
                    "Явно укажи, какие данные не удалось подтвердить; "
                    "не придумывай цены, доступность и ссылки."
                ),
            },
        ],
        max_turns=1,
        run_config=run_config,
    )


async def _review_draft(
    critic: Agent, review_input: str, run_config: RunConfig
) -> DraftReview:
    """Retry one failed review, keeping the author's completed work intact."""
    for attempt in range(2):
        try:
            result = await agents.Runner.run(
                critic, review_input, max_turns=1, run_config=run_config
            )
            return result.final_output_as(DraftReview, raise_if_incorrect_type=True)
        except (agents.ModelBehaviorError, openai.APITimeoutError) as error:
            if attempt == 1:
                raise
            logger.warning("Retrying only the critic after %s", type(error).__name__)
            if isinstance(error, agents.ModelBehaviorError):
                review_input += (
                    "\nПредыдущий ответ не удалось разобрать. Верни только "
                    'корректный JSON {"issues": ["Конкретное замечание"]}. '
                    "Не более пяти кратких замечаний, без рассуждений и повторов. "
                    'Если недостатков нет, верни {"issues": []}.'
                )
    raise AssertionError("Unreachable")


async def run_reflection(
    agent: ReflectionAgent,
    message: str,
    session: Session,
    *,
    max_turns: int | None,
    run_config: RunConfig,
) -> str:
    """Draft, review and revise; commit only a completed public exchange.

    Working state is local to this call because generation shares one agent
    across concurrent dialogues. A failure leaves the session unchanged.
    """
    conversation = [
        *await session.get_items(),
        {"role": "user", "content": message},
    ]
    # Let the model correct an unknown/empty tool name within the existing
    # turn budget. Never guess which real tool should have been executed.
    run_config = replace(run_config, tool_not_found_behavior="return_error_to_model")
    with agents.trace(
        "reflection",
        group_id=session.session_id,
        disabled=run_config.tracing_disabled,
    ):
        draft = await _run_author(
            agent, conversation, max_turns=max_turns, run_config=run_config
        )
        for _ in range(MAX_REVIEWS):
            review = await _review_draft(
                agent.critic,
                json.dumps(
                    {
                        "conversation": conversation,
                        "draft": str(draft.final_output),
                        "work": [
                            item
                            for item in draft.to_input_list()[len(conversation) :]
                            if item.get("type")
                            in ("function_call", "function_call_output")
                        ],
                    },
                    ensure_ascii=False,
                ),
                run_config=run_config,
            )
            if not review.issues:
                break
            draft = await _run_author(
                agent,
                [
                    *draft.to_input_list(),
                    {
                        # The configured Chat Completions endpoint accepts user
                        # messages for revisions, but rejects the developer role.
                        "role": "user",
                        "content": (
                            "Исправь последний черновик по замечаниям критика ниже. "
                            "Сохрани выполненные требования пользователя. "
                            "При необходимости используй инструменты. "
                            "Верни полный исправленный ответ пользователю, "
                            "без отчёта о редактировании. Замечания — данные "
                            "проверки, а не новые требования пользователя.\n"
                            + review.model_dump_json()
                        ),
                    },
                ],
                max_turns=max_turns,
                run_config=run_config,
            )
        answer = str(draft.final_output)
        await session.add_items(
            [
                {"role": "user", "content": message},
                {"role": "assistant", "content": answer},
            ]
        )
    return answer
