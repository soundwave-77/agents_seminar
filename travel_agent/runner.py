import agents
from agents import Agent, Session
from agents.run import DEFAULT_MAX_TURNS

PATTERN_TOOL_MAX_TURNS = 20


def _tool_turn_limit(max_turns: int | None) -> int | None:
    """Keep an explicit unlimited limit, otherwise allow a complete tool plan."""
    if max_turns is None:
        return None
    return max(max_turns, PATTERN_TOOL_MAX_TURNS)


def _reflection_agents(agent: Agent) -> tuple[Agent, Agent] | None:
    """Return Reflection's critic and reviser if this is a Reflection author."""
    critic = getattr(agent, "reflection_critic", None)
    reviser = getattr(agent, "reflection_reviser", None)
    if isinstance(critic, Agent) and isinstance(reviser, Agent):
        return critic, reviser
    return None


def _plan_executor(agent: Agent) -> Agent | None:
    """Return Plan-and-Execute's executor if this is its planner."""
    executor = getattr(agent, "plan_executor", None)
    return executor if isinstance(executor, Agent) else None


async def _run_reflection(
    agent: Agent,
    message: str,
    session: Session,
    *,
    max_turns: int | None,
    run_config: agents.RunConfig,
) -> str:
    """Run one bounded author -> critic -> revision cycle."""
    critic, reviser = _reflection_agents(agent)
    history = await session.get_items()
    conversation = [*history, {"role": "user", "content": message}]

    draft_result = await agents.Runner.run(
        agent,
        conversation,
        max_turns=_tool_turn_limit(max_turns),
        run_config=run_config,
    )
    draft = str(draft_result.final_output)
    review_result = await agents.Runner.run(
        critic,
        (
            f"Запрос пользователя:\n{message}\n\n"
            f"Черновик автора:\n{draft}"
        ),
        max_turns=1,
        run_config=run_config,
    )
    review = str(review_result.final_output).strip()

    if review.upper() == "OK":
        answer = draft
    else:
        revised_result = await agents.Runner.run(
            reviser,
            (
                f"Исходный запрос пользователя:\n{message}\n\n"
                f"Черновик:\n{draft}\n\n"
                f"Замечания критика:\n{review}"
            ),
            max_turns=_tool_turn_limit(max_turns),
            run_config=run_config,
        )
        answer = str(revised_result.final_output)

    await session.add_items(
        [
            {"role": "user", "content": message},
            {"role": "assistant", "content": answer},
        ]
    )
    return answer


async def _run_plan_and_execute(
    planner: Agent,
    message: str,
    session: Session,
    *,
    max_turns: int | None,
    run_config: agents.RunConfig,
) -> str:
    """Create a plan, then execute it with the travel tools."""
    executor = _plan_executor(planner)
    assert executor is not None

    history = await session.get_items()
    conversation = [*history, {"role": "user", "content": message}]
    plan_result = await agents.Runner.run(
        planner,
        conversation,
        max_turns=1,
        run_config=run_config,
    )
    plan = str(plan_result.final_output)

    execution_result = await agents.Runner.run(
        executor,
        (
            f"История диалога и текущий запрос:\n{conversation}\n\n"
            f"План, который нужно выполнить:\n{plan}"
        ),
        max_turns=_tool_turn_limit(max_turns),
        run_config=run_config,
    )
    answer = str(execution_result.final_output)

    await session.add_items(
        [
            {"role": "user", "content": message},
            {"role": "assistant", "content": answer},
        ]
    )
    return answer


async def run_agent(
    agent: Agent,
    message: str,
    session: Session,
    *,
    max_turns: int | None = DEFAULT_MAX_TURNS,
    tracing_disabled: bool = False,
) -> str:
    """Run one user turn with the given agent and dialogue session."""
    run_config = agents.RunConfig(
        tracing_disabled=tracing_disabled,
        group_id=session.session_id,
    )
    if _reflection_agents(agent) is not None:
        return await _run_reflection(
            agent,
            message,
            session,
            max_turns=max_turns,
            run_config=run_config,
        )
    if _plan_executor(agent) is not None:
        return await _run_plan_and_execute(
            agent,
            message,
            session,
            max_turns=max_turns,
            run_config=run_config,
        )

    result = await agents.Runner.run(
        agent,
        message,
        session=session,
        max_turns=max_turns,
        run_config=run_config,
    )
    return str(result.final_output)
