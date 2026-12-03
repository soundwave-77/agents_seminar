from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial

import agents
from agents import Agent, RunResult, Session, TResponseInputItem
from agents.run import DEFAULT_MAX_TURNS

type RunStep = Callable[[Agent, list[TResponseInputItem]], Awaitable[RunResult]]


@dataclass(kw_only=True)
class WorkflowAgent(Agent):
    respond: Callable[[list[TResponseInputItem], RunStep], Awaitable[str]]


async def run_agent(
    agent: Agent,
    message: str,
    session: Session,
    *,
    max_turns: int | None = DEFAULT_MAX_TURNS,
    tracing_disabled: bool = False,
) -> str:
    """Run one user turn with the given agent and dialogue session."""
    run = partial(
        agents.Runner.run,
        max_turns=max_turns,
        run_config=agents.RunConfig(
            tracing_disabled=tracing_disabled,
            group_id=session.session_id,
        ),
    )
    if isinstance(agent, WorkflowAgent):
        user = {"role": "user", "content": message}
        history = [*await session.get_items(), user]
        with agents.trace(
            agent.name, group_id=session.session_id, disabled=tracing_disabled
        ):
            answer = await agent.respond(history, run)
        # Черновики, план и замечания остаются внутри текущего хода.
        await session.add_items([user, {"role": "assistant", "content": answer}])
        return answer

    result = await run(agent, message, session=session)
    return str(result.final_output)
