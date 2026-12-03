import agents
from agents import Agent, Session
from agents.run import DEFAULT_MAX_TURNS

from travel_agent.patterns.workflow import WorkflowAgent


async def run_agent(
    agent: Agent,
    message: str,
    session: Session,
    *,
    max_turns: int | None = DEFAULT_MAX_TURNS,
    tracing_disabled: bool = False,
) -> str:
    """Run one user turn with the given agent and dialogue session."""
    config = agents.RunConfig(
        tracing_disabled=tracing_disabled,
        group_id=session.session_id,
    )
    if isinstance(agent, WorkflowAgent):
        history = await session.get_items()
        user_turn = {"role": "user", "content": message}
        with agents.trace(
            agent.name,
            group_id=session.session_id,
            disabled=tracing_disabled,
        ):
            answer = await agent.workflow([*history, user_turn], config, max_turns)
        # Commit only a completed exchange. Internal drafts/plans stay out of memory.
        await session.add_items([user_turn, {"role": "assistant", "content": answer}])
        return answer

    result = await agents.Runner.run(
        agent,
        message,
        session=session,
        max_turns=max_turns,
        run_config=config,
    )
    return str(result.final_output)
