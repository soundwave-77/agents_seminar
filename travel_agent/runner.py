import agents
from agents import Agent, Session
from agents.run import DEFAULT_MAX_TURNS

from travel_agent.patterns.workflow import Turn, WorkflowAgent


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
        request = {"role": "user", "content": message}
        turn = Turn(
            messages=[*await session.get_items(), request],
            run_config=config,
            max_turns=DEFAULT_MAX_TURNS if max_turns is None else max_turns,
        )
        with agents.trace(
            agent.name, group_id=session.session_id, disabled=tracing_disabled
        ):
            answer = await agent.execute_turn(turn)
        await session.add_items([request, {"role": "assistant", "content": answer}])
        return answer

    result = await agents.Runner.run(
        agent,
        message,
        session=session,
        max_turns=max_turns,
        run_config=config,
    )
    return str(result.final_output)
