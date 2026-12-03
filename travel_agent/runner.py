import agents
from agents import Agent, Session
from agents.run import DEFAULT_MAX_TURNS

from travel_agent.patterns.plan_and_execute import (
    PlanAndExecuteAgent,
    run_plan_and_execute,
)
from travel_agent.patterns.reflection import ReflectionAgent, run_reflection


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
    if isinstance(agent, ReflectionAgent):
        return await run_reflection(
            agent,
            message,
            session,
            max_turns=max_turns,
            run_config=run_config,
        )
    if isinstance(agent, PlanAndExecuteAgent):
        return await run_plan_and_execute(
            agent, message, session, max_turns=max_turns, run_config=run_config
        )
    result = await agents.Runner.run(
        agent,
        message,
        session=session,
        max_turns=max_turns,
        run_config=run_config,
    )
    return str(result.final_output)
