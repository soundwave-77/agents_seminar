import agents
from agents import Agent, Session
from agents.items import TResponseInputItem
from agents.run import DEFAULT_MAX_TURNS

from travel_agent.patterns.plan_and_execute import PlanAndExecuteAgent
from travel_agent.patterns.reflection import ReflectionAgent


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
    if isinstance(agent, (ReflectionAgent, PlanAndExecuteAgent)):
        user_item: TResponseInputItem = {"role": "user", "content": message}
        items = [*await session.get_items(), user_item]
        with agents.trace(
            agent.name, group_id=session.session_id, disabled=tracing_disabled
        ):
            answer = await agent.run_turn(
                items, max_turns=max_turns, run_config=run_config
            )
        await session.add_items([user_item, {"role": "assistant", "content": answer}])
        return answer

    result = await agents.Runner.run(
        agent,
        message,
        session=session,
        max_turns=max_turns,
        run_config=run_config,
    )
    return str(result.final_output)
