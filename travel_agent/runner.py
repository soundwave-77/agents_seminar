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
    if isinstance(agent, WorkflowAgent):
        if agent.workflow is None:
            raise ValueError("WorkflowAgent requires a workflow")
        history = await session.get_items()
        user_item = {"role": "user", "content": message}
        config = agents.RunConfig(
            tracing_disabled=tracing_disabled,
            group_id=session.session_id,
        )
        with agents.trace(
            agent.name,
            group_id=session.session_id,
            disabled=tracing_disabled,
        ):
            answer = await agent.workflow(history + [user_item], config, max_turns)
        # Commit only a successful public turn. Drafts and plans stay in traces.
        await session.add_items([user_item, {"role": "assistant", "content": answer}])
        return answer
    result = await agents.Runner.run(
        agent,
        message,
        session=session,
        max_turns=max_turns,
        run_config=agents.RunConfig(
            tracing_disabled=tracing_disabled,
            group_id=session.session_id,
        ),
    )
    return str(result.final_output)
