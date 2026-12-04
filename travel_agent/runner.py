import agents
from agents import Agent, Session
from agents.run import DEFAULT_MAX_TURNS

from travel_agent.patterns import plan_and_execute, reflection
from travel_agent.patterns.bounded import limit_tool_context


async def run_agent(
    agent: Agent,
    message: str,
    session: Session,
    *,
    max_turns: int | None = DEFAULT_MAX_TURNS,
    tracing_disabled: bool = False,
) -> str:
    """Run one user turn with the given agent and dialogue session."""
    workflows = {
        reflection.AGENT_NAME: reflection.run_reflection,
        plan_and_execute.AGENT_NAME: plan_and_execute.run_plan_and_execute,
    }
    if workflow := workflows.get(getattr(agent, "name", None)):
        config = agents.RunConfig(
            call_model_input_filter=limit_tool_context,
            tracing_disabled=tracing_disabled,
            group_id=session.session_id,
        )
        with agents.trace(
            agent.name, group_id=session.session_id, disabled=tracing_disabled
        ):
            return await workflow(
                agent,
                message,
                session,
                max_turns=DEFAULT_MAX_TURNS if max_turns is None else max_turns,
                run_config=config,
            )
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
