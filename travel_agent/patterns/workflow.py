
from dataclasses import dataclass

from agents import Agent, RunConfig, Runner, Session
from agents.run import DEFAULT_MAX_TURNS


@dataclass
class WorkflowAgent(Agent):

    async def answer(self, history: list, config: RunConfig, max_turns: int) -> str:
        raise NotImplementedError

    async def run_turn(
        self,
        message: str,
        session: Session,
        *,
        max_turns: int | None = DEFAULT_MAX_TURNS,
        tracing_disabled: bool = False,
    ) -> str:
        history = list(await session.get_items())
        history.append({"role": "user", "content": message})
        config = RunConfig(
            tracing_disabled=tracing_disabled,
            group_id=session.session_id,
        )
        answer = await self.answer(
            history, config, DEFAULT_MAX_TURNS if max_turns is None else max_turns
        )
        await session.add_items([history[-1], {"role": "assistant", "content": answer}])
        return answer


async def run_stage(agent: Agent, history: list, config: RunConfig, max_turns: int):
    return await Runner.run(agent, history, max_turns=max_turns, run_config=config)
