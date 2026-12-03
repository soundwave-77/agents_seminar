from agents import Agent, MaxTurnsExceeded, RunConfig, Runner, RunResult
from agents.items import TResponseInputItem
from agents.run import DEFAULT_MAX_TURNS


async def run_search(
    agent: Agent,
    items: list[TResponseInputItem],
    *,
    max_turns: int | None,
    run_config: RunConfig,
) -> RunResult:
    try:
        return await Runner.run(
            agent,
            items,
            max_turns=DEFAULT_MAX_TURNS if max_turns is None else max_turns,
            run_config=run_config,
        )
    except MaxTurnsExceeded as error:
        if error.run_data is None:
            raise
        observations = [item.to_input_item() for item in error.run_data.new_items]

    return await Runner.run(
        agent.clone(name=f"{agent.name}_finish", tools=[], mcp_servers=[]),
        [
            *items,
            *observations,
            {
                "role": "user",
                "content": (
                    "Лимит поиска достигнут. Заверши задачу по уже полученным данным. "
                    "Явно укажи, какие сведения не удалось подтвердить."
                ),
            },
        ],
        max_turns=1,
        run_config=run_config,
    )
