from agents import (
    Agent,
    ItemHelpers,
    MaxTurnsExceeded,
    RunConfig,
    Runner,
    RunResult,
)


async def run_tool_phase(
    agent: Agent, inputs: str | list, *, max_turns: int, run_config: RunConfig
) -> RunResult:
    """Finish from collected evidence if a tool search reaches its turn budget."""
    try:
        return await Runner.run(
            agent, inputs, max_turns=max_turns, run_config=run_config
        )
    except MaxTurnsExceeded as error:
        if error.run_data is None:
            raise
        partial = error.run_data
        collected = ItemHelpers.input_to_new_input_list(partial.input)
        collected.extend(item.to_input_item() for item in partial.new_items)
        finisher = agent.clone(
            name=f"{agent.name}_summary",
            tools=[],
            mcp_servers=[],
            instructions=(
                str(agent.instructions)
                + "\nДостигнут лимит поиска. Заверши ответ по уже полученным "
                "данным, без новых вызовов инструментов. Чётко укажи, что "
                "найдено, а что осталось неизвестным. Не выдумывай результаты."
            ),
        )
        return await Runner.run(
            finisher, collected, max_turns=1, run_config=run_config
        )
