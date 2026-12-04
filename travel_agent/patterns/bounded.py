from agents import (
    Agent,
    ItemHelpers,
    MaxTurnsExceeded,
    RunConfig,
    Runner,
    RunResult,
)
from agents.run_config import CallModelData, ModelInputData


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


MAX_TOOL_CHARS = 12_000
TOTAL_TOOL_CHARS = 60_000


def bound_tool_items(items: list) -> list:
    outputs = [item for item in items if item.get("type") == "function_call_output"]
    limit = min(MAX_TOOL_CHARS, TOTAL_TOOL_CHARS // max(1, len(outputs)))
    marker = "\n[Вывод инструмента сокращён; часть данных не показана.]\n"
    bounded = []
    for item in items:
        output = item.get("output")
        if item.get("type") == "function_call_output" and isinstance(output, str) and len(output) > limit:
            tail = min(2_000, limit // 5)
            head = max(0, limit - tail - len(marker))
            shortened = output[:head] + marker[:limit - tail] + (output[-tail:] if tail else "")
            bounded.append({**item, "output": shortened})
        else:
            bounded.append(item)
    return bounded


def limit_tool_context(data: CallModelData) -> ModelInputData:
    return ModelInputData(
        input=bound_tool_items(data.model_data.input),
        instructions=data.model_data.instructions,
    )
