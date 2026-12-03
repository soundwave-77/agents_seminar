import json

from agents import Agent, Runner, function_tool
from agents.mcp import MCPServer

from travel_agent.patterns.react import create_react_agent


def create_plan_and_execute_agent(servers: list[MCPServer], model_name: str) -> Agent:
    """Plan once per request; let successive steps reuse verified findings."""
    executor = create_react_agent(servers, model_name)
    executor.name = "travel_step_executor"
    base = executor.instructions
    executor.instructions = f"""{base}
Выполни только текущий шаг плана. Используй уже найденные результаты.
Верни факты, ссылки, цены и пробелы в данных для следующего шага."""

    @function_tool
    async def execute_plan(requirements: str, steps: list[str]) -> str:
        """Выполни согласованный план. Передай все актуальные условия и 1–3 шага."""
        if not 1 <= len(steps) <= 3:
            return "Объедини связанные действия в 1–3 шага и передай план снова."
        # The tool-call arguments preserve the original plan in dialogue history.
        results = []
        for step in steps:
            payload = {
                "условия": requirements,
                "план": steps,
                "текущий шаг": step,
                "предыдущие результаты": results,
            }
            result = await Runner.run(executor, json.dumps(payload, ensure_ascii=False))
            results.append({"шаг": step, "результат": str(result.final_output)})
        return json.dumps(results, ensure_ascii=False)

    return Agent(
        name="travel_planner",
        model=executor.model,
        model_settings=executor.model_settings,
        instructions=f"""{base}
Если не хватает обязательных условий, задай короткий вопрос. Когда они известны,
составь упорядоченный план и передай его в execute_plan. Включи в requirements
ограничения из предыдущих реплик. Планируй только новый запрос, избегай повторного
поиска. Сведи результаты шагов в один ответ с общей стоимостью и ссылками.""",
        tools=[execute_plan],
    )
