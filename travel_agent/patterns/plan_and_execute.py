from agents import Agent, TResponseInputItem
from agents.mcp import MCPServer

from travel_agent.patterns.react import create_react_agent
from travel_agent.runner import RunStep, WorkflowAgent


def create_plan_and_execute_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Create a travel agent that plans and executes a sequence of steps."""
    executor = create_react_agent(servers, model_name).clone(name="travel_executor")
    planner = Agent(
        name="travel_planner",
        model=executor.model,
        model_settings=executor.model_settings,
        instructions=(
            "Составь короткий план ответа на последний запрос с учётом всей переписки. "
            "Дай от одного до трёх действий, каждое с новой строки, без преамбулы. "
            "Укажи зависимости шагов. Для простого вопроса или если сначала нужны "
            "уточнения, достаточно одного действия. Не включай оформление ответа "
            "отдельным шагом: исполнитель сделает это в конце."
        ),
    )

    async def respond(history: list[TResponseInputItem], run: RunStep) -> str:
        plan = (await run(planner, history)).final_output.strip()
        steps = "\n".join(
            line.strip() for line in plan.splitlines() if line.strip()
        ).split("\n", 2)
        results = []
        for index, step in enumerate(steps, 1):
            instruction = (
                f"План на этот ход:\n{plan}\n\n"
                f"Выполни шаг {index}: {step}\n\n" + "\n".join(results)
            )
            if index == len(steps):
                instruction += "\nОбъедини результаты всех шагов и ответь пользователю."
            else:
                instruction += (
                    "\nСохрани для следующего шага конкретные данные, цены и ссылки."
                )
            result = await run(
                executor, [*history, {"role": "user", "content": instruction}]
            )
            results.append(f"Результат шага {index}: {result.final_output}")
        return result.final_output

    return WorkflowAgent(
        name="Plan-and-Execute",
        model=executor.model,
        model_settings=executor.model_settings,
        respond=respond,
    )
