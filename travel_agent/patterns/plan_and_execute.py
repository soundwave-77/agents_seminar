import json

from agents import Agent, Runner, custom_span
from agents.mcp import MCPServer
from pydantic import BaseModel, Field

from travel_agent.patterns.react import create_react_agent
from travel_agent.patterns.workflow import WorkflowAgent

MAX_STEPS = 4


class Plan(BaseModel):
    steps: list[str] = Field(min_length=1, max_length=MAX_STEPS)


def create_plan_and_execute_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Create a travel agent that plans and executes a sequence of steps."""
    base = create_react_agent(servers, model_name)
    planner = base.clone(
        name="travel_planner",
        mcp_servers=[],
        tools=[],
        output_type=Plan,
        instructions=(
            "Составь план ответа на текущий запрос с учётом всей истории диалога. "
            "Верни json с полем steps: от одного до четырёх конкретных шагов "
            "в порядке зависимостей. "
            'Формат строго {"steps": ["описание шага"]}: '
            "steps — массив строк, не объектов. Никаких других полей. "
            "Не выполняй поиск и не выдумывай результаты. Если не хватает обязательных "
            "условий, единственный шаг — сформулировать необходимые уточнения. "
            "Не планируй поиск с выдуманными датами или бюджетом. Не добавляй шаг "
            "сборки ответа: после исполнения он выполняется автоматически."
        ),
    )
    executor = base.clone(
        name="travel_executor",
        instructions=base.instructions + "\n\nТы исполнитель одного шага плана. "
        "Выполни только текущий шаг, учитывая условия исходного диалога и результаты "
        "предыдущих шагов. Пользуйся инструментами для фактов. Сохрани в результате "
        "конкретные варианты, цены с валютой и периодом, ссылки и ограничения поиска. "
        "Не выдавай предположения за найденные данные. Если шаг невозможен, объясни "
        "причину, чтобы сборщик ответа мог сообщить её пользователю.",
    )
    synthesizer = base.clone(
        name="travel_synthesizer",
        mcp_servers=[],
        tools=[],
        instructions=base.instructions + "\n\nСобери итоговый ответ по результатам "
        "исполнения плана. Не добавляй неподтверждённых цен, предложений или ссылок. "
        "Согласуй части поездки, проверь общий бюджет, явно назови пропуски и "
        "неопределённость. Не показывай внутренний план. Если требуется уточнение, "
        "задай только необходимые вопросы.",
    )

    async def workflow(history, config, max_turns):
        planned = await Runner.run(
            planner,
            history,
            run_config=config,
            max_turns=max_turns,
        )
        plan = planned.final_output
        # State belongs to this user turn, never to the shared cached Agent.
        results = []
        with custom_span("travel_plan", data=plan.model_dump()):
            for index, step in enumerate(plan.steps, start=1):
                payload = {
                    "plan": plan.steps,
                    "current_step": step,
                    "previous_results": results,
                }
                step_input = history + [
                    {
                        "role": "user",
                        "content": "Выполни текущий шаг плана:\n"
                        + json.dumps(payload, ensure_ascii=False),
                    }
                ]
                result = await Runner.run(
                    executor,
                    step_input,
                    run_config=config,
                    max_turns=max_turns,
                )
                results.append(
                    {"step": index, "task": step, "result": str(result.final_output)}
                )
            final_input = history + [
                {
                    "role": "user",
                    "content": "Собери ответ по результатам:\n"
                    + json.dumps(results, ensure_ascii=False),
                }
            ]
            final = await Runner.run(
                synthesizer,
                final_input,
                run_config=config,
                max_turns=max_turns,
            )
        return str(final.final_output)

    return WorkflowAgent(
        name="plan_and_execute_travel_agent",
        model=base.model,
        model_settings=base.model_settings,
        workflow=workflow,
    )
