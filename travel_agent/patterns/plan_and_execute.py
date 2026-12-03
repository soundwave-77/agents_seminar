
from dataclasses import dataclass

from agents import Agent, RunConfig
from agents.mcp import MCPServer
from pydantic import BaseModel, Field

from travel_agent.patterns.react import create_react_agent
from travel_agent.patterns.workflow import WorkflowAgent, run_stage


class TravelPlan(BaseModel):
    clarification: str = Field(
        description="Question for missing essential details, otherwise empty."
    )
    steps: list[str] = Field(
        min_length=1,
        max_length=3,
        description="One to three concrete tasks. For clarification, use one task: ask the question.",
    )


@dataclass
class PlanAndExecuteAgent(WorkflowAgent):
    planner: Agent | None = None
    executor: Agent | None = None
    synthesizer: Agent | None = None

    async def answer(self, history: list, config: RunConfig, max_turns: int) -> str:
        planned = await run_stage(self.planner, history, config, max_turns)
        plan: TravelPlan = planned.final_output
        if plan.clarification.strip():
            return plan.clarification
        context = history + [
            {"role": "user", "content": "Сохранённый план:\n" + plan.model_dump_json()}
        ]
        for index, step in enumerate(plan.steps, start=1):
            result = await run_stage(
                self.executor,
                context
                + [
                    {
                        "role": "user",
                        "content": f"Выполни шаг {index}/{len(plan.steps)}: {step}. "
                        "Используй результаты предыдущих шагов. Сохрани факты, цены, "
                        "ссылки и ограничения для итогового ответа. Не выполняй другие шаги.",
                    }
                ],
                config,
                max_turns,
            )
            context = result.to_input_list()
        final = await run_stage(
            self.synthesizer,
            context
            + [
                {
                    "role": "user",
                    "content": "Собери итоговый ответ на запрос пользователя по результатам "
                    "всех шагов. Проверь согласованность бюджета, дат и маршрута. "
                    "Не показывай внутренний план. Не придумывай отсутствующие данные; "
                    "честно укажи, что узнать не удалось.",
                }
            ],
            config,
            max_turns,
        )
        return str(final.final_output)


def create_plan_and_execute_agent(servers: list[MCPServer], model_name: str) -> Agent:
    base = create_react_agent(servers, model_name)
    planner = base.clone(
        name="travel_planner",
        tools=[],
        mcp_servers=[],
        output_type=TravelPlan,
        instructions="Верни только JSON по схеме TravelPlan, с полями clarification и steps. "
        "Ты только планировщик, не отвечай на задачу вместо исполнителя. "
        "Всегда заполняй steps: от одного до трёх конкретных шагов, даже для простого расчёта. "
        "Учти всю историю и "
        "последние изменения условий. Если не хватает критически важных данных, "
        "верни краткий вопрос в clarification и один шаг steps: задать этот вопрос. Иначе clarification "
        "пустой, а steps содержит от одного до трёх конкретных последовательных "
        "шагов для исполнителя с инструментами поиска. Объединяй связанные задачи. "
        "Для простого вопроса достаточно одного шага. Сам не придумывай результаты. "
        "Правила для планируемого ответа:\n" + base.instructions,
    )
    return PlanAndExecuteAgent(
        name="plan_and_execute_travel_agent",
        model=base.model,
        model_settings=base.model_settings,
        instructions=base.instructions,
        planner=planner,
        executor=base.clone(name="travel_executor"),
        synthesizer=base.clone(name="travel_synthesizer", tools=[], mcp_servers=[]),
    )
