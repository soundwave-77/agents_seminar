import json
from dataclasses import dataclass

from agents import Agent, RunConfig
from agents.items import TResponseInputItem
from agents.mcp import MCPServer

from travel_agent.patterns.react import create_react_agent
from travel_agent.runner import WorkflowAgent, run_stage

MAX_STEPS = 3


def _parse_plan(output: str) -> list[str]:
    plan = output.strip()
    if plan.startswith("```") and plan.endswith("```"):
        plan = plan.partition("\n")[2].removesuffix("```").strip()

    try:
        steps = json.loads(plan)
    except json.JSONDecodeError:
        steps = None
    if isinstance(steps, list) and all(
        isinstance(step, str) and step.strip() for step in steps
    ):
        return [step.strip() for step in steps[:MAX_STEPS]]
    return [
        "Выполни текущий запрос с доступными инструментами или выяви недостающие условия."
    ]


@dataclass(kw_only=True)
class PlanAndExecuteAgent(WorkflowAgent):
    planner: Agent
    executor: Agent

    async def respond(
        self,
        history: list[TResponseInputItem],
        *,
        max_turns: int,
        run_config: RunConfig,
    ) -> str:
        planning = await run_stage(
            self.planner,
            history,
            max_turns=max_turns,
            run_config=run_config,
        )
        plan = _parse_plan(planning)
        completed = []
        for step in plan:
            work = json.dumps(
                {"текущий шаг": step, "выполненные шаги": completed},
                ensure_ascii=False,
            )
            result = await run_stage(
                self.executor,
                [*history, {"role": "user", "content": work}],
                max_turns=max_turns,
                run_config=run_config,
            )
            completed.append({"шаг": step, "результат": result})

        evidence = json.dumps(completed, ensure_ascii=False)
        return await run_stage(
            self,
            [
                *history,
                {"role": "user", "content": f"Результаты шагов плана:\n{evidence}"},
            ],
            max_turns=max_turns,
            run_config=run_config,
        )


def create_plan_and_execute_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Создать планировщика, исполнителя с инструментами и автора итогового ответа."""
    template = create_react_agent(servers, model_name)
    planner = Agent(
        name="travel_planner",
        model=template.model,
        model_settings=template.model_settings,
        instructions=(
            "Составь план ответа на последний запрос о путешествии. Используй весь диалог, "
            "учитывая уточнения, уже найденные варианты и обязательные ограничения. "
            f"Верни JSON-массив из 0–{MAX_STEPS} строк, по одной конкретной подзадаче на строку. "
            "Расположи шаги так, чтобы сначала получать сведения, от которых зависят дальнейшие шаги. "
            "Для одного поиска достаточно одного шага. Пустой массив [] используй, если нужен "
            "только уточняющий вопрос или можно ответить по уже полученным данным. "
            "Не включай в план отдельный шаг для написания ответа."
        ),
    )
    executor = template.clone(
        name="travel_step_executor",
        instructions=(
            f"{template.instructions}\n\n"
            "В последнем сообщении переданы текущий шаг и результаты уже выполненных шагов. "
            "Выполни только текущий шаг с учётом всего диалога и предыдущих результатов. "
            "Верни краткие рабочие данные для сборки ответа: факты, условия, даты, "
            "цены с единицами и ссылками, а также то, что не удалось подтвердить."
        ),
    )
    return PlanAndExecuteAgent(
        name="travel_answer_writer",
        model=template.model,
        model_settings=template.model_settings,
        instructions=(
            f"{template.instructions}\n\n"
            "Собери ответ на последний запрос пользователя из результатов шагов и подтверждённых "
            "данных диалога. Сохрани точные ссылки и условия. Если вывод сделать нельзя, "
            "укажи, каких данных не хватает, и при необходимости задай короткий вопрос. "
            "Не показывай внутренний план и промежуточные сообщения."
        ),
        planner=planner,
        executor=executor,
    )
