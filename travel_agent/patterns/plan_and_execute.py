import agents
from agents import Agent
from agents.mcp import MCPServer
from pydantic import BaseModel, Field, model_validator

from travel_agent.patterns.react import create_react_agent
from travel_agent.patterns.workflow import SYNTHESIS, Turn, WorkflowAgent


class TravelPlan(BaseModel):
    steps: list[str] = Field(max_length=4)
    question: str | None

    @model_validator(mode="after")
    def validate_plan(self) -> "TravelPlan":
        if bool(self.steps) == bool(self.question and self.question.strip()):
            raise ValueError("Provide either a non-empty plan or a clarification")
        if any(not step.strip() for step in self.steps):
            raise ValueError("Plan steps must be concrete and non-empty")
        return self


PLANNER = """
Ты планировщик помощника по путешествиям. Прочитай диалог целиком и составь план
для последнего запроса. Учитывай уже названные условия и правки пользователя.
Если без критически важного сведения нельзя начать работу, верни один короткий
уточняющий вопрос на языке пользователя. Если что-то уже можно сделать, спланируй это.
Предложи от одного до четырёх конкретных шагов в порядке зависимостей. Например,
сначала определи доступное время прибытия, затем ищи жильё на подходящие даты.
На простом запросе достаточно одного шага. Текущая дата передана в поле local_date.
Верни только JSON с полями steps и question. При наличии плана question равен null.
При уточнении steps — пустой список. Не подбирай варианты и не придумывай данные.
"""

EXECUTOR = """
Ты исполнитель одного шага плана. В последнем сообщении есть текущий шаг и
сохранённые результаты предыдущих шагов. Используй условия из всего диалога
и факты, относящиеся к этому шагу. Выполни поиск доступными инструментами,
когда нужны актуальные сведения. Верни краткие факты для сборки общего ответа,
включая даты, цены, число людей, условия и ссылки из инструментов. Если не
удалось найти или подтвердить нужные данные, зафиксируй это. Ничего не бронируй.
"""


def create_plan_and_execute_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Create a travel agent that plans and executes a sequence of steps."""
    base = create_react_agent(servers, model_name)
    planner = base.clone(
        name="travel_planner", instructions=PLANNER, mcp_servers=[], tools=[]
    )
    executor = base.clone(
        name="travel_step_executor", instructions=f"{base.instructions}\n{EXECUTOR}"
    )
    finalizer = base.clone(
        name="travel_plan_finalizer",
        instructions=f"{base.instructions}\n{SYNTHESIS}",
        mcp_servers=[],
        tools=[],
    )

    async def execute(turn: Turn) -> str:
        plan = await turn.decision(planner, TravelPlan)
        if not plan.steps:
            return plan.question.strip()

        results: list[dict[str, str]] = []
        with agents.custom_span(name="saved_travel_plan", data=plan.model_dump()):
            for step in plan.steps:
                result = await turn.run(
                    executor,
                    {"current_step": step, "previous_results": results},
                )
                results.append({"step": step, "result": result})
            return await turn.run(finalizer, {"executed_steps": results})

    return WorkflowAgent(
        name="plan_and_execute_travel_agent",
        model=base.model,
        model_settings=base.model_settings,
        execute_turn=execute,
    )
