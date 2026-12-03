import asyncio
from typing import Literal

import agents
from agents import Agent
from agents.mcp import MCPServer
from pydantic import BaseModel, Field, model_validator

from travel_agent.patterns.react import create_react_agent
from travel_agent.patterns.workflow import SYNTHESIS, Turn, WorkflowAgent

type Specialty = Literal["transport", "lodging", "activities"]


class Assignment(BaseModel):
    specialty: Specialty
    task: str = Field(min_length=1)


class Dispatch(BaseModel):
    assignments: list[Assignment] = Field(max_length=3)
    question: str | None

    @model_validator(mode="after")
    def validate_dispatch(self) -> "Dispatch":
        if bool(self.assignments) == bool(self.question and self.question.strip()):
            raise ValueError("Provide either assignments or a clarification")
        roles = {assignment.specialty for assignment in self.assignments}
        if len(roles) != len(self.assignments) or any(
            not assignment.task.strip() for assignment in self.assignments
        ):
            raise ValueError("Give each specialist at most one non-empty task")
        return self


SPECIALISTS = {
    "transport": (
        {"fli"},
        "Специалист по дороге. Сравни билеты, время, пересадки, багаж и стоимость.",
    ),
    "lodging": (
        {"pilotplans"},
        "Специалист по жилью. Сравни номера, даты, общую цену и условия отмены.",
    ),
    "activities": (
        {"keenable", "weather"},
        "Специалист по маршруту. Найди места, время посещения, ссылки и погоду по необходимости.",
    ),
}

DISPATCHER = """
Ты координатор помощника по путешествиям. Прочитай диалог и распределяй работу
по последнему запросу. Специалисты: transport — дорога и билеты, lodging —
жильё, activities — места, маршрут и погода. Выбери только нужные роли.
Одна роль получает одно поручение с относящимися к нему ограничениями.
Названия ролей — значения поля specialty, а не инструменты. На этом этапе
запиши поручения в JSON, выполнение начнётся после твоего решения.
Специалисты работают независимо. Укажи известные даты, состав группы
и бюджет. Если общий бюджет задан на всю поездку, не отдавай его целиком
каждому специалисту как допустимую цену своей части. При необходимости учитывай
текущую дату из поля local_date. Если работу совсем нельзя начать, задай одно
короткое уточнение.
Верни только JSON вида {"assignments":[{"specialty":"...","task":"..."}],"question":null}
или {"assignments":[],"question":"..."}.
"""

SPECIALIST = """
Выполни только поручение из последнего сообщения. Учитывай исходную просьбу
и уточнения пользователя. Если нужны актуальные сведения, используй свои
инструменты поиска. Верни координатору конкретные факты, ссылки из инструментов,
цены с указанием валюты и числа людей, а также пробелы в данных. Ничего не бронируй.
"""


def create_multi_agent(
    servers: list[MCPServer],
    model_name: str,
) -> Agent:
    """Create a travel agent that coordinates specialists."""
    base = create_react_agent(servers, model_name)
    dispatcher = base.clone(
        name="travel_dispatcher", instructions=DISPATCHER, mcp_servers=[], tools=[]
    )
    specialists = {
        specialty: base.clone(
            name=f"travel_{specialty}_specialist",
            instructions=f"{base.instructions}\n{role}\n{SPECIALIST}",
            mcp_servers=[server for server in servers if server.name in allowed],
        )
        for specialty, (allowed, role) in SPECIALISTS.items()
    }
    coordinator = base.clone(
        name="travel_coordinator",
        instructions=f"{base.instructions}\n{SYNTHESIS}",
        mcp_servers=[],
        tools=[],
    )

    async def execute(turn: Turn) -> str:
        dispatch = await turn.decision(dispatcher, Dispatch)
        if not dispatch.assignments:
            return dispatch.question.strip()

        with agents.custom_span(name="travel_assignments", data=dispatch.model_dump()):
            async with asyncio.TaskGroup() as tasks:
                work = [
                    tasks.create_task(
                        turn.run(
                            specialists[assignment.specialty],
                            {"assignment": assignment.task},
                        )
                    )
                    for assignment in dispatch.assignments
                ]
            results = [
                {
                    "specialty": assignment.specialty,
                    "task": assignment.task,
                    "result": task.result(),
                }
                for assignment, task in zip(dispatch.assignments, work, strict=True)
            ]
            return await turn.run(coordinator, {"specialist_results": results})

    return WorkflowAgent(
        name="multi_agent_travel_agent",
        model=base.model,
        model_settings=base.model_settings,
        execute_turn=execute,
    )
