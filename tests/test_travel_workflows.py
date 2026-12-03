import json
import os
import unittest
from contextlib import closing, nullcontext
from types import SimpleNamespace
from unittest import mock

import agents
from agents.run import DEFAULT_MAX_TURNS

from travel_agent.patterns.plan_and_execute import (
    FALLBACK_STEP,
    TravelPlan,
    create_plan_and_execute_agent,
)
from travel_agent.patterns.reflection import NO_REMARKS, create_reflection_agent
from travel_agent.runner import run_agent


class TravelWorkflowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.enterContext(
            mock.patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test"})
        )
        self.enterContext(
            mock.patch.object(
                agents.OpenAIProvider,
                "get_model",
                return_value=mock.Mock(spec=agents.Model),
            )
        )
        self.enterContext(
            mock.patch.object(agents, "trace", return_value=nullcontext())
        )
        self.enterContext(
            mock.patch.object(agents, "custom_span", return_value=nullcontext())
        )

    async def test_reflection_revises_once_and_keeps_only_final_answers(self) -> None:
        agent = create_reflection_agent([], "offline")
        request = {"role": "user", "content": "Поездка в Казань на выходные"}
        follow_up = {"role": "user", "content": "А если поехать на неделю?"}
        draft, remarks, revised = "Черновик без дат", "Укажи даты", "Ответ с датами"
        answers = iter([draft, remarks, revised, "Ответ на уточнение", NO_REMARKS])

        async def respond(_agent, items, **_kwargs):
            answer = next(answers)
            return SimpleNamespace(
                final_output=answer,
                to_input_list=lambda: [
                    *items,
                    {"role": "assistant", "content": answer},
                ],
            )

        with (
            closing(
                agents.SQLiteSession("reflection-test", db_path=":memory:")
            ) as session,
            mock.patch.object(agents.Runner, "run", side_effect=respond) as runner,
        ):
            first = await run_agent(
                agent,
                request["content"],
                session,
                max_turns=None,
                tracing_disabled=True,
            )
            second = await run_agent(
                agent, follow_up["content"], session, max_turns=3, tracing_disabled=True
            )
            self.assertEqual(first, revised)
            self.assertEqual(second, "Ответ на уточнение")
            first_answer = {"role": "assistant", "content": revised}
            self.assertEqual(
                await session.get_items(),
                [
                    request,
                    first_answer,
                    follow_up,
                    {"role": "assistant", "content": second},
                ],
            )

        calls = runner.await_args_list
        self.assertEqual(
            [call.args[0] for call in calls],
            [agent, agent.critic, agent, agent, agent.critic],
        )
        self.assertEqual(
            [call.kwargs["max_turns"] for call in calls],
            [DEFAULT_MAX_TURNS, 1, DEFAULT_MAX_TURNS, 3, 1],
        )
        self.assertEqual(calls[1].args[1][-2]["content"], draft)
        self.assertIn(remarks, calls[2].args[1][-1]["content"])
        self.assertEqual(calls[3].args[1], [request, first_answer, follow_up])

    async def test_plan_executes_in_order_and_passes_results_to_composer(self) -> None:
        agent = create_plan_and_execute_agent([], "offline")
        self.assertIn("JSON", agent.planner.instructions)
        request = "Подбери поезд и жильё в Казани"
        plan = TravelPlan(
            steps=["Найди поезд", "Подбери жильё с учётом времени прибытия"]
        )
        train, hotel = "Поезд прибывает в 18:00", "Гостиница заселяет до 22:00"
        stages = [
            mock.Mock(**{"final_output_as.return_value": plan}),
            SimpleNamespace(final_output=train),
            SimpleNamespace(final_output=hotel),
            SimpleNamespace(final_output="Итоговый маршрут"),
        ]

        with (
            closing(agents.SQLiteSession("plan-test", db_path=":memory:")) as session,
            mock.patch.object(agents.Runner, "run", side_effect=stages) as runner,
        ):
            answer = await run_agent(agent, request, session, tracing_disabled=True)
            self.assertEqual(answer, "Итоговый маршрут")
            self.assertEqual(
                await session.get_items(),
                [
                    {"role": "user", "content": request},
                    {"role": "assistant", "content": answer},
                ],
            )

        calls = runner.await_args_list
        self.assertEqual(
            [call.args[0] for call in calls],
            [agent.planner, agent.executor, agent.executor, agent.composer],
        )
        train_step = {"step": plan.steps[0], "result": train}
        hotel_step = {"step": plan.steps[1], "result": hotel}
        self.assertEqual(
            [json.loads(call.args[1][-1]["content"]) for call in calls[1:]],
            [
                {"request": request, "step": plan.steps[0], "completed_steps": []},
                {
                    "request": request,
                    "step": plan.steps[1],
                    "completed_steps": [train_step],
                },
                {"request": request, "completed_steps": [train_step, hotel_step]},
            ],
        )
        agents.custom_span.assert_called_once_with(
            "execute_travel_plan", data=plan.model_dump(), disabled=True
        )

    async def test_invalid_plan_uses_one_step_without_retrying_planner(self) -> None:
        await self._assert_plan_fallback(
            agents.ModelBehaviorError("Invalid structured planner response"),
            "invalid_output",
        )

    async def test_empty_plan_uses_one_step_without_retrying_planner(self) -> None:
        await self._assert_plan_fallback(
            agents.MaxTurnsExceeded("No planner output within one turn"), "no_output"
        )

    async def _assert_plan_fallback(self, failure: Exception, reason: str) -> None:
        agent = create_plan_and_execute_agent([], "offline")
        history = [
            {"role": "user", "content": "Еду в Казань с ребёнком"},
            {"role": "assistant", "content": "На какие даты?"},
        ]
        request = "С пятницы по воскресенье, подбери жильё"
        executor_result = "Один вариант с семейным номером"
        final_answer = "Вот семейный номер в Казани."
        stages = [
            failure,
            SimpleNamespace(final_output=executor_result),
            SimpleNamespace(final_output=final_answer),
        ]

        with (
            closing(
                agents.SQLiteSession("plan-fallback", db_path=":memory:")
            ) as session,
            mock.patch.object(agents.Runner, "run", side_effect=stages) as runner,
        ):
            await session.add_items(history)
            self.assertEqual(
                await run_agent(agent, request, session, tracing_disabled=True),
                final_answer,
            )
            self.assertEqual(
                await session.get_items(),
                [
                    *history,
                    {"role": "user", "content": request},
                    {"role": "assistant", "content": final_answer},
                ],
            )

        calls = runner.await_args_list
        self.assertEqual(
            [call.args[0] for call in calls],
            [agent.planner, agent.executor, agent.composer],
        )
        self.assertTrue(all(call.args[1][:-1] == history for call in calls))
        self.assertEqual(
            json.loads(calls[1].args[1][-1]["content"]),
            {"request": request, "step": FALLBACK_STEP, "completed_steps": []},
        )
        self.assertEqual(
            json.loads(calls[2].args[1][-1]["content"]),
            {
                "request": request,
                "completed_steps": [{"step": FALLBACK_STEP, "result": executor_result}],
            },
        )
        agents.custom_span.assert_called_once_with(
            "execute_travel_plan",
            data={"steps": [FALLBACK_STEP], "planner_fallback": reason},
            disabled=True,
        )
