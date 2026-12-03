
import contextlib
import unittest
from unittest.mock import patch

import agents
from openai.types.responses import ResponseFunctionToolCall
from test_react_agent import _text_response

from travel_agent.patterns.plan_and_execute import create_plan_and_execute_agent
from travel_agent.patterns.reflection import create_reflection_agent
from travel_agent.runner import run_agent


class WorkflowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.model = unittest.mock.create_autospec(agents.Model, instance=True)
        self.model.get_retry_advice.return_value = None
        self.provider = patch.object(
            agents.OpenAIProvider, "get_model", return_value=self.model
        )
        self.provider.start()
        self.addCleanup(self.provider.stop)

    def responses(self, *texts):
        self.model.get_response.side_effect = [_text_response(t) for t in texts]

    async def execute(self, factory, message="Поездка в Казань", session=None):
        return await run_agent(
            factory([], "test-model"),
            message,
            session,
            tracing_disabled=True,
        )

    async def test_reflection_stops_after_acceptance_and_keeps_public_history(self):
        self.responses("Готовый ответ", '{"issues": []}')
        with contextlib.closing(agents.SQLiteSession("accept")) as session:
            answer = await self.execute(create_reflection_agent, session=session)
            history = await session.get_items()
        self.assertEqual(answer, "Готовый ответ")
        self.assertEqual(len(history), 2)
        self.assertEqual(history[-1]["content"], answer)
        self.assertEqual(self.model.get_response.await_count, 2)

    async def test_reflection_revises_and_respects_review_limit(self):
        self.responses(
            "Черновик",
            '{"issues": ["Уточни валюту"]}',
            "Исправление 1",
            '{"issues": ["Уточни период"]}',
            "Исправление 2",
        )
        with contextlib.closing(agents.SQLiteSession("revise")) as session:
            answer = await self.execute(create_reflection_agent, session=session)
        self.assertEqual(answer, "Исправление 2")
        self.assertEqual(self.model.get_response.await_count, 5)
        revision_input = self.model.get_response.await_args_list[2].kwargs["input"]
        self.assertIn("Уточни валюту", str(revision_input))

    async def test_plan_passes_prior_results_and_remembers_next_user_turn(self):
        self.responses(
            '{"clarification": "", "steps": ["Билеты", "Жильё"]}',
            "Билет 5000 RUB",
            "Отель 3000 RUB",
            "Всего 8000 RUB",
            '{"clarification": "Какие новые даты?", "steps": ["Уточнить даты"]}',
        )
        with contextlib.closing(agents.SQLiteSession("plan")) as session:
            answer = await self.execute(create_plan_and_execute_agent, session=session)
            await self.execute(
                create_plan_and_execute_agent, "А на другие даты?", session
            )
            history = await session.get_items()
        self.assertEqual(answer, "Всего 8000 RUB")
        step2 = self.model.get_response.await_args_list[2].kwargs["input"]
        self.assertIn("Билет 5000 RUB", str(step2))
        final = self.model.get_response.await_args_list[3].kwargs["input"]
        self.assertIn("Отель 3000 RUB", str(final))
        next_turn = self.model.get_response.await_args_list[4].kwargs["input"]
        self.assertIn("Всего 8000 RUB", str(next_turn))
        self.assertNotIn("Сохранённый план", str(next_turn))
        self.assertEqual(len(history), 4)

    async def test_clarification_does_not_run_executor(self):
        self.responses(
            '{"clarification": "Откуда вылетаете?", "steps": ["Уточнить вылет"]}'
        )
        with contextlib.closing(agents.SQLiteSession("question")) as session:
            answer = await self.execute(create_plan_and_execute_agent, session=session)
        self.assertEqual(answer, "Откуда вылетаете?")
        self.assertEqual(self.model.get_response.await_count, 1)

    async def test_failure_does_not_save_partial_turn(self):
        self.model.get_response.side_effect = [
            _text_response("Черновик"),
            RuntimeError("critic unavailable"),
        ]
        with contextlib.closing(agents.SQLiteSession("failure")) as session:
            original = [{"role": "user", "content": "Ранее заданный вопрос"}]
            await session.add_items(original)
            with self.assertRaises(RuntimeError):
                await self.execute(create_reflection_agent, session=session)
            self.assertEqual(await session.get_items(), original)

    async def test_empty_plan_is_rejected(self):
        self.responses('{"clarification": "", "steps": []}')
        with contextlib.closing(agents.SQLiteSession("empty")) as session:
            with self.assertRaises(agents.ModelBehaviorError):
                await self.execute(create_plan_and_execute_agent, session=session)
            self.assertEqual(await session.get_items(), [])

    async def test_all_stages_keep_model_settings_and_disable_tracing(self):
        for factory in (create_reflection_agent, create_plan_and_execute_agent):
            agent = factory([], "test-model")
            stages = (
                [agent.author, agent.critic]
                if hasattr(agent, "author")
                else [agent.planner, agent.executor, agent.synthesizer]
            )
            for stage in stages:
                if stage.output_type is not None:
                    self.assertIn("json", stage.instructions.lower())
                self.assertIs(stage.model, agent.model)
                self.assertEqual(stage.model_settings, agent.model_settings)
                self.assertEqual(stage.model_settings.temperature, 0)
                self.assertEqual(stage.model_settings.top_p, 1)
                self.assertEqual(stage.model_settings.reasoning.effort, "medium")
        self.responses("Ответ", '{"issues": []}')
        with contextlib.closing(agents.SQLiteSession("tracing")) as session:
            await self.execute(create_reflection_agent, session=session)
        self.assertTrue(
            all(
                c.kwargs["tracing"] == agents.ModelTracing.DISABLED
                for c in self.model.get_response.await_args_list
            )
        )

    async def test_tool_evidence_reaches_critic(self):
        agent = create_reflection_agent([], "test-model")
        self.model.get_response.side_effect = [
            agents.ModelResponse(
                output=[
                    ResponseFunctionToolCall(
                        type="function_call",
                        call_id="date-1",
                        name="get_current_date",
                        arguments="{}",
                    )
                ],
                usage=agents.Usage(),
                response_id=None,
            ),
            _text_response("Дата получена инструментом"),
            _text_response('{"issues": []}'),
        ]
        with contextlib.closing(agents.SQLiteSession("tool-evidence")) as session:
            await run_agent(
                agent, "Какая сегодня дата?", session, tracing_disabled=True
            )
        critic_input = self.model.get_response.await_args_list[2].kwargs["input"]
        self.assertTrue(
            any(
                item.get("type") == "function_call_output"
                and item.get("call_id") == "date-1"
                for item in critic_input
            )
        )
