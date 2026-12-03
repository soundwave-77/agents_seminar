"""Exercise real SDK orchestration with deterministic, offline model responses."""

import asyncio
import contextlib
import unittest
from unittest.mock import patch

import agents
from openai.types.responses import ResponseFunctionToolCall
from pydantic import ValidationError
from test_react_agent import _text_response

from travel_agent.patterns.plan_and_execute import Plan, create_plan_and_execute_agent
from travel_agent.patterns.reflection import create_reflection_agent
from travel_agent.runner import run_agent


class WorkflowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.model = unittest.mock.create_autospec(agents.Model, instance=True)
        self.model.get_retry_advice.return_value = None
        provider = patch.object(
            agents.OpenAIProvider, "get_model", return_value=self.model
        )
        provider.start()
        self.addCleanup(provider.stop)
        self.session = agents.SQLiteSession("workflow-test", db_path=":memory:")
        self.addCleanup(self.session.close)

    async def run_pattern(self, factory, outputs, message="Two people, budget 500 EUR"):
        self.model.get_response.side_effect = [_text_response(s) for s in outputs]
        agent = factory([], "test-model")
        answer = await run_agent(
            agent,
            message,
            self.session,
            max_turns=3,
            tracing_disabled=True,
        )
        for call in self.model.get_response.await_args_list:
            settings = call.kwargs["model_settings"]
            self.assertEqual(settings.temperature, 0)
            self.assertEqual(settings.top_p, 1)
            self.assertEqual(settings.reasoning.effort, "medium")
            self.assertEqual(call.kwargs["tracing"], agents.ModelTracing.DISABLED)
        return answer

    async def test_reflection_accepts_without_revision(self):
        answer = await self.run_pattern(
            create_reflection_agent,
            ["Draft", '{"issues": []}'],
        )
        self.assertEqual(answer, "Draft")
        self.assertEqual(self.model.get_response.await_count, 2)
        critic_input = self.model.get_response.await_args_list[1].kwargs["input"]
        self.assertEqual(critic_input[-1]["role"], "user")
        self.assertIn("json", critic_input[-1]["content"])
        self.assertIn("Draft", str(critic_input[:-1]))

    async def test_reflection_revises_then_accepts_and_keeps_public_history(self):
        answer = await self.run_pattern(
            create_reflection_agent,
            [
                "Draft",
                '{"issues": ["Include currency"]}',
                "Fixed",
                '{"issues": []}',
            ],
        )
        self.assertEqual(answer, "Fixed")
        correction = self.model.get_response.await_args_list[2].kwargs["input"]
        self.assertIn("Include currency", str(correction))
        self.assertIn("Draft", str(correction))
        self.assertIn("500 EUR", str(correction))
        self.assertEqual(
            await self.session.get_items(),
            [
                {"role": "user", "content": "Two people, budget 500 EUR"},
                {"role": "assistant", "content": "Fixed"},
            ],
        )

    async def test_reflection_stops_after_two_revisions(self):
        answer = await self.run_pattern(
            create_reflection_agent,
            [
                "Draft",
                '{"issues": ["Fix"]}',
                "Revision 1",
                '{"issues": ["Fix again"]}',
                "Revision 2",
            ],
        )
        self.assertEqual(answer, "Revision 2")
        self.assertEqual(self.model.get_response.await_count, 5)

    async def test_plan_passes_constraints_and_previous_results(self):
        answer = await self.run_pattern(
            create_plan_and_execute_agent,
            [
                '{"steps": ["Find flights", "Find accommodation"]}',
                "Flight 120 EUR",
                "Hotel 200 EUR",
                "Total 320 EUR",
            ],
        )
        self.assertEqual(answer, "Total 320 EUR")
        second_step = self.model.get_response.await_args_list[2].kwargs["input"]
        self.assertIn("500 EUR", str(second_step))
        self.assertIn("Flight 120 EUR", str(second_step))
        self.assertIn("Find accommodation", str(second_step))
        synthesis = self.model.get_response.await_args_list[3].kwargs["input"]
        self.assertIn("Hotel 200 EUR", str(synthesis))
        self.assertEqual(len(await self.session.get_items()), 2)

    async def test_next_turn_retains_user_constraints(self):
        agent = create_reflection_agent([], "test-model")
        self.model.get_response.side_effect = [
            _text_response(s)
            for s in ["First", '{"issues": []}', "Second", '{"issues": []}']
        ]
        await run_agent(agent, "Budget 500 EUR", self.session, tracing_disabled=True)
        await run_agent(
            agent, "What about tomorrow?", self.session, tracing_disabled=True
        )
        history = self.model.get_response.await_args_list[2].kwargs["input"]
        self.assertIn("Budget 500 EUR", str(history))
        self.assertIn("First", str(history))
        self.assertEqual(len(await self.session.get_items()), 4)

    async def test_reflection_critic_receives_tool_evidence(self):
        agent = create_reflection_agent([], "test-model")
        self.model.get_response.side_effect = [
            agents.ModelResponse(
                output=[
                    ResponseFunctionToolCall(
                        type="function_call",
                        call_id="today",
                        name="get_current_date",
                        arguments="{}",
                    )
                ],
                usage=agents.Usage(),
                response_id=None,
            ),
            _text_response("Draft with date"),
            _text_response('{"issues": []}'),
        ]
        await run_agent(
            agent, "What is today's date?", self.session, tracing_disabled=True
        )
        critic_input = self.model.get_response.await_args_list[2].kwargs["input"]
        self.assertTrue(
            any(
                item.get("type") == "function_call_output"
                and item.get("call_id") == "today"
                for item in critic_input
            )
        )
        self.assertNotIn("function_call_output", str(await self.session.get_items()))

    async def test_failure_does_not_pollute_session(self):
        await self.session.add_items([{"role": "user", "content": "Earlier"}])
        before = await self.session.get_items()
        self.model.get_response.side_effect = RuntimeError("network failure")
        with self.assertRaisesRegex(RuntimeError, "network failure"):
            await run_agent(
                create_reflection_agent([], "test-model"),
                "New request",
                self.session,
                tracing_disabled=True,
            )
        self.assertEqual(await self.session.get_items(), before)

    def test_plan_is_bounded(self):
        for steps in ([], ["Step"] * 5):
            with self.assertRaises(ValidationError):
                Plan(steps=steps)

    async def test_shared_agent_does_not_mix_concurrent_dialogues(self):
        agent = create_plan_and_execute_agent([], "test-model")

        async def respond(**kwargs):
            await asyncio.sleep(0)
            schema = kwargs["output_schema"]
            return _text_response(
                '{"steps": ["Clarify dates"]}' if schema else str(kwargs["input"])
            )

        self.model.get_response.side_effect = respond
        with contextlib.closing(
            agents.SQLiteSession("other", db_path=":memory:")
        ) as other:
            first, second = await asyncio.gather(
                run_agent(agent, "TOKYO_ONLY", self.session, tracing_disabled=True),
                run_agent(agent, "ROME_ONLY", other, tracing_disabled=True),
            )
        self.assertIn("TOKYO_ONLY", first)
        self.assertNotIn("ROME_ONLY", first)
        self.assertIn("ROME_ONLY", second)
        self.assertNotIn("TOKYO_ONLY", second)
