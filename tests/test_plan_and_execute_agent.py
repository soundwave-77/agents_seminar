import asyncio
import contextlib
import datetime
import json
import unittest
from unittest import mock

import agents
import httpx2
import openai
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)
from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from travel_agent import runner
from travel_agent.patterns import plan_and_execute as pattern


def text_response(text):
    return agents.ModelResponse(
        output=[
            ResponseOutputMessage(
                id="message",
                type="message",
                role="assistant",
                status="completed",
                content=[
                    ResponseOutputText(type="output_text", text=text, annotations=[])
                ],
            )
        ],
        usage=agents.Usage(),
        response_id=None,
    )


def plan_response(*steps, question=""):
    return text_response(
        json.dumps({"clarification": question, "steps": steps}, ensure_ascii=False)
    )


def tool_response(name, index=1):
    return agents.ModelResponse(
        output=[
            ResponseFunctionToolCall(
                type="function_call", call_id=f"call-{index}", name=name, arguments="{}"
            )
        ],
        usage=agents.Usage(),
        response_id=None,
    )


class PlanAndExecuteTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.model = mock.create_autospec(agents.Model, instance=True)
        self.model.get_retry_advice.return_value = None
        with mock.patch.object(
            agents.OpenAIProvider, "get_model", return_value=self.model
        ):
            self.agent = pattern.create_plan_and_execute_agent([], "test-model")
        self.session = agents.SQLiteSession("plan-test")
        self.addCleanup(self.session.close)

    async def run_turn(self, message="Нужна поездка.", **kwargs):
        return await runner.run_agent(
            self.agent, message, self.session, tracing_disabled=True, **kwargs
        )

    def test_all_roles_keep_baseline_settings_and_only_executor_has_tools(self):
        for role in (self.agent, self.agent.planner, self.agent.finalizer):
            self.assertIs(role.model, self.model)
            self.assertEqual(role.model_settings.temperature, 0)
            self.assertEqual(role.model_settings.top_p, 1)
            self.assertEqual(role.model_settings.reasoning.effort, "medium")
        self.assertTrue(self.agent.tools)
        self.assertFalse(self.agent.planner.tools or self.agent.planner.mcp_servers)
        self.assertFalse(self.agent.finalizer.tools or self.agent.finalizer.mcp_servers)

    async def test_missing_information_asks_one_question_without_execution(self):
        history = [{"role": "user", "content": "Едем вдвоём в Рим, бюджет 500 евро."}]
        await self.session.add_items(history)
        self.model.get_response.return_value = plan_response(
            question="На какие даты искать жильё?"
        )
        with mock.patch.object(pattern.datetime, "date") as date:
            date.today.return_value = datetime.datetime(2026, 12, 3).date()
            answer = await self.run_turn("Найди отель.")
        self.assertEqual(answer, "На какие даты искать жильё?")
        self.assertEqual(self.model.get_response.await_count, 1)
        payload = json.loads(
            self.model.get_response.await_args.kwargs["input"][0]["content"]
        )
        self.assertEqual(payload["today"], "2026-12-03")
        self.assertEqual(payload["conversation"][:-1], history)
        self.assertEqual(len(await self.session.get_items()), 3)

    async def test_steps_execute_in_order_receive_results_and_final_answer_only_is_saved(
        self,
    ):
        @agents.function_tool
        def find_flight() -> str:
            """Return a flight quote for an offline test."""
            return "Flight 20 EUR https://example.test/flight"

        self.agent.tools.append(find_flight)
        self.model.get_response.side_effect = [
            plan_response("Найди перелёт", "Найди жильё", "Подбери занятия"),
            tool_response("find_flight"),
            text_response("Flight 20 EUR https://example.test/flight"),
            text_response("Hotel 100 EUR https://example.test/hotel"),
            text_response("Museum https://example.test/museum"),
            text_response("Итог: перелёт, жильё и музей."),
        ]
        answer = await self.run_turn()
        self.assertEqual(answer, "Итог: перелёт, жильё и музей.")
        calls = self.model.get_response.await_args_list
        self.assertEqual(len(calls), 6)
        for index, call_index in enumerate((1, 3, 4), start=1):
            payload = json.loads(calls[call_index].kwargs["input"][0]["content"])
            self.assertEqual(payload["step_number"], index)
            self.assertEqual(len(payload["previous_results"]), index - 1)
            self.assertEqual(len(payload["plan"]), 3)
        second = json.loads(calls[3].kwargs["input"][0]["content"])
        self.assertIn(
            "https://example.test/flight", second["previous_results"][0]["result"]
        )
        final = json.loads(calls[5].kwargs["input"][0]["content"])
        self.assertEqual(len(final["results"]), 3)
        self.assertEqual(calls[5].kwargs["tools"], [])
        self.assertEqual(
            await self.session.get_items(),
            [
                {"role": "user", "content": "Нужна поездка."},
                {"role": "assistant", "content": answer},
            ],
        )

    async def test_tool_loop_stops_at_four_calls_and_reports_missing_data(self):
        self.model.get_response.side_effect = [
            plan_response("Уточни доступность билетов"),
            *(tool_response("get_current_date", index) for index in range(3)),
            text_response("Доступность не подтверждена."),
            text_response("Не удалось подтвердить доступность."),
        ]
        self.assertEqual(await self.run_turn(), "Не удалось подтвердить доступность.")
        calls = self.model.get_response.await_args_list
        self.assertEqual(len(calls), 6)
        self.assertTrue(calls[3].kwargs["tools"])
        self.assertEqual(calls[4].kwargs["tools"], [])
        self.assertIn("не подтверждена", str(calls[5].kwargs["input"]))
        self.assertTrue(self.agent.tools)

    async def test_caller_can_set_lower_step_budget(self):
        self.model.get_response.side_effect = [
            plan_response("Объясни варианты"),
            text_response("Результат"),
            text_response("Ответ"),
        ]
        self.assertEqual(await self.run_turn(max_turns=1), "Ответ")
        self.assertTrue(
            all(
                not call.kwargs["tools"]
                for call in self.model.get_response.await_args_list
            )
        )

    async def test_invalid_budget_fails_before_any_model_call(self):
        with self.assertRaises(ValueError):
            await self.run_turn(max_turns=0)
        self.model.get_response.assert_not_awaited()

    async def test_invalid_plan_retries_only_planner_and_has_a_finite_limit(self):
        self.model.get_response.side_effect = [
            plan_response("A", "B", "C", "D"),
            plan_response("A", question="Одновременно вопрос?"),
        ]
        with self.assertRaises(agents.ModelBehaviorError):
            await self.run_turn()
        self.assertEqual(self.model.get_response.await_count, 2)
        self.assertEqual(await self.session.get_items(), [])

    async def test_malformed_plan_can_be_repaired_before_execution(self):
        self.model.get_response.side_effect = [
            text_response('{"steps": ['),
            plan_response("Найди билет"),
            text_response("Билет найден"),
            text_response("Готовый ответ"),
        ]
        self.assertEqual(await self.run_turn(), "Готовый ответ")
        self.assertEqual(self.model.get_response.await_count, 4)

    async def test_timeout_retry_does_not_change_model_settings(self):
        self.model.get_response.side_effect = [
            openai.APITimeoutError(
                request=httpx2.Request("POST", "https://example.test")
            ),
            plan_response(question="Какие даты?"),
        ]
        self.assertEqual(await self.run_turn(), "Какие даты?")
        calls = self.model.get_response.await_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].kwargs["input"], calls[1].kwargs["input"])
        self.assertEqual(
            calls[0].kwargs["model_settings"], calls[1].kwargs["model_settings"]
        )

    async def test_failure_retains_original_history_and_plan_for_tracing(self):
        history = [{"role": "user", "content": "Бюджет 500 EUR."}]
        await self.session.add_items(history)
        self.model.get_response.side_effect = [
            plan_response("Первый шаг", "Второй шаг"),
            text_response("Первый результат"),
            RuntimeError("tool service unavailable"),
        ]
        spans = []
        create_span = agents.custom_span

        def capture_span(*args, **kwargs):
            span = create_span(*args, **kwargs)
            spans.append(span)
            return span

        with (
            mock.patch.object(agents, "custom_span", side_effect=capture_span),
            self.assertRaisesRegex(RuntimeError, "tool service unavailable"),
        ):
            await self.run_turn()
        self.assertEqual(self.model.get_response.await_count, 3)
        self.assertEqual(await self.session.get_items(), history)
        self.assertEqual(spans[0].span_data.data["steps"], ["Первый шаг", "Второй шаг"])
        self.assertEqual(spans[1].span_data.data["result"], "Первый результат")

    async def test_parallel_dialogues_do_not_share_plans_or_results(self):
        started = set()
        both_started = asyncio.Event()

        async def respond(**kwargs):
            payload = json.loads(kwargs["input"][0]["content"])
            request = payload["conversation"][-1]["content"]
            other = "Запрос B" if request == "Запрос A" else "Запрос A"
            self.assertNotIn(other, json.dumps(payload, ensure_ascii=False))
            if kwargs["output_schema"] is not None:
                started.add(request)
                if len(started) == 2:
                    both_started.set()
                await asyncio.wait_for(both_started.wait(), timeout=5)
                return plan_response(f"Шаг: {request}")
            if "results" in payload:
                self.assertEqual(
                    payload["results"][0]["result"], f"Результат: {request}"
                )
                return text_response(f"Ответ: {request}")
            return text_response(f"Результат: {request}")

        self.model.get_response.side_effect = respond
        with contextlib.closing(agents.SQLiteSession("other-plan")) as other:
            answers = await asyncio.gather(
                self.run_turn("Запрос A"),
                runner.run_agent(self.agent, "Запрос B", other, tracing_disabled=True),
            )
            self.assertEqual(answers, ["Ответ: Запрос A", "Ответ: Запрос B"])
            self.assertNotIn("Запрос A", str(await other.get_items()))

    async def test_saved_plan_and_step_result_are_exported_to_otel(self):
        old_provider = agents.tracing.get_trace_provider()
        agents.tracing.set_trace_provider(
            agents.tracing.provider.DefaultTraceProvider()
        )
        self.addCleanup(agents.tracing.set_trace_provider, old_provider)
        provider = TracerProvider(shutdown_on_exit=False)
        exporter = InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        self.addCleanup(provider.shutdown)
        instrumentor = OpenAIAgentsInstrumentor()
        self.addCleanup(instrumentor.uninstrument)
        self.model.get_response.side_effect = [
            plan_response("Найди билет"),
            text_response("Билет 20 EUR"),
            text_response("Ответ"),
        ]
        with mock.patch.object(
            otel_trace, "get_tracer_provider", return_value=provider
        ):
            instrumentor.instrument()
            await runner.run_agent(self.agent, "Поездка", self.session)
        spans = exporter.get_finished_spans()
        plan = next(span for span in spans if span.name == "travel_plan")
        step = next(span for span in spans if span.name == "plan_step")
        self.assertEqual(
            json.loads(plan.attributes["input.value"])["steps"], ["Найди билет"]
        )
        self.assertEqual(step.attributes["output.value"], "Билет 20 EUR")

    async def test_chat_completions_uses_supported_roles_and_unchanged_parameters(self):
        outputs = iter(
            ['{"clarification":"","steps":["Проверь данные"]}', "Данные", "Ответ"]
        )
        requests = []

        def respond(request):
            body = json.loads(request.content)
            requests.append(body)
            self.assertEqual(body["temperature"], 0)
            self.assertEqual(body["top_p"], 1)
            self.assertEqual(body["reasoning_effort"], "medium")
            self.assertTrue(
                all(
                    m["role"] in {"system", "user", "assistant", "tool"}
                    for m in body["messages"]
                )
            )
            return httpx2.Response(
                200,
                json={
                    "id": "offline",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "test-model",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": next(outputs)},
                        }
                    ],
                },
            )

        async with openai.AsyncOpenAI(
            api_key="test-key",
            base_url="https://example.test/v1",
            max_retries=0,
            http_client=openai.DefaultAsyncHttpx2Client(
                transport=httpx2.MockTransport(respond)
            ),
        ) as client:
            model = agents.OpenAIChatCompletionsModel("test-model", client)
            self.agent.model = self.agent.planner.model = self.agent.finalizer.model = (
                model
            )
            self.assertEqual(await self.run_turn(), "Ответ")
        self.assertEqual(len(requests), 3)
        self.assertEqual(requests[0]["response_format"]["type"], "json_schema")
        self.assertTrue(requests[1]["tools"])
        self.assertFalse(requests[2].get("tools"))


if __name__ == "__main__":
    unittest.main()
