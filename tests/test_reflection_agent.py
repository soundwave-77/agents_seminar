import asyncio
import contextlib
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

from travel_agent import runner
from travel_agent.patterns import reflection


def text_response(text: str) -> agents.ModelResponse:
    return agents.ModelResponse(
        output=[
            ResponseOutputMessage(
                id="test-message",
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


def review_response(*issues: str) -> agents.ModelResponse:
    return text_response(json.dumps({"issues": list(issues)}, ensure_ascii=False))


def date_tool_response(index: int) -> agents.ModelResponse:
    return agents.ModelResponse(
        output=[
            ResponseFunctionToolCall(
                type="function_call",
                call_id=f"date-{index}",
                name="get_current_date",
                arguments="{}",
            )
        ],
        usage=agents.Usage(),
        response_id=None,
    )


class ReflectionAgentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.model = mock.create_autospec(agents.Model, instance=True)
        self.model.get_retry_advice.return_value = None
        with mock.patch.object(
            agents.OpenAIProvider, "get_model", return_value=self.model
        ):
            self.agent = reflection.create_reflection_agent([], "test-model")
        self.session = agents.SQLiteSession("reflection-test")
        self.addCleanup(self.session.close)

    async def run_turn(self, message="Нужен отель в Риме.") -> str:
        return await runner.run_agent(
            self.agent,
            message,
            self.session,
            max_turns=6,
            tracing_disabled=True,
        )

    def test_author_and_critic_preserve_baseline_settings(self) -> None:
        self.assertIsInstance(self.agent, agents.Agent)
        self.assertIsNot(self.agent, self.agent.critic)
        for agent in (self.agent, self.agent.critic):
            self.assertIs(agent.model, self.model)
            self.assertEqual(agent.model_settings.temperature, 0)
            self.assertEqual(agent.model_settings.top_p, 1)
            self.assertEqual(agent.model_settings.reasoning.effort, "medium")
        self.assertTrue(self.agent.tools)
        self.assertFalse(self.agent.critic.tools)
        self.assertFalse(self.agent.critic.mcp_servers)

    async def test_clean_draft_stops_after_first_review_and_retains_context(self):
        history = [
            {"role": "user", "content": "Едем вдвоём в Рим, бюджет 300 евро."},
            {"role": "assistant", "content": "На какие даты?"},
        ]
        await self.session.add_items(history)
        self.model.get_response.side_effect = [
            text_response("Уточните, нужен ли завтрак?"),
            review_response(),
        ]

        answer = await self.run_turn("20–22 декабря.")

        self.assertEqual(answer, "Уточните, нужен ли завтрак?")
        calls = self.model.get_response.await_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].kwargs["input"][:2], history)
        critic_input = json.loads(calls[1].kwargs["input"][0]["content"])
        self.assertEqual(critic_input["conversation"][:2], history)
        self.assertEqual(critic_input["conversation"][-1]["content"], "20–22 декабря.")
        self.assertEqual(critic_input["draft"], answer)
        self.assertEqual(
            await self.session.get_items(),
            history
            + [
                {"role": "user", "content": "20–22 декабря."},
                {"role": "assistant", "content": answer},
            ],
        )
        self.assertTrue(
            all(
                call.kwargs["tracing"] == agents.ModelTracing.DISABLED for call in calls
            )
        )

    async def test_revision_receives_draft_and_feedback_and_is_reviewed_again(self):
        issue = "Укажи валюту и период цены."
        self.model.get_response.side_effect = [
            text_response("Цена: 200."),
            review_response(issue),
            text_response("Цена: 200 евро за две ночи для двоих."),
            review_response(),
        ]

        answer = await self.run_turn()

        self.assertEqual(answer, "Цена: 200 евро за две ночи для двоих.")
        calls = self.model.get_response.await_args_list
        self.assertEqual(len(calls), 4)
        revision_input = calls[2].kwargs["input"]
        self.assertIn("Цена: 200.", str(revision_input))
        self.assertIn(issue, revision_input[-1]["content"])
        second_review = json.loads(calls[3].kwargs["input"][0]["content"])
        self.assertEqual(second_review["draft"], answer)
        history = await self.session.get_items()
        self.assertEqual(len(history), 2)
        self.assertNotIn(issue, str(history))
        self.assertNotIn("Цена: 200.", str(history))

    async def test_two_reviews_are_a_hard_limit_but_last_feedback_is_applied(self):
        self.model.get_response.side_effect = [
            text_response("Черновик 1"),
            review_response("Замечание 1"),
            text_response("Черновик 2"),
            review_response("Замечание 2"),
            text_response("Итоговый ответ"),
        ]

        self.assertEqual(await self.run_turn(), "Итоговый ответ")

        calls = self.model.get_response.await_args_list
        self.assertEqual(len(calls), 5)
        self.assertIn("Замечание 2", calls[-1].kwargs["input"][-1]["content"])

    async def test_structured_issue_preserves_feedback_without_restarting_author(self):
        self.model.get_response.side_effect = [
            text_response("Цена: 200."),
            text_response(
                json.dumps(
                    {
                        "issues": [
                            {"deficiency": "Нет валюты", "correction": "Укажи EUR"},
                            {"description": "Нет периода", "fix": "Укажи две ночи"},
                        ]
                    },
                    ensure_ascii=False,
                )
            ),
            text_response("Цена: 200 EUR за две ночи."),
            review_response(),
        ]

        self.assertEqual(await self.run_turn(), "Цена: 200 EUR за две ночи.")

        calls = self.model.get_response.await_args_list
        self.assertEqual(len(calls), 4)
        feedback = calls[2].kwargs["input"][-1]["content"]
        for text in ("Нет валюты", "Укажи EUR", "Нет периода", "Укажи две ночи"):
            self.assertIn(text, feedback)

    async def test_invalid_review_is_not_silently_accepted(self):
        self.model.get_response.side_effect = [
            text_response("Черновик"),
            text_response('{"issues": [123]}'),
            text_response('{"issues": [123]}'),
        ]

        with self.assertRaises(agents.ModelBehaviorError):
            await self.run_turn()

        self.assertEqual(self.model.get_response.await_count, 3)
        self.assertEqual(await self.session.get_items(), [])

    async def test_malformed_review_retries_only_critic_and_applies_feedback(self):
        self.model.get_response.side_effect = [
            text_response("Цена: 200."),
            text_response('{"issues": ["Незаконченный JSON'),
            review_response("Укажи валюту и период цены."),
            text_response("200 EUR за две ночи."),
            review_response(),
        ]
        self.assertEqual(await self.run_turn(), "200 EUR за две ночи.")
        calls = self.model.get_response.await_args_list
        self.assertEqual(len(calls), 5)
        self.assertIsNotNone(calls[1].kwargs["output_schema"])
        self.assertIsNotNone(calls[2].kwargs["output_schema"])
        self.assertIn("Цена: 200.", str(calls[2].kwargs["input"]))
        self.assertIn("Укажи валюту", str(calls[3].kwargs["input"]))

    async def test_critic_timeout_retries_only_review_once(self):
        self.model.get_response.side_effect = [
            text_response("Готовый ответ"),
            openai.APITimeoutError(
                request=httpx2.Request("POST", "https://example.test")
            ),
            review_response(),
        ]
        self.assertEqual(await self.run_turn(), "Готовый ответ")
        calls = self.model.get_response.await_args_list
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[1].kwargs["input"], calls[2].kwargs["input"])

    async def test_repeated_critic_timeout_still_fails_without_saving_a_dialogue(self):
        self.model.get_response.side_effect = [
            text_response("Готовый ответ"),
            openai.APITimeoutError(
                request=httpx2.Request("POST", "https://example.test")
            ),
            openai.APITimeoutError(
                request=httpx2.Request("POST", "https://example.test")
            ),
        ]
        with self.assertRaises(openai.APITimeoutError):
            await self.run_turn()
        self.assertEqual(self.model.get_response.await_count, 3)
        self.assertEqual(await self.session.get_items(), [])

    async def test_empty_tool_name_returns_error_then_model_can_correct_it(self):
        self.model.get_response.side_effect = [
            agents.ModelResponse(
                output=[
                    ResponseFunctionToolCall(
                        type="function_call",
                        call_id="broken-call",
                        name="",
                        arguments='{"get_current_date": ""',
                    )
                ],
                usage=agents.Usage(),
                response_id=None,
            ),
            date_tool_response(1),
            text_response("Уточните даты отпуска."),
            review_response(),
        ]
        self.assertEqual(await self.run_turn(), "Уточните даты отпуска.")
        calls = self.model.get_response.await_args_list
        self.assertEqual(len(calls), 4)
        failed_outputs = [
            item
            for item in calls[1].kwargs["input"]
            if item.get("type") == "function_call_output"
        ]
        self.assertEqual(len(failed_outputs), 1)
        self.assertIn("not found", str(failed_outputs[0]["output"]))
        self.assertEqual(failed_outputs[0]["call_id"], "broken-call")

    async def test_search_loop_finishes_within_ten_author_calls(self):
        self.model.get_response.side_effect = [
            *(date_tool_response(index) for index in range(9)),
            text_response("Доступность билетов подтвердить не удалось."),
            review_response(),
        ]

        answer = await runner.run_agent(
            self.agent, "Найди билет.", self.session, tracing_disabled=True
        )

        self.assertEqual(answer, "Доступность билетов подтвердить не удалось.")
        calls = self.model.get_response.await_args_list
        self.assertEqual(len(calls), 11)  # Ten author calls and one critic.
        self.assertTrue(all(call.kwargs["tools"] for call in calls[:9]))
        self.assertEqual(calls[9].kwargs["tools"], [])
        self.assertEqual(calls[9].kwargs["model_settings"], self.agent.model_settings)
        evidence = json.loads(calls[10].kwargs["input"][0]["content"])["work"]
        self.assertEqual(
            len([item for item in evidence if item["type"] == "function_call_output"]),
            9,
        )
        # Finalization must not disable tools on the shared author.
        self.assertTrue(self.agent.tools)
        self.assertEqual(len(await self.session.get_items()), 2)

    async def test_revision_loop_keeps_feedback_and_tool_evidence(self):
        self.model.get_response.side_effect = [
            text_response("Черновик"),
            review_response("Проверь дату поездки."),
            date_tool_response(1),
            date_tool_response(2),
            text_response("Исправленный ответ"),
            review_response(),
        ]

        answer = await runner.run_agent(
            self.agent,
            "Найди билет.",
            self.session,
            max_turns=3,
            tracing_disabled=True,
        )

        self.assertEqual(answer, "Исправленный ответ")
        calls = self.model.get_response.await_args_list
        self.assertEqual(len(calls), 6)
        self.assertEqual(calls[4].kwargs["tools"], [])
        self.assertIn("Проверь дату поездки.", str(calls[4].kwargs["input"]))
        self.assertIn("Черновик", str(calls[4].kwargs["input"]))
        evidence = json.loads(calls[5].kwargs["input"][0]["content"])["work"]
        self.assertEqual(len(evidence), 4)

    async def test_one_turn_budget_goes_directly_to_answer(self):
        self.model.get_response.side_effect = [
            text_response("Уточните даты поездки."),
            review_response(),
        ]
        answer = await runner.run_agent(
            self.agent,
            "Найди билет.",
            self.session,
            max_turns=1,
            tracing_disabled=True,
        )
        self.assertEqual(answer, "Уточните даты поездки.")
        self.assertEqual(self.model.get_response.await_count, 2)
        self.assertEqual(self.model.get_response.await_args_list[0].kwargs["tools"], [])

    async def test_finalization_failure_preserves_session_and_is_not_restarted(self):
        history = [{"role": "user", "content": "Едем вдвоём."}]
        await self.session.add_items(history)
        self.model.get_response.side_effect = [
            date_tool_response(1),
            RuntimeError("finalization failed"),
        ]
        with self.assertRaisesRegex(RuntimeError, "finalization failed"):
            await runner.run_agent(
                self.agent,
                "Найди билет.",
                self.session,
                max_turns=2,
                tracing_disabled=True,
            )
        self.assertEqual(self.model.get_response.await_count, 2)
        self.assertEqual(await self.session.get_items(), history)

    async def test_revision_uses_roles_supported_by_chat_completions_endpoint(self):
        outputs = iter(
            [
                "Цена: 200.",
                '{"issues": ["Укажи валюту и период цены"]}',
                "Цена: 200 EUR за две ночи.",
                '{"issues": []}',
            ]
        )
        requests = []

        def respond(request):
            body = json.loads(request.content)
            requests.append(body)
            if any(
                message["role"] not in {"system", "user", "assistant", "tool"}
                for message in body["messages"]
            ):
                return httpx2.Response(400, json={"error": "Invalid request parameter"})
            return httpx2.Response(
                200,
                json={
                    "id": "offline-completion",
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
            api_key="offline-test",
            base_url="https://example.test/v1",
            http_client=openai.DefaultAsyncHttpx2Client(
                transport=httpx2.MockTransport(respond)
            ),
            max_retries=0,
        ) as client:
            model = agents.OpenAIChatCompletionsModel("test-model", client)
            self.agent.model = self.agent.critic.model = model
            self.assertEqual(await self.run_turn(), "Цена: 200 EUR за две ночи.")

        self.assertEqual(len(requests), 4)
        self.assertIn("Укажи валюту", requests[2]["messages"][-1]["content"])

    async def test_critic_sees_tool_evidence(self):
        @agents.function_tool
        def find_flight() -> str:
            """Return a flight quote for this offline test."""
            return "Flight costs 120 EUR: https://example.test/flight"

        self.agent.tools.append(find_flight)
        self.model.get_response.side_effect = [
            agents.ModelResponse(
                output=[
                    ResponseFunctionToolCall(
                        type="function_call",
                        call_id="flight-1",
                        name="find_flight",
                        arguments="{}",
                    )
                ],
                usage=agents.Usage(),
                response_id=None,
            ),
            text_response("[Перелёт](https://example.test/flight) стоит 120 EUR."),
            review_response(),
        ]

        await self.run_turn("Найди перелёт.")

        critic_input = json.loads(
            self.model.get_response.await_args_list[-1].kwargs["input"][0]["content"]
        )
        evidence = [
            item["output"]
            for item in critic_input["work"]
            if item.get("type") == "function_call_output"
        ]
        self.assertEqual(
            evidence, ["Flight costs 120 EUR: https://example.test/flight"]
        )

    async def test_failure_does_not_commit_partial_work_and_retry_can_succeed(self):
        original = [{"role": "user", "content": "Бюджет 300 евро."}]
        await self.session.add_items(original)
        self.model.get_response.side_effect = [
            text_response("Первый черновик"),
            RuntimeError("critic unavailable"),
            text_response("Ответ после повтора"),
            review_response(),
        ]

        with self.assertRaisesRegex(RuntimeError, "critic unavailable"):
            await self.run_turn()
        self.assertEqual(await self.session.get_items(), original)
        self.assertEqual(await self.run_turn(), "Ответ после повтора")
        self.assertEqual(len(await self.session.get_items()), 3)

    async def test_concurrent_dialogues_do_not_share_working_state(self):
        both_started = asyncio.Event()
        started = set()

        async def respond(**kwargs):
            inputs = kwargs["input"]
            if isinstance(inputs, list) and inputs[0]["content"].startswith("Запрос"):
                request = inputs[0]["content"]
                started.add(request)
                if len(started) == 2:
                    both_started.set()
                await asyncio.wait_for(both_started.wait(), timeout=5)
                return text_response(f"Ответ: {request}")
            payload = json.loads(inputs[0]["content"])
            request = payload["conversation"][0]["content"]
            self.assertEqual(payload["draft"], f"Ответ: {request}")
            other = "Запрос B" if request == "Запрос A" else "Запрос A"
            self.assertNotIn(other, json.dumps(payload, ensure_ascii=False))
            return review_response()

        self.model.get_response.side_effect = respond
        with contextlib.closing(agents.SQLiteSession("other-dialogue")) as other:
            answers = await asyncio.gather(
                self.run_turn("Запрос A"),
                runner.run_agent(self.agent, "Запрос B", other, tracing_disabled=True),
            )
            self.assertEqual(answers, ["Ответ: Запрос A", "Ответ: Запрос B"])
            self.assertNotIn("Запрос A", str(await other.get_items()))
            self.assertNotIn("Запрос B", str(await self.session.get_items()))


if __name__ == "__main__":
    unittest.main()
