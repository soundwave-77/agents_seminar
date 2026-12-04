import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import agents
from agents.mcp import MCPServer
from agents.run_config import ModelInputData

from travel_agent import runner
from travel_agent.patterns import plan_and_execute, reflection
from travel_agent.patterns.bounded import TOTAL_TOOL_CHARS, limit_tool_context


def result(text, inputs=None):
    if isinstance(text, plan_and_execute.Plan):
        text = "".join(f"<step>{step}</step>" for step in text.steps)
    return SimpleNamespace(
        final_output=text,
        to_input_list=lambda: [
            *(inputs or []),
            {"role": "assistant", "content": str(text)},
        ],
    )


class ImplementedWorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.session = agents.SQLiteSession("workflow-test")
        self.servers = [Mock(spec=MCPServer)]
        self.model = Mock(spec=agents.Model)
        self.provider = patch.object(
            agents.OpenAIProvider, "get_model", return_value=self.model
        )
        self.provider.start()
        self.addCleanup(self.provider.stop)
        self.addCleanup(self.session.close)

    def assert_settings(self, calls, root):
        for call in calls:
            child = call.args[0]
            self.assertIs(child.model, self.model)
            self.assertEqual(child.model_settings, root.model_settings)
            self.assertEqual(child.model_settings.temperature, 0)
            self.assertEqual(child.model_settings.top_p, 1)
            self.assertEqual(child.model_settings.reasoning.effort, "medium")
            self.assertTrue(call.kwargs["run_config"].tracing_disabled)
            self.assertEqual(
                call.kwargs["run_config"].group_id, self.session.session_id
            )

    async def test_reflection_revises_and_keeps_only_final_answer_in_memory(self):
        previous = [
            {"role": "user", "content": "Нас двое, бюджет 900 евро."},
            {"role": "assistant", "content": "Какие даты?"},
        ]
        await self.session.add_items(previous)
        root = reflection.create_reflection_agent(self.servers, "test-model")
        evidence = {"type": "function_call_output", "output": "Hotel: 300 EUR"}
        draft = result("Черновик", [*previous, evidence])
        with patch.object(
            agents.Runner,
            "run",
            AsyncMock(
                side_effect=[
                    draft,
                    result("Укажи валюту цены."),
                    result("Итого 300 евро."),
                ]
            ),
        ) as run:
            answer = await runner.run_agent(
                root, "10–13 июня", self.session, tracing_disabled=True
            )
        self.assertEqual(answer, "Итого 300 евро.")
        self.assertEqual(run.await_count, 3)
        review = json.loads(run.await_args_list[1].args[1])
        self.assertEqual(review["dialogue"][:2], previous)
        self.assertEqual(review["tool_results"], [evidence])
        self.assertIn("Укажи валюту", run.await_args_list[2].args[1][-1]["content"])
        self.assertEqual(run.await_args_list[1].args[0].mcp_servers, [])
        self.assertEqual(
            await self.session.get_items(),
            [
                *previous,
                {"role": "user", "content": "10–13 июня"},
                {"role": "assistant", "content": answer},
            ],
        )
        self.assert_settings(run.await_args_list, root)

    async def test_reflection_stops_when_critic_has_no_issues(self):
        root = reflection.create_reflection_agent(self.servers, "test-model")
        with patch.object(
            agents.Runner,
            "run",
            AsyncMock(
                side_effect=[
                    result("Уточните даты."),
                    result("OK"),
                ]
            ),
        ) as run:
            answer = await runner.run_agent(
                root, "Нужен перелёт", self.session, tracing_disabled=True
            )
        self.assertEqual(answer, "Уточните даты.")
        self.assertEqual(run.await_count, 2)

    async def test_failed_revision_does_not_pollute_session(self):
        root = reflection.create_reflection_agent(self.servers, "test-model")
        with (
            patch.object(
                agents.Runner,
                "run",
                AsyncMock(
                    side_effect=[
                        result("Черновик"),
                        result("Исправь сумму"),
                        RuntimeError("network"),
                    ]
                ),
            ),
            self.assertRaises(RuntimeError),
        ):
            await runner.run_agent(root, "Запрос", self.session, tracing_disabled=True)
        self.assertEqual(await self.session.get_items(), [])

    async def test_plan_passes_conditions_and_previous_results_to_every_step(self):
        previous = [{"role": "user", "content": "Двое, бюджет 1200 евро."}]
        await self.session.add_items(previous)
        root = plan_and_execute.create_plan_and_execute_agent(
            self.servers, "test-model"
        )
        steps = ["Найти перелёт", "Найти жильё", "Подобрать досуг"]
        with patch.object(
            agents.Runner,
            "run",
            AsyncMock(
                side_effect=[
                    result(plan_and_execute.Plan(steps=steps)),
                    result("Билеты 300 EUR"),
                    result("Отель 400 EUR"),
                    result("Музей 40 EUR"),
                    result("Всего 740 EUR"),
                ]
            ),
        ) as run:
            answer = await runner.run_agent(
                root, "Три ночи в Лиссабоне", self.session, tracing_disabled=True
            )
        self.assertEqual(run.await_count, 5)
        self.assertEqual(answer, "Всего 740 EUR")
        first = json.loads(run.await_args_list[1].args[1])
        second = json.loads(run.await_args_list[2].args[1])
        third = json.loads(run.await_args_list[3].args[1])
        combined = json.loads(run.await_args_list[4].args[1])
        self.assertEqual(first["dialogue"][:1], previous)
        self.assertEqual(first["previous_results"], [])
        self.assertEqual(second["previous_results"][0]["result"], "Билеты 300 EUR")
        self.assertEqual(len(third["previous_results"]), 2)
        self.assertEqual(combined["plan"], steps)
        self.assertEqual(len(combined["results"]), 3)
        self.assertIsNone(run.await_args_list[0].args[0].output_type)
        self.assertEqual(run.await_args_list[0].args[0].mcp_servers, [])
        self.assertEqual(run.await_args_list[0].args[0].tools, [])
        self.assertEqual(run.await_args_list[4].args[0].tools, [])
        self.assertEqual(run.await_args_list[4].args[0].mcp_servers, [])
        self.assertEqual(len(await self.session.get_items()), 3)
        self.assert_settings(run.await_args_list, root)

    async def test_single_step_plan_needs_no_extra_composer_call(self):
        root = plan_and_execute.create_plan_and_execute_agent(self.servers, "test-model")
        with patch.object(
            agents.Runner,
            "run",
            AsyncMock(side_effect=[
                result(plan_and_execute.Plan(steps=["Уточнить даты"])),
                result("Какие даты поездки?"),
            ]),
        ) as run:
            answer = await runner.run_agent(
                root, "Нужны билеты", self.session, tracing_disabled=True
            )
        self.assertEqual(answer, "Какие даты поездки?")
        self.assertEqual(run.await_count, 2)
        self.assertEqual((await self.session.get_items())[-1]["content"], answer)

    async def test_executor_limit_keeps_tool_evidence_and_finishes_without_search(self):
        root = plan_and_execute.create_plan_and_execute_agent(self.servers, "test-model")
        evidence = {"type": "function_call_output", "call_id": "search-1", "output": "Hotel: 300 EUR"}
        failure = agents.MaxTurnsExceeded("limit")
        failure.run_data = SimpleNamespace(
            input=[{"role": "user", "content": "Нужен отель, бюджет 500 евро"}],
            new_items=[SimpleNamespace(to_input_item=lambda: evidence)],
        )
        with patch.object(
            agents.Runner, "run", AsyncMock(side_effect=[
                result(plan_and_execute.Plan(steps=["Найти отель"])),
                failure,
                result("Найден отель за 300 евро. Условия отмены неизвестны."),
            ]),
        ) as run:
            answer = await runner.run_agent(root, "Нужен отель", self.session, tracing_disabled=True)
        self.assertIn("300 евро", answer)
        self.assertEqual(run.await_count, 3)
        final_call = run.await_args_list[2]
        self.assertIn(evidence, final_call.args[1])
        self.assertEqual(final_call.args[0].tools, [])
        self.assertEqual(final_call.args[0].mcp_servers, [])
        self.assertEqual(final_call.kwargs["max_turns"], 1)
        self.assert_settings(run.await_args_list, root)

    async def test_reflection_limit_preserves_evidence_for_critic(self):
        root = reflection.create_reflection_agent(self.servers, "test-model")
        evidence = {"type": "function_call_output", "output": "Hotel: 300 EUR"}
        failure = agents.MaxTurnsExceeded("limit")
        failure.run_data = SimpleNamespace(
            input=[{"role": "user", "content": "Нужен отель"}],
            new_items=[SimpleNamespace(to_input_item=lambda: evidence)],
        )
        with patch.object(agents.Runner, "run", AsyncMock(side_effect=[
            failure, result("Найден отель за 300 евро.", [evidence]), result("OK"),
        ])) as run:
            answer = await runner.run_agent(root, "Нужен отель", self.session, tracing_disabled=True)
        self.assertIn("300 евро", answer)
        self.assertEqual(run.await_count, 3)
        critique_input = json.loads(run.await_args_list[2].args[1])
        self.assertEqual(critique_input["tool_results"], [evidence])
        self.assertEqual(run.await_args_list[1].args[0].tools, [])
        self.assert_settings(run.await_args_list, root)

    def test_large_tool_context_is_bounded_without_mutating_sources(self):
        question = {"role": "user", "content": "Нас двое, бюджет 900 евро"}
        outputs = [{"type": "function_call_output", "call_id": str(i),
                    "output": "Данные" * 10_000 + "https://source.example/hotel"} for i in range(10)]
        data = SimpleNamespace(model_data=ModelInputData(
            input=[question, *outputs], instructions="Сохраняй ограничения"))
        limited = limit_tool_context(data)
        self.assertEqual(limited.instructions, data.model_data.instructions)
        self.assertEqual(limited.input[0], question)
        self.assertLessEqual(sum(len(x["output"]) for x in limited.input[1:]), TOTAL_TOOL_CHARS)
        for original, compact in zip(outputs, limited.input[1:]):
            self.assertEqual(compact["call_id"], original["call_id"])
            self.assertIn("сокращён", compact["output"])
            self.assertTrue(compact["output"].endswith("https://source.example/hotel"))
            self.assertGreater(len(original["output"]), len(compact["output"]))

    def test_plain_plan_protocol_and_unformatted_fallback(self):
        plan = plan_and_execute.parse_plan("<step>Билеты</step>\n<step>Отель</step>")
        self.assertEqual(plan.steps, ["Билеты", "Отель"])
        self.assertEqual(plan_and_execute.parse_plan("Уточнить даты").steps, ["Уточнить даты"])
        with self.assertRaises(ValueError):
            plan_and_execute.parse_plan("   ")

    def test_plan_size_is_bounded(self):
        with self.assertRaises(ValueError):
            plan_and_execute.Plan(steps=[])
        with self.assertRaises(ValueError):
            plan_and_execute.Plan(steps=["step"] * 4)

        with self.assertRaises(ValueError):
            plan_and_execute.Plan(steps=[" "])
