import asyncio
import contextlib
import json
import os
import pathlib
import tempfile
import types
import unittest
from collections import Counter
from unittest import mock

import agents
import tenacity
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from evaluation import generation_store
from evaluation.simulation import IsolatedConversationSimulator
from travel_agent.patterns import plan_and_execute, reflection
from ui.pages import dialogue_generation as generation


class GenerationRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            mock.patch.object(generation.tracing, "setup_tracing", return_value=True)
        )
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(
            mock.patch.object(generation_store, "CACHE_DIR", pathlib.Path(directory))
        )
        self.enterContext(
            mock.patch.dict(
                os.environ,
                {"SYNTHETIC_USER_MODEL": "test-user", "OPENAI_API_KEY": "test-key"},
            )
        )
        self.loop_runner = self.enterContext(asyncio.Runner())
        self.enterContext(
            mock.patch.object(
                generation.asyncio,
                "get_event_loop",
                return_value=self.loop_runner.get_loop(),
            )
        )
        self.ui = mock.MagicMock()
        self.ui.session_state.tracing_enabled = True
        self.enterContext(mock.patch.object(generation, "st", self.ui))
        self.initialize = self.enterContext(
            mock.patch.object(generation.agent_session, "initialize")
        )
        self.client = mock.Mock()
        self.items = []
        self.client.get_dataset.side_effect = lambda name: types.SimpleNamespace(
            items=self.items
        )
        self.client.start_as_current_observation.side_effect = lambda **kwargs: (
            contextlib.nullcontext(
                types.SimpleNamespace(trace_id="trace", id="observation")
            )
        )
        self.uploads = []
        self.fail_upload = False

        async def upload(**kwargs):
            self.uploads.append(kwargs)
            if self.fail_upload:
                raise TimeoutError("Langfuse unavailable")
            self.items.append(
                types.SimpleNamespace(
                    status="ACTIVE", metadata=kwargs["metadata"], id=kwargs["id"]
                )
            )

        self.client.async_api.dataset_items.create = mock.AsyncMock(side_effect=upload)
        self.enterContext(
            mock.patch.object(
                generation.langfuse, "get_client", return_value=self.client
            )
        )
        self.enterContext(
            mock.patch.object(
                generation,
                "RETRY_REQUEST",
                tenacity.retry(
                    stop=tenacity.stop_after_attempt(2),
                    retry=tenacity.retry_if_exception(generation._is_transient_failure),
                    wait=tenacity.wait_none(),
                    reraise=True,
                ),
            )
        )
        self.jobs = [
            {"job_id": str(index), "job_text": name}
            for index, name in enumerate(
                ("alpha-scenario", "beta-scenario", "gamma-scenario")
            )
        ]
        self.calls = Counter()
        self.fail_agent = set()
        self.fail_user = set()

        async def answer(agent, input, *, session):
            self.calls[input] += 1
            await asyncio.sleep(0)
            if input in self.fail_agent:
                raise agents.ModelBehaviorError("Invalid critic JSON")
            await session.add_items(
                [
                    {"role": "user", "content": input},
                    {"role": "assistant", "content": input},
                ]
            )
            return input

        async def synthetic_user(model, prompt, schema, **kwargs):
            name = next(
                job["job_text"] for job in self.jobs if job["job_text"] in prompt
            )
            await asyncio.sleep(0)
            if name in self.fail_user:
                raise ValueError("Invalid synthetic user JSON")
            return schema(simulated_input=name), 0.0

        self.real_run_agent = generation.runner.run_agent
        self.enterContext(
            mock.patch.object(generation.runner, "run_agent", side_effect=answer)
        )
        self.enterContext(
            mock.patch.object(
                generation.deepeval.models.LocalModel, "a_generate", synthetic_user
            )
        )

    def run_batch(self, jobs=None):
        generation.generate_dialogues(
            self.jobs if jobs is None else jobs,
            "recovery-test",
            agent_name="Reflection",
        )

    def test_bad_critic_does_not_cancel_other_dialogues_and_retry_skips_saved(self):
        self.fail_agent.add("beta-scenario")
        self.run_batch()

        self.assertEqual(
            self.calls, {"alpha-scenario": 10, "beta-scenario": 1, "gamma-scenario": 10}
        )
        self.assertEqual(self.ui.session_state.dialogue_dataset_count, 2)
        self.assertEqual(
            self.ui.session_state.dialogue_generation_failures,
            [{"job_id": "1", "stage": "генерация", "error": "ModelBehaviorError"}],
        )
        self.assertEqual({item.metadata["job_id"] for item in self.items}, {"0", "2"})

        self.fail_agent.clear()
        self.run_batch()
        self.assertEqual(
            self.calls,
            {"alpha-scenario": 10, "beta-scenario": 11, "gamma-scenario": 10},
        )
        self.assertEqual(self.ui.session_state.dialogue_dataset_count, 3)
        self.assertEqual(self.items[-1].metadata["job_id"], "1")
        before = self.calls.copy()
        self.run_batch()
        self.assertEqual(self.calls, before)
        self.assertEqual(len(self.items), 3)

    def test_synthetic_user_failure_is_isolated_too(self):
        self.fail_user.add("beta-scenario")
        self.run_batch()
        self.assertEqual(self.calls, {"alpha-scenario": 10, "gamma-scenario": 10})
        self.assertEqual(self.ui.session_state.dialogue_dataset_count, 2)
        self.assertEqual(
            self.ui.session_state.dialogue_generation_failures[0]["error"], "ValueError"
        )

    def test_upload_failure_retries_from_disk_without_any_model_calls(self):
        self.fail_upload = True
        self.run_batch()
        self.assertEqual(self.ui.session_state.dialogue_dataset_count, 0)
        self.assertEqual(len(self.uploads), 6)  # Two upload attempts per dialogue.
        self.assertEqual(len(self.ui.session_state.dialogue_generation_failures), 3)
        self.assertFalse(
            any(
                call.args and call.args[0] > 0
                for call in self.ui.progress.return_value.progress.call_args_list
            )
        )
        first_ids = {upload["id"] for upload in self.uploads}
        calls = self.calls.copy()
        # A new generate_dialogues invocation opens a new store from disk.
        self.fail_upload = False
        self.initialize.reset_mock()
        self.initialize.side_effect = RuntimeError("MCP unavailable")
        self.run_batch()
        self.assertEqual(self.calls, calls)
        self.initialize.assert_not_called()
        self.assertEqual({item.id for item in self.items}, first_ids)
        self.assertEqual(self.ui.session_state.dialogue_dataset_count, 3)

    def test_existing_remote_dialogues_are_skipped_even_without_local_cache(self):
        self.items.append(
            types.SimpleNamespace(
                id="already-saved",
                status="ACTIVE",
                metadata={**self.jobs[0], "agent_name": "Reflection"},
            )
        )
        self.run_batch()
        self.assertEqual(self.calls, {"beta-scenario": 10, "gamma-scenario": 10})
        self.assertEqual(self.ui.session_state.dialogue_dataset_count, 3)

    def test_changed_scenario_and_mixed_pattern_fail_before_model_calls(self):
        self.run_batch()
        calls = self.calls.copy()
        with self.assertRaises(generation_store.GenerationInputError):
            self.run_batch([{**self.jobs[0], "job_text": "Changed"}])
        self.items[0].metadata["agent_name"] = "ReAct"
        with self.assertRaises(generation_store.GenerationInputError):
            self.run_batch()
        self.assertEqual(self.calls, calls)

    def test_invalid_csv_fails_before_initialization(self):
        for jobs in (
            [],
            [self.jobs[0], self.jobs[0]],
            [{"job_id": "1", "job_text": " "}],
        ):
            with (
                self.subTest(jobs=jobs),
                self.assertRaises(generation_store.GenerationInputError),
            ):
                self.run_batch(jobs)
        self.initialize.assert_not_called()

    def test_cancellation_still_propagates(self):
        simulator = IsolatedConversationSimulator(
            model_callback=mock.AsyncMock(),
            simulator_model=generation.deepeval.models.LocalModel(
                model="test-user", api_key="test-key"
            ),
            on_error=mock.Mock(),
        )
        with (
            mock.patch.object(
                generation.deepeval.simulator.ConversationSimulator,
                "_a_simulate_single_conversation",
                side_effect=asyncio.CancelledError,
            ),
            self.assertRaises(asyncio.CancelledError),
        ):
            self.loop_runner.run(simulator._a_simulate_single_conversation(index=0))
        simulator.on_error.assert_not_called()

    def test_ten_full_dialogues_through_real_plan_and_execute_and_simulator(self):
        self.jobs = [
            {"job_id": str(index), "job_text": f"scenario[{index:02d}]"}
            for index in range(10)
        ]
        model = mock.create_autospec(agents.Model, instance=True)
        model.get_retry_advice.return_value = None

        async def respond(**kwargs):
            await asyncio.sleep(0)
            inputs = kwargs["input"]
            payload = json.loads(inputs[0]["content"])
            if kwargs["output_schema"] is not None:
                output = '{"clarification":"","steps":["Проверь данные"]}'
            elif "results" in payload:
                self.assertEqual(len(payload["results"]), 1)
                output = "Итоговый ответ по плану"
            elif not any(item.get("type") == "function_call_output" for item in inputs):
                return agents.ModelResponse(
                    output=[
                        ResponseFunctionToolCall(
                            type="function_call",
                            call_id="current-date",
                            name="get_current_date",
                            arguments="{}",
                        )
                    ],
                    usage=agents.Usage(),
                    response_id=None,
                )
            else:
                output = "Результат шага"
            return agents.ModelResponse(
                output=[
                    ResponseOutputMessage(
                        id="message",
                        type="message",
                        role="assistant",
                        status="completed",
                        content=[
                            ResponseOutputText(
                                type="output_text", text=output, annotations=[]
                            )
                        ],
                    )
                ],
                usage=agents.Usage(),
                response_id=None,
            )

        model.get_response.side_effect = respond
        with mock.patch.object(agents.OpenAIProvider, "get_model", return_value=model):
            self.initialize.return_value = (
                plan_and_execute.create_plan_and_execute_agent([], "test-model")
            )

        async def run_without_export(*args, **kwargs):
            return await self.real_run_agent(*args, **kwargs, tracing_disabled=True)

        with mock.patch.object(generation.runner, "run_agent", run_without_export):
            generation.generate_dialogues(
                self.jobs, "plan-integration", agent_name="Plan-and-Execute"
            )

        self.assertEqual(self.ui.session_state.dialogue_dataset_count, 10)
        self.assertEqual(self.ui.session_state.dialogue_generation_failures, [])
        self.assertEqual(model.get_response.await_count, 400)
        for upload in self.uploads:
            self.assertEqual(upload["metadata"]["agent_name"], "Plan-and-Execute")
            self.assertEqual(len(upload["input"]), 20)
            self.assertEqual(
                [
                    turn["content"]
                    for turn in upload["input"]
                    if turn["role"] == "assistant"
                ],
                ["Итоговый ответ по плану"] * 10,
            )

    def test_ten_full_dialogues_through_real_reflection_and_simulator(self):
        self.jobs = [
            {"job_id": str(index), "job_text": f"scenario[{index:02d}]"}
            for index in range(10)
        ]
        model = mock.create_autospec(agents.Model, instance=True)
        model.get_retry_advice.return_value = None

        async def respond(**kwargs):
            await asyncio.sleep(0)
            inputs = kwargs["input"]
            if kwargs["output_schema"] is not None:
                draft = json.loads(inputs[0]["content"])["draft"]
                output = json.dumps(
                    {"issues": ["Уточни ответ."] if draft == "Черновик" else []}
                )
            elif any(
                "Замечания — данные" in str(item.get("content", "")) for item in inputs
            ):
                output = "Итоговый ответ"
            elif not any(item.get("type") == "function_call_output" for item in inputs):
                return agents.ModelResponse(
                    output=[
                        ResponseFunctionToolCall(
                            type="function_call",
                            call_id="current-date",
                            name="get_current_date",
                            arguments="{}",
                        )
                    ],
                    usage=agents.Usage(),
                    response_id=None,
                )
            else:
                output = "Черновик"
            return agents.ModelResponse(
                output=[
                    ResponseOutputMessage(
                        id="message",
                        type="message",
                        role="assistant",
                        status="completed",
                        content=[
                            ResponseOutputText(
                                type="output_text", text=output, annotations=[]
                            )
                        ],
                    )
                ],
                usage=agents.Usage(),
                response_id=None,
            )

        model.get_response.side_effect = respond
        with mock.patch.object(agents.OpenAIProvider, "get_model", return_value=model):
            self.initialize.return_value = reflection.create_reflection_agent(
                [], "test-model"
            )

        async def run_without_export(*args, **kwargs):
            return await self.real_run_agent(*args, **kwargs, tracing_disabled=True)

        with mock.patch.object(generation.runner, "run_agent", run_without_export):
            self.run_batch()

        self.assertEqual(self.ui.session_state.dialogue_dataset_count, 10)
        self.assertEqual(self.ui.session_state.dialogue_generation_failures, [])
        self.assertEqual(len(self.items), 10)
        self.assertEqual(model.get_response.await_count, 500)
        for upload in self.uploads:
            self.assertEqual(len(upload["input"]), 20)
            self.assertEqual(
                [
                    turn["content"]
                    for turn in upload["input"]
                    if turn["role"] == "assistant"
                ],
                ["Итоговый ответ"] * 10,
            )


if __name__ == "__main__":
    unittest.main()
