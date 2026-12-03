import asyncio
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import agents
from agents.exceptions import ModelBehaviorError
from agents.mcp import MCPServer

from travel_agent.patterns.multi_agent import create_multi_agent
from travel_agent.patterns.plan_and_execute import create_plan_and_execute_agent
from travel_agent.runner import run_agent


class TravelWorkflowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.session = agents.SQLiteSession("test-dialogue")
        self.addCleanup(self.session.close)
        self.servers = []
        for name in ("fli", "pilotplans", "keenable", "weather"):
            server = Mock(spec=MCPServer)
            server.name = name
            self.servers.append(server)
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test"}))
        self.enterContext(
            patch.object(
                agents.OpenAIProvider, "get_model", return_value=Mock(spec=agents.Model)
            )
        )

    async def test_steps_reuse_prior_results_and_only_final_answer_enters_session(self):
        agent = create_plan_and_execute_agent(self.servers, "test-model")
        await self.session.add_items(
            [
                {"role": "user", "content": "We arrive on Friday."},
                {"role": "assistant", "content": "Understood."},
            ]
        )
        outputs = iter(
            [
                '{"steps":["Check flights","Find a hotel"],"question":null}',
                "Arrives Friday at 21:00",
                "Hotel accepts late check-in",
                "A combined option",
            ]
        )

        async def stage_response(stage, items, *, max_turns, run_config):
            self.assertEqual(items[0]["content"], "We arrive on Friday.")
            self.assertEqual(items[2]["content"], "Find flights and a hotel")
            self.assertEqual(run_config.group_id, "test-dialogue")
            self.assertEqual(stage.model_settings, agent.model_settings)
            return SimpleNamespace(final_output=next(outputs))

        with patch.object(agents.Runner, "run", side_effect=stage_response) as run:
            answer = await run_agent(
                agent, "Find flights and a hotel", self.session, tracing_disabled=True
            )

        self.assertEqual(answer, "A combined option")
        names = [call.args[0].name for call in run.call_args_list]
        self.assertEqual(
            names,
            [
                "travel_planner",
                "travel_step_executor",
                "travel_step_executor",
                "travel_plan_finalizer",
            ],
        )
        hotel_context = json.loads(run.call_args_list[2].args[1][-1]["content"])
        self.assertEqual(hotel_context["current_step"], "Find a hotel")
        self.assertEqual(
            hotel_context["previous_results"][0]["result"], "Arrives Friday at 21:00"
        )
        saved = await self.session.get_items()
        self.assertEqual(len(saved), 4)
        self.assertEqual(saved[-1]["content"], "A combined option")

    async def test_specialists_run_concurrently_with_own_tools_then_coordinator(self):
        agent = create_multi_agent(self.servers, "test-model")
        seen = set()
        both_started = asyncio.Event()

        async def stage_response(stage, items, **kwargs):
            if stage.name == "travel_dispatcher":
                self.assertEqual(stage.tools, [])
                self.assertIn("local_date", json.loads(items[-1]["content"]))
                return SimpleNamespace(
                    final_output=json.dumps(
                        {
                            "assignments": [
                                {"specialty": "transport", "task": "Find flights"},
                                {"specialty": "lodging", "task": "Find a hotel"},
                            ],
                            "question": None,
                        }
                    )
                )
            if stage.name == "travel_coordinator":
                summary = json.loads(items[-1]["content"])["specialist_results"]
                self.assertEqual(
                    [(result["specialty"], result["result"]) for result in summary],
                    [("transport", "fli"), ("lodging", "pilotplans")],
                )
                self.assertEqual(stage.mcp_servers, [])
                return SimpleNamespace(final_output="Compatible itinerary")
            allowed = [server.name for server in stage.mcp_servers]
            expected = {
                "travel_transport_specialist": ["fli"],
                "travel_lodging_specialist": ["pilotplans"],
            }
            self.assertEqual(allowed, expected[stage.name])
            seen.add(stage.name)
            if len(seen) == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=2)
            return SimpleNamespace(final_output=allowed[0])

        with patch.object(agents.Runner, "run", side_effect=stage_response) as run:
            answer = await run_agent(
                agent, "Find flights and a hotel", self.session, tracing_disabled=True
            )
        self.assertEqual(answer, "Compatible itinerary")
        self.assertEqual(run.await_count, 4)

    async def test_malformed_route_can_be_corrected_to_a_clarifying_question(self):
        agent = create_plan_and_execute_agent(self.servers, "test-model")
        with patch.object(
            agents.Runner,
            "run",
            side_effect=[
                SimpleNamespace(final_output="Not a JSON object"),
                SimpleNamespace(
                    final_output='{"steps":[],"question":"What are the dates?"}'
                ),
            ],
        ) as run:
            answer = await run_agent(
                agent, "A trip", self.session, tracing_disabled=True
            )
        self.assertEqual(answer, "What are the dates?")
        self.assertEqual(run.await_count, 2)
        correction = json.loads(run.call_args_list[1].args[1][-1]["content"])
        self.assertEqual(correction["previous_output"], "Not a JSON object")

    async def test_dispatcher_recovers_from_a_role_emitted_as_a_tool(self):
        agent = create_multi_agent(self.servers, "test-model")
        with patch.object(
            agents.Runner,
            "run",
            side_effect=[
                ModelBehaviorError("Tool activities not found"),
                SimpleNamespace(
                    final_output='{"assignments":[],"question":"What is the city?"}'
                ),
            ],
        ) as run:
            answer = await run_agent(
                agent, "Find something", self.session, tracing_disabled=True
            )
        self.assertEqual(answer, "What is the city?")
        self.assertEqual(run.await_count, 2)
