import contextlib
import os
import tempfile
import unittest
import unittest.mock

import agents
import agents.mcp
import openai.types.responses
import openai.types.shared
from agents import ModelResponse

from travel_agent import tools
from travel_agent.patterns import multi_agent, reflection


def _text_response(text: str) -> ModelResponse:
    return ModelResponse(
        output=[
            openai.types.responses.ResponseOutputMessage(
                id="message-1",
                type="message",
                role="assistant",
                status="completed",
                content=[
                    openai.types.responses.ResponseOutputText(
                        type="output_text",
                        text=text,
                        annotations=[],
                    ),
                ],
            ),
        ],
        usage=agents.Usage(),
        response_id=None,
    )


def _tool_call(name: str, arguments: str, call_id: str) -> ModelResponse:
    return ModelResponse(
        output=[
            openai.types.responses.ResponseFunctionToolCall(
                type="function_call",
                call_id=call_id,
                name=name,
                arguments=arguments,
            ),
        ],
        usage=agents.Usage(),
        response_id=None,
    )


class ImplementedPatternsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        environment = unittest.mock.patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "test-key", "OPENAI_BASE_URL": ""},
        )
        environment.start()
        self.addCleanup(environment.stop)
        self.model = unittest.mock.create_autospec(agents.Model, instance=True)
        self.model.get_retry_advice.return_value = None
        self.servers = []
        for name in ("pilotplans", "fli", "keenable", "weather"):
            server = unittest.mock.Mock(spec=agents.mcp.MCPServer)
            server.name = name
            server.list_tools = unittest.mock.AsyncMock(return_value=[])
            self.servers.append(server)

    def _assert_default_settings(self, agent: agents.Agent) -> None:
        self.assertEqual(agent.model_settings.temperature, 0)
        self.assertEqual(agent.model_settings.top_p, 1)
        self.assertEqual(
            agent.model_settings.reasoning,
            openai.types.shared.Reasoning(effort="medium"),
        )

    async def test_reflection_loads_from_any_directory_and_revises_up_to_limit(
        self,
    ) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            unittest.mock.patch.object(
                agents.OpenAIProvider,
                "get_model",
                return_value=self.model,
            ),
            contextlib.chdir(directory),
        ):
            agent = reflection.create_reflection_agent([], "test-model")

        self._assert_default_settings(agent)
        self.assertEqual(
            [tool.name for tool in agent.tools],
            ["prepare_draft", "review_draft"],
        )

        self.model.get_response.side_effect = [
            _tool_call(
                "prepare_draft",
                '{"requirements": "Рим", "previous_draft": "", "critique": ""}',
                "c1",
            ),
            _text_response("Черновик 1"),
            _tool_call(
                "review_draft",
                '{"requirements": "Рим", "draft": "Черновик 1"}',
                "c2",
            ),
            _text_response("1. Нет ссылки на отель"),
            _tool_call(
                "prepare_draft",
                '{"requirements": "Рим", "previous_draft": "Черновик 1", "critique": "1. Нет ссылки"}',
                "c3",
            ),
            _text_response("Черновик 2 со ссылкой"),
            _tool_call(
                "review_draft",
                '{"requirements": "Рим", "draft": "Черновик 2 со ссылкой"}',
                "c4",
            ),
            _text_response("ЗАМЕЧАНИЙ НЕТ"),
            _tool_call(
                "review_draft",
                '{"requirements": "Рим", "draft": "Черновик 2 со ссылкой"}',
                "c5",
            ),
            _text_response("Итоговый ответ со ссылкой"),
        ]

        result = await agents.Runner.run(
            agent,
            "Подбери отель в Риме",
            run_config=agents.RunConfig(tracing_disabled=True),
        )
        self.assertEqual(result.final_output, "Итоговый ответ со ссылкой")
        self.assertEqual(self.model.get_response.await_count, 10)

    async def test_multi_agent_partitions_mcp_servers_across_specialists(
        self,
    ) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            unittest.mock.patch.object(
                agents.OpenAIProvider,
                "get_model",
                return_value=self.model,
            ),
            contextlib.chdir(directory),
        ):
            coordinator = multi_agent.create_multi_agent(self.servers, "test-model")

        self._assert_default_settings(coordinator)
        self.assertEqual(coordinator.mcp_servers, [])
        self.assertIn(tools.get_current_date, coordinator.tools)
        tool_by_name = {tool.name: tool for tool in coordinator.tools}
        self.assertEqual(
            set(tool_by_name),
            {
                "get_current_date",
                "find_flights",
                "find_stays",
                "find_activities",
                "check_weather",
            },
        )

        expected_servers = {
            "find_flights": ["fli", "keenable"],
            "find_stays": ["pilotplans"],
            "find_activities": ["keenable"],
            "check_weather": ["weather"],
        }
        for tool_name, server_names in expected_servers.items():
            specialist = tool_by_name[tool_name]._agent_instance
            self._assert_default_settings(specialist)
            self.assertEqual(
                [server.name for server in specialist.mcp_servers],
                server_names,
            )


if __name__ == "__main__":
    unittest.main()
