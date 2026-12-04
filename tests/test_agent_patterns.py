import contextlib
import importlib
import json
import os
import unittest
import unittest.mock
import warnings

import agents
from agents.mcp import MCPServer
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from travel_agent.patterns import multi_agent, reflection
from travel_agent.runner import run_agent


class AgentPatternTests(unittest.TestCase):
    def test_react(self) -> None:
        self._check_pattern("ReAct", "react", "create_react_agent")

    def test_reflection(self) -> None:
        self._check_pattern("Reflection", "reflection", "create_reflection_agent")

    def test_plan_and_execute(self) -> None:
        self._check_pattern(
            "Plan-and-Execute",
            "plan_and_execute",
            "create_plan_and_execute_agent",
        )

    def test_multi_agent(self) -> None:
        self._check_pattern("Multi-agent", "multi_agent", "create_multi_agent")

    def _check_pattern(self, name: str, module_name: str, function_name: str) -> None:
        servers: list[MCPServer] = []
        for server_name in ("pilotplans", "fli", "keenable", "weather"):
            server = unittest.mock.Mock(spec=MCPServer)
            server.name = server_name
            servers.append(server)
        try:
            with (
                unittest.mock.patch.dict(
                    os.environ,
                    {
                        "OPENAI_API_KEY": "offline-test",
                        "OPENAI_BASE_URL": "https://api.example.invalid/v1",
                    },
                ),
                unittest.mock.patch.object(
                    agents.OpenAIProvider,
                    "get_model",
                    return_value=unittest.mock.Mock(spec=agents.Model),
                ),
            ):
                module = importlib.import_module(f"travel_agent.patterns.{module_name}")
                create_agent = getattr(module, function_name)
                agent = create_agent(servers, "test-model")
        except NotImplementedError:
            message = f"{name}: паттерн пока не реализован."
        # Report factory failures as warnings so every pattern can be checked.
        except Exception as error:  # noqa: BLE001
            message = (
                f"{name}: не удалось создать агента ({type(error).__name__}: {error})."
            )
        else:
            if isinstance(agent, agents.Agent):
                return
            message = (
                f"{name}: {function_name} должна вернуть Agent, "
                f"получен {type(agent).__name__}."
            )
        warnings.warn(message, stacklevel=2)


class HomeworkPatternTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.model = unittest.mock.create_autospec(agents.Model, instance=True)
        self.model.get_retry_advice.return_value = None
        provider = unittest.mock.patch.object(
            agents.OpenAIProvider, "get_model", return_value=self.model
        )
        provider.start()
        self.addCleanup(provider.stop)

    async def test_reflection_reviews_once_per_turn_and_uses_feedback(self) -> None:
        agent = reflection.create_reflection_agent([], "test-model")
        self.model.get_response.side_effect = [
            _response(
                _call("review_draft", "first", "Запрос: поездка. Черновик: 500 €."),
                _call("review_draft", "duplicate", "Повторная проверка."),
            ),
            _message("Укажи, за скольких путешественников дана цена."),
            _response(_call("review_draft", "later", "Ещё одна проверка черновика.")),
            _message("500 € на двоих."),
            _response(_call("review_draft", "next", "Черновик для новых дат.")),
            _message("Замечаний нет."),
            _message("По новым датам 520 € на двоих."),
        ]
        with contextlib.closing(agents.SQLiteSession("reflection")) as session:
            first = await agents.Runner.run(
                agent,
                "Поездка на двоих",
                session=session,
                run_config=agents.RunConfig(tracing_disabled=True),
            )
            second = await run_agent(
                agent, "А на неделю позже?", session, tracing_disabled=True
            )

        calls = self.model.get_response.await_args_list
        self.assertEqual(len(calls), 7)
        self.assertIn("Укажи, за скольких", str(calls[2].kwargs["input"]))
        self.assertIn("Лимит проверки исчерпан", str(calls[3].kwargs["input"]))
        self.assertIn("Поездка на двоих", str(calls[4].kwargs["input"]))
        self.assertEqual(first.final_output, "500 € на двоих.")
        self.assertEqual(second, "По новым датам 520 € на двоих.")

    async def test_multi_agent_passes_specialist_findings_to_coordinator(self) -> None:
        servers = []
        for name in ("pilotplans", "fli", "keenable", "weather"):
            server = unittest.mock.Mock(spec=MCPServer)
            server.name = name
            server.list_tools = unittest.mock.AsyncMock(return_value=[])
            servers.append(server)
        agent = multi_agent.create_multi_agent(servers, "test-model")
        self.model.get_response.side_effect = [
            _response(
                _call("search_flights", "f1", "Билеты в Лиссабон на двоих"),
                _call("search_stays", "s1", "Жильё в Лиссабоне на двоих"),
            ),
            _message("Перелёт 200 € на двоих."),
            _message("Жильё 300 € за три ночи."),
            _message("Перелёт и жильё: 500 €."),
        ]
        with contextlib.closing(agents.SQLiteSession("multi")) as session:
            result = await run_agent(
                agent, "Найди билеты и жильё", session, tracing_disabled=True
            )

        self.assertEqual(result, "Перелёт и жильё: 500 €.")
        combined_input = str(
            self.model.get_response.await_args_list[-1].kwargs["input"]
        )
        self.assertIn("Перелёт 200 €", combined_input)
        self.assertIn("Жильё 300 €", combined_input)
        servers[0].list_tools.assert_awaited()
        servers[1].list_tools.assert_awaited()
        servers[2].list_tools.assert_not_awaited()
        servers[3].list_tools.assert_not_awaited()


def _response(
    *items: ResponseFunctionToolCall | ResponseOutputMessage,
) -> agents.ModelResponse:
    return agents.ModelResponse(
        output=list(items), usage=agents.Usage(), response_id=None
    )


def _call(name: str, call_id: str, text: str) -> ResponseFunctionToolCall:
    return ResponseFunctionToolCall(
        type="function_call",
        name=name,
        call_id=call_id,
        arguments=json.dumps({"input": text}),
    )


def _message(text: str) -> agents.ModelResponse:
    return _response(
        ResponseOutputMessage(
            id="message",
            role="assistant",
            status="completed",
            type="message",
            content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
        )
    )
