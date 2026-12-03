
from dataclasses import dataclass

from agents import Agent, RunConfig
from agents.mcp import MCPServer
from pydantic import BaseModel, Field

from travel_agent.patterns.react import create_react_agent
from travel_agent.patterns.workflow import WorkflowAgent, run_stage

MAX_REVIEWS = 2


class Review(BaseModel):
    issues: list[str] = Field(
        description="Concrete corrections; empty only when the draft is acceptable."
    )


@dataclass
class ReflectionAgent(WorkflowAgent):
    author: Agent | None = None
    critic: Agent | None = None

    async def answer(self, history: list, config: RunConfig, max_turns: int) -> str:
        draft = await run_stage(self.author, history, config, max_turns)
        for _ in range(MAX_REVIEWS):
            review = await run_stage(
                self.critic,
                draft.to_input_list()
                + [{"role": "user", "content": "Проверь последний черновик автора."}],
                config,
                max_turns,
            )
            if not review.final_output.issues:
                break
            draft = await run_stage(
                self.author,
                draft.to_input_list()
                + [
                    {
                        "role": "user",
                        "content": "Исправь черновик по замечаниям критика. "
                        "Верни только полный ответ пользователю:\n"
                        + review.final_output.model_dump_json(),
                    }
                ],
                config,
                max_turns,
            )
        return str(draft.final_output)


def create_reflection_agent(servers: list[MCPServer], model_name: str) -> Agent:
    base = create_react_agent(servers, model_name)
    author = base.clone(name="reflection_author")
    critic = base.clone(
        name="reflection_critic",
        tools=[],
        mcp_servers=[],
        output_type=Review,
        instructions=base.instructions + "\nТы независимый критик черновика. "
        "Сопоставь его с последним запросом, всей историей и результатами инструментов. "
        "Проверь бюджет, даты, полноту, ссылки, отсутствие выдуманных фактов. "
        "Не требуй поиска, если сначала нужно уточнить недостающие условия. "
        "Верни только JSON с полем issues: конкретные исправления; если существенных проблем нет, "
        "верни пустой список. Не добавляй замечания ради замечаний.",
    )
    return ReflectionAgent(
        name="reflection_travel_agent",
        model=base.model,
        model_settings=base.model_settings,
        instructions=base.instructions,
        author=author,
        critic=critic,
    )
