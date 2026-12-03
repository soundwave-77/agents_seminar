import asyncio
import logging
import os
import uuid
from asyncio import Task
from typing import Any

import agents
import coolname
import deepeval.dataset
import deepeval.models
import deepeval.simulator
import httpx
import langfuse
import openai
import pandas as pd
import streamlit as st
import tenacity
from agents import SQLiteSession
from deepeval.test_case import ConversationalTestCase, Turn

from evaluation.generation_store import GenerationInputError, GenerationStore
from evaluation.simulation import IsolatedConversationSimulator
from travel_agent import runner, tracing
from ui import agent_session

logger = logging.getLogger(__name__)


def _is_transient_failure(error: BaseException) -> bool:
    """Retry temporary transport/server errors, never cancellation or invalid input."""
    if not isinstance(error, Exception):
        return False
    if isinstance(
        error,
        (
            TimeoutError,
            ConnectionError,
            httpx.TransportError,
            openai.APIConnectionError,
        ),
    ):
        return True
    status = (
        error.response.status_code
        if isinstance(error, httpx.HTTPStatusError)
        else getattr(error, "status_code", None)
    )
    return isinstance(status, int) and (status == 429 or 500 <= status < 600)


RETRY_REQUEST = tenacity.retry(
    stop=tenacity.stop_after_attempt(2),
    retry=tenacity.retry_if_exception(_is_transient_failure),
    reraise=True,
    wait=tenacity.wait_exponential_jitter(multiplier=2, max=60),
    before_sleep=tenacity.before_sleep_log(
        logger,
        logging.WARNING,
    ),
)


def generate_dialogues(
    jobs: list[dict[str, str]],
    dataset_name: str,
    *,
    agent_name: str = agent_session.DEFAULT_AGENT_NAME,
) -> None:
    """Generate missing scenarios; retain completed work across failed uploads."""
    if not jobs or any(
        not job.get("job_id", "").strip() or not job.get("job_text", "").strip()
        for job in jobs
    ):
        raise GenerationInputError("В CSV нужны непустые job_id и job_text.")
    if len({job["job_id"] for job in jobs}) != len(jobs):
        raise GenerationInputError("В CSV повторяются job_id.")
    store = GenerationStore(dataset_name, agent_name)
    cached = {job["job_id"]: store.get(job) for job in jobs}
    loop = asyncio.get_event_loop()
    st.session_state.tracing_enabled = tracing.setup_tracing()
    if not st.session_state.tracing_enabled:
        st.error("Для сохранения диалогов настрой Langfuse в .env.")
        return

    client = langfuse.get_client()
    RETRY_REQUEST(client.create_dataset)(name=dataset_name)
    dataset = RETRY_REQUEST(client.get_dataset)(dataset_name)
    saved_ids = set()
    requested = {job["job_id"]: job["job_text"] for job in jobs}
    for item in dataset.items:
        if item.status != "ACTIVE":
            continue
        metadata = item.metadata or {}
        job_id = metadata.get("job_id")
        if metadata.get("agent_name") != agent_name:
            raise GenerationInputError(
                "В датасете есть диалоги другого или неизвестного агента. "
                "Используй отдельное имя датасета."
            )
        if job_id not in requested or metadata.get("job_text") != requested[job_id]:
            raise GenerationInputError(
                "Состав сценариев изменился. Используй новый датасет."
            )
        if job_id in saved_ids:
            raise GenerationInputError("В датасете уже есть дубликаты сценариев.")
        saved_ids.add(job_id)
    st.session_state.dialogue_dataset_name = dataset_name
    st.session_state.dialogue_dataset_agent_name = agent_name
    st.session_state.dialogue_dataset_count = len(saved_ids)
    st.session_state.dialogue_dataset_total = len(jobs)
    st.session_state.dialogue_generation_failures = []
    progress = st.progress(
        len(saved_ids) / len(jobs),
        text=f"Сохранено {len(saved_ids)} из {len(jobs)} диалогов",
    )
    turn_progress = st.empty()
    turn_counts: dict[int, int] = {}
    sessions: dict[str, SQLiteSession] = {}
    saves: list[Task[None]] = []

    async def reply(input: str, thread_id: str) -> Turn:
        if thread_id not in sessions:
            sessions[thread_id] = agents.SQLiteSession(thread_id)
        session = sessions[thread_id]
        history = await session.get_items()
        try:
            answer = await runner.run_agent(
                agent,
                input,
                session=session,
            )
        except Exception:
            await session.clear_session()
            await session.add_items(history)
            raise
        return Turn(
            role="assistant",
            content=answer,
            metadata={"session_id": thread_id},
        )

    @RETRY_REQUEST
    async def save_dialogue(dialogue: dict[str, Any]) -> None:
        await client.async_api.dataset_items.create(
            dataset_name=dataset_name,
            id=dialogue["session_id"],
            input=dialogue["dialogue"],
            metadata={
                "job_id": dialogue["job_id"],
                "job_text": dialogue["job_text"],
                "session_id": dialogue["session_id"],
                "agent_name": agent_name,
            },
            source_trace_id=dialogue["source_trace_id"],
            source_observation_id=dialogue["source_observation_id"],
        )
        saved_ids.add(dialogue["job_id"])
        st.session_state.dialogue_dataset_count = len(saved_ids)
        progress.progress(
            len(saved_ids) / len(jobs),
            text=f"Сохранено {len(saved_ids)} из {len(jobs)} диалогов",
        )

    def record_failure(job_id: str, stage: str, error: Exception) -> None:
        st.session_state.dialogue_generation_failures.append(
            {"job_id": job_id, "stage": stage, "error": type(error).__name__}
        )
        st.warning(f"Сценарий {job_id}: {stage} — {type(error).__name__}.")

    async def upload(dialogue: dict[str, Any]) -> None:
        try:
            await save_dialogue(dialogue)
        except Exception as error:
            logger.exception("Failed to save scenario %s", dialogue["job_id"])
            record_failure(dialogue["job_id"], "сохранение", error)

    pending_jobs = [
        job
        for job in jobs
        if job["job_id"] not in saved_ids and not cached[job["job_id"]]
    ]
    agent = None
    if pending_jobs:
        try:
            agent = loop.run_until_complete(
                RETRY_REQUEST(agent_session.initialize)(agent_name),
            )
        except NotImplementedError:
            st.info(f"Агент {agent_name} пока не реализован.")
            return

    def on_turn(turns: list[Turn], index: int) -> None:
        turn_counts[index] = sum(turn.role == "assistant" for turn in turns)
        turn_progress.caption(
            f"Получено ответов агента: {sum(turn_counts.values())}. "
            f"Ошибок: {len(st.session_state.dialogue_generation_failures)}."
        )

    def on_dialogue_complete(
        conversation: ConversationalTestCase,
        index: int,
    ) -> None:
        session_id = str(uuid.uuid4())
        for turn in conversation.turns:
            if turn.role == "assistant" and turn.metadata:
                session_id = turn.metadata["session_id"]
                break
        dialogue = {
            "job_id": pending_jobs[index]["job_id"],
            "job_text": pending_jobs[index]["job_text"],
            "session_id": session_id,
            "dialogue": [
                turn.model_dump(
                    mode="json",
                    exclude_none=True,
                    exclude={"metadata"},
                )
                for turn in conversation.turns
            ],
        }
        with (
            langfuse.propagate_attributes(session_id=session_id),
            client.start_as_current_observation(
                name="generated_dialogue",
                as_type="span",
                input={"job_text": dialogue["job_text"]},
                output=dialogue["dialogue"],
                metadata={
                    "job_id": dialogue["job_id"],
                    "session_id": session_id,
                },
            ) as observation,
        ):
            dialogue["source_trace_id"] = observation.trace_id
            dialogue["source_observation_id"] = observation.id
        store.put(dialogue)
        saves.append(loop.create_task(upload(dialogue)))

    existing_tasks = asyncio.all_tasks(loop)
    aborted = False
    try:
        for job in jobs:
            dialogue = cached[job["job_id"]]
            if dialogue and job["job_id"] not in saved_ids:
                saves.append(loop.create_task(upload(dialogue)))
        if pending_jobs:
            simulator = IsolatedConversationSimulator(
                model_callback=reply,
                simulator_model=deepeval.models.LocalModel(
                    model=os.environ["SYNTHETIC_USER_MODEL"],
                    api_key=os.environ["OPENAI_API_KEY"],
                    base_url=os.environ.get("OPENAI_BASE_URL"),
                    generation_kwargs={"reasoning_effort": "none"},
                ),
                async_mode=True,
                max_concurrent=len(pending_jobs),
                language="Russian",
                on_error=lambda index, error: record_failure(
                    pending_jobs[index]["job_id"], "генерация", error
                ),
            )
            # LocalModel already retries individual transient API failures. Do
            # not restart a whole author/critic cycle or multiply SDK retries.
            simulator.simulate(
                conversational_goldens=[
                    deepeval.dataset.ConversationalGolden(scenario=job["job_text"])
                    for job in pending_jobs
                ],
                max_user_simulations=10,
                on_simulation_complete=on_dialogue_complete,
                on_turn=on_turn,
            )
    except BaseException:
        aborted = True
        raise
    finally:
        # A global interruption can leave SDK tasks running. Normal completion
        # must not cancel any child tasks used by uploads still in progress.
        if aborted:
            pending = asyncio.all_tasks(loop) - existing_tasks - set(saves)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(
                    asyncio.gather(*pending, return_exceptions=True)
                )
        for session in sessions.values():
            session.close()
        try:
            if saves:
                loop.run_until_complete(asyncio.gather(*saves))
        finally:
            client.flush()
    if len(saved_ids) == len(jobs):
        st.success(f"Все {len(jobs)} диалогов сохранены в Langfuse.")
    else:
        st.warning(
            "Завершённые диалоги сохранены локально. При повторном запуске "
            "с тем же датасетом они будут отправлены без повторной генерации. "
            "Незавершённые сценарии будут запущены заново."
        )


def main() -> None:
    """Generate conversations from JTBD and save them directly to Langfuse."""
    st.title("Генерация диалогов по JTBD")
    agent_name = agent_session.select_agent("generation_agent_name")
    uploaded = st.file_uploader(
        "CSV с колонками job_id и job_text",
        type="csv",
    )
    if uploaded is not None:
        if "dialogue_dataset_input" not in st.session_state:
            st.session_state.dialogue_dataset_input = coolname.generate_slug(2)
        dataset_name = st.text_input(
            "Название датасета в Langfuse",
            key="dialogue_dataset_input",
        ).strip()
        if st.button("Сгенерировать диалоги", disabled=not dataset_name):
            jobs = pd.read_csv(uploaded, dtype=str, keep_default_na=False)
            if not {"job_id", "job_text"}.issubset(jobs.columns):
                st.error("В CSV нужны колонки job_id и job_text.")
                return
            if jobs.empty:
                st.error("В CSV нужны строки с JTBD.")
                return
            try:
                with st.spinner("Генерируем и сохраняем диалоги в Langfuse…"):
                    generate_dialogues(
                        jobs.to_dict("records"),
                        dataset_name,
                        agent_name=agent_name,
                    )
            except Exception as error:
                logger.exception("Не удалось завершить генерацию и сохранение")
                st.error(
                    str(error)
                    if isinstance(error, GenerationInputError)
                    else f"Генерация остановлена: {type(error).__name__}. "
                    "Подробности — в журнале приложения."
                )

    if "dialogue_dataset_count" in st.session_state:
        dataset_agent_name = st.session_state.get(
            "dialogue_dataset_agent_name",
            agent_session.DEFAULT_AGENT_NAME,
        )
        st.caption(
            f"Датасет Langfuse — {st.session_state.dialogue_dataset_name}. "
            f"Агент — {dataset_agent_name}.",
        )
        st.write(
            f"Сохранено диалогов — {st.session_state.dialogue_dataset_count} "
            f"из {st.session_state.dialogue_dataset_total}",
        )


if __name__ == "__main__":
    main()
