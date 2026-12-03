"""Local outbox for completed dialogues, independent of Streamlit session state."""

import hashlib
import json
import os
import pathlib
import tempfile

CACHE_DIR = pathlib.Path(__file__).resolve().parents[1] / ".generation_cache"


class GenerationInputError(ValueError):
    """A validation error safe to display in the UI."""


class GenerationStore:
    def __init__(self, dataset_name: str, agent_name: str):
        identity = json.dumps(
            [
                os.environ.get("LANGFUSE_BASE_URL", ""),
                os.environ.get("LANGFUSE_PUBLIC_KEY", ""),
                dataset_name,
            ]
        )
        self.path = CACHE_DIR / (
            hashlib.sha256(identity.encode()).hexdigest() + ".json"
        )
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            if self.data["agent_name"] != agent_name:
                raise GenerationInputError(
                    "Этот датасет уже используется другим агентом."
                )
        else:
            self.data = {
                "dataset_name": dataset_name,
                "agent_name": agent_name,
                "completed": {},
            }
        # Verify local storage before spending any model calls.
        self._write()

    def get(self, job: dict[str, str]) -> dict | None:
        dialogue = self.data["completed"].get(job["job_id"])
        if dialogue and dialogue["job_text"] != job["job_text"]:
            raise GenerationInputError(
                f"Сценарий {job['job_id']} изменился. Используй новое имя датасета."
            )
        return dialogue

    def put(self, dialogue: dict) -> None:
        self.data["completed"][dialogue["job_id"]] = dialogue
        self._write()

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent, delete=False
            ) as file:
                temporary = pathlib.Path(file.name)
                json.dump(self.data, file, ensure_ascii=False)
                file.flush()
                os.fsync(file.fileno())
            temporary.replace(self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
