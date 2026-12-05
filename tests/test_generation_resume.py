
import types
from unittest.mock import MagicMock, patch

import pandas as pd

from ui.pages import dialogue_generation as page


def test_resume_only_generates_missing_jobs():
    ui = MagicMock()
    ui.checkbox.return_value = True
    ui.button.return_value = True
    ui.text_input.return_value = "existing"
    client = MagicMock()
    client.get_dataset.return_value.items = [
        types.SimpleNamespace(status="ACTIVE", metadata={"job_id": "done"})
    ]
    jobs = pd.DataFrame(
        [
            {"job_id": "done", "job_text": "Saved scenario"},
            {"job_id": "pending", "job_text": "Missing scenario"},
        ]
    )
    with (
        patch.object(page, "st", ui),
        patch.object(page.langfuse, "get_client", return_value=client),
        patch.object(page.pd, "read_csv", return_value=jobs),
        patch.object(page.agent_session, "select_agent", return_value="Reflection"),
        patch.object(page, "generate_dialogues") as generate,
    ):
        page.main()
    generate.assert_called_once_with(
        [{"job_id": "pending", "job_text": "Missing scenario"}],
        "existing",
        agent_name="Reflection",
    )


def test_resume_connection_error_does_not_start_generation():
    ui = MagicMock()
    ui.checkbox.return_value = True
    ui.button.return_value = True
    ui.text_input.return_value = "existing"
    client = MagicMock()
    client.get_dataset.side_effect = RuntimeError("Network unavailable")
    with (
        patch.object(page, "st", ui),
        patch.object(page.langfuse, "get_client", return_value=client),
        patch.object(page.agent_session, "select_agent", return_value="Reflection"),
        patch.object(page, "generate_dialogues") as generate,
    ):
        page.main()
    generate.assert_not_called()
    ui.error.assert_called_once()
