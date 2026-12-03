import asyncio

import streamlit as st


def main() -> None:
    """Run the selected application page."""
    # MCP-соединения используют один цикл событий при повторных запусках страницы.
    if "event_loop" not in st.session_state:
        st.session_state.event_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(st.session_state.event_loop)

    page = st.navigation(
        [
            st.Page("ui/pages/chat.py", title="Чат", default=True),
            st.Page("ui/pages/dialogue_generation.py", title="Генерация диалогов"),
            st.Page("ui/pages/dialogue_evaluation.py", title="Оценка качества"),
        ]
    )
    page.run()


if __name__ == "__main__":
    main()
