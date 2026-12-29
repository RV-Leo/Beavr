"""Pruebas para la gestión de sesión y presupuesto de contexto."""

from beavr.session import ChatSession


def test_session_keeps_system_prompt_and_trims_old_turns() -> None:
    session = ChatSession(
        system_prompt="Eres Beavr.",
        context_budget_tokens=300,
        max_response_tokens=44,
    )
    # input_budget_tokens = 256
    session.add_user_message("A" * 400)  # ~100 tokens
    session.add_assistant_message("B" * 400)  # ~100 tokens
    session.add_user_message("C" * 400)  # ~100 tokens -> supera 256

    messages = session.messages_for_request()
    assert messages[0]["role"] == "system"
    assert messages[-1]["content"] == "C" * 400
    assert len(session.history) < 3


def test_session_clear_resets_history() -> None:
    session = ChatSession(
        system_prompt="Eres Beavr.",
        context_budget_tokens=4096,
        max_response_tokens=512,
    )
    session.add_user_message("Hola")
    session.add_assistant_message("Hola, ¿en qué trabajamos?")
    assert len(session.history) == 2

    session.clear()
    assert session.history == []
    assert session.messages_for_request() == [{"role": "system", "content": "Eres Beavr."}]
