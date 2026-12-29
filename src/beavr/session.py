"""Gestión de sesión de chat y presupuesto de contexto."""

from __future__ import annotations

from dataclasses import dataclass, field


def estimate_tokens(text: str) -> int:
    """Estimación rápida de tokens (~4 caracteres por token)."""
    return max(1, (len(text) + 3) // 4)


@dataclass
class ChatSession:
    """Mantiene el historial de mensajes respetando el presupuesto de contexto."""

    system_prompt: str
    context_budget_tokens: int
    max_response_tokens: int
    history: list[dict[str, str]] = field(default_factory=list)

    @property
    def input_budget_tokens(self) -> int:
        """Tokens máximos disponibles para el prompt de entrada."""
        return max(256, self.context_budget_tokens - self.max_response_tokens)

    def add_user_message(self, content: str) -> None:
        self.history.append({"role": "user", "content": content})
        self._trim_to_budget()

    def add_assistant_message(self, content: str) -> None:
        self.history.append({"role": "assistant", "content": content})
        self._trim_to_budget()

    def clear(self) -> None:
        """Limpia el historial manteniendo el system prompt."""
        self.history.clear()

    def messages_for_request(self) -> list[dict[str, str]]:
        """Devuelve la lista completa de mensajes lista para enviar al modelo."""
        return [{"role": "system", "content": self.system_prompt}, *self.history]

    def estimated_used_tokens(self) -> int:
        """Calcula los tokens aproximados usados actualmente."""
        return sum(estimate_tokens(m["content"]) + 4 for m in self.messages_for_request())

    def _trim_to_budget(self) -> None:
        # Conserva siempre el mensaje más reciente y el system prompt.
        while len(self.history) > 1 and self.estimated_used_tokens() > self.input_budget_tokens:
            self.history.pop(0)
