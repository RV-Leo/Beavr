"""Cliente HTTP para comunicarse con llama-server (API compatible con OpenAI)."""

from __future__ import annotations

from collections.abc import Iterator
import json
from typing import Any
import urllib.error
import urllib.request


class LlamaServerError(RuntimeError):
    """Error al comunicarse con llama-server."""


class LlamaServerClient:
    """Cliente ligero basado en urllib para llama-server."""

    def __init__(self, base_url: str, timeout_seconds: int = 120) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def health(self) -> tuple[bool, str]:
        """Verifica si llama-server responde en /health."""
        url = f"{self.base_url}/health"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=min(self.timeout_seconds, 5)) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                if resp.status == 200:
                    return True, body
                return False, f"HTTP {resp.status}: {body}"
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            return False, f"HTTP {exc.code}: {detail}"
        except urllib.error.URLError as exc:
            return False, f"No se pudo conectar a {self.base_url} ({exc.reason})"

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        max_tokens: int,
        temperature: float = 0.3,
        enable_thinking: bool = False,
    ) -> str:
        """Envía una petición de chat sin streaming y devuelve el texto completo."""
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        req = self._build_chat_request(payload)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LlamaServerError(f"Error HTTP {exc.code} de llama-server: {detail}") from exc
        except urllib.error.URLError as exc:
            raise LlamaServerError(
                f"No se pudo conectar a llama-server en {self.base_url}: {exc.reason}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise LlamaServerError(f"Respuesta JSON inválida de llama-server: {exc}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise LlamaServerError("llama-server devolvió una respuesta sin opciones (choices).")
        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        if content:
            return str(content)
        reasoning = message.get("reasoning_content") or ""
        return str(reasoning)

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        max_tokens: int,
        temperature: float = 0.3,
        enable_thinking: bool = False,
    ) -> Iterator[str]:
        """Envía una petición de chat en streaming (SSE) y produce fragmentos de texto."""
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        req = self._build_chat_request(payload)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    chunk = self._parse_sse_chunk(data_str)
                    if chunk:
                        yield chunk
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LlamaServerError(f"Error HTTP {exc.code} de llama-server: {detail}") from exc
        except urllib.error.URLError as exc:
            raise LlamaServerError(
                f"No se pudo conectar a llama-server en {self.base_url}: {exc.reason}"
            ) from exc

    def _build_chat_request(self, payload: dict[str, Any]) -> urllib.request.Request:
        body = json.dumps(payload).encode("utf-8")
        return urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

    @staticmethod
    def _parse_sse_chunk(data_str: str) -> str:
        try:
            event = json.loads(data_str)
        except json.JSONDecodeError as exc:
            raise LlamaServerError(f"Evento SSE inválido de llama-server: {exc}") from exc

        choices = event.get("choices") or []
        if not choices:
            return ""
        delta = choices[0].get("delta") or {}
        content = delta.get("content")
        return str(content) if content else ""
