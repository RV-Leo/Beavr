"""Pruebas para el cliente HTTP de llama-server."""

from io import BytesIO
import json
import urllib.error
import urllib.request

import pytest

from beavr.client import LlamaServerClient, LlamaServerError


class _FakeResponse:
    def __init__(self, lines: list[bytes], status: int = 200) -> None:
        self._lines = lines
        self.status = status
        self._buf = BytesIO(b"".join(lines))

    def read(self) -> bytes:
        return self._buf.read()

    def __iter__(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def test_health_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=5: _FakeResponse([b'{"status":"ok"}'], status=200),
    )
    client = LlamaServerClient("http://127.0.0.1:8080")
    ok, detail = client.health()
    assert ok is True
    assert "ok" in detail


def test_chat_non_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    body = json.dumps({"choices": [{"message": {"content": "Hola desde Beavr"}}]}).encode("utf-8")
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=120: _FakeResponse([body], status=200),
    )
    client = LlamaServerClient("http://127.0.0.1:8080")
    reply = client.chat(
        [{"role": "user", "content": "Hola"}],
        model="qwen3.5-4b",
        max_tokens=128,
    )
    assert reply == "Hola desde Beavr"


def test_chat_stream_parses_sse(monkeypatch: pytest.MonkeyPatch) -> None:
    sse_lines = [
        b'data: {"choices":[{"delta":{"content":"Hola "}}]}\n',
        b"\n",
        b'data: {"choices":[{"delta":{"content":"mundo"}}]}\n',
        b"data: [DONE]\n",
    ]
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=120: _FakeResponse(sse_lines, status=200),
    )
    client = LlamaServerClient("http://127.0.0.1:8080")
    chunks = list(
        client.chat_stream(
            [{"role": "user", "content": "Hola"}],
            model="qwen3.5-4b",
            max_tokens=128,
        )
    )
    assert "".join(chunks) == "Hola mundo"


def test_chat_connection_error_raises_llama_server_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(req, timeout=120):
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", _fail)
    client = LlamaServerClient("http://127.0.0.1:8080")
    with pytest.raises(LlamaServerError, match="No se pudo conectar"):
        client.chat(
            [{"role": "user", "content": "Hola"}],
            model="qwen3.5-4b",
            max_tokens=128,
        )
