"""Interfaz de línea de comandos (CLI) para Beavr v1."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from beavr import __version__
from beavr.client import LlamaServerClient, LlamaServerError
from beavr.config import BeavrConfig, ConfigError, load_config
from beavr.session import ChatSession

HELP_TEXT = """Comandos disponibles:
  /help    Muestra esta ayuda
  /status  Muestra perfil activo, servidor y uso aproximado de contexto
  /clear   Reinicia la conversación actual
  /exit    Sale de Beavr (también /quit)"""


def build_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos CLI."""
    parser = argparse.ArgumentParser(
        prog="beavr",
        description="Beavr v1: chat local en terminal conectado a llama-server.",
    )
    parser.add_argument("--version", action="version", version=f"beavr {__version__}")
    parser.add_argument("--config", type=Path, default=None, help="Ruta al archivo TOML de configuración.")
    parser.add_argument("--profile", type=str, default=None, help="Perfil de GPU a usar (ej. rtx3050_6gb).")
    parser.add_argument("--url", type=str, default=None, help="URL base de llama-server.")
    parser.add_argument("--model", type=str, default=None, help="Identificador del modelo.")
    parser.add_argument("--no-stream", action="store_true", help="Desactiva la salida en streaming.")
    parser.add_argument("--think", action="store_true", help="Activa el modo thinking del modelo.")
    return parser


def format_status(config: BeavrConfig, session: ChatSession) -> str:
    """Devuelve un resumen legible del estado actual de la sesión."""
    used = session.estimated_used_tokens()
    budget = session.input_budget_tokens
    return (
        f"Perfil: {config.profile.name} "
        f"(entrada ~{used}/{budget} tokens, máx respuesta {config.profile.max_response_tokens})\n"
        f"Servidor: {config.server.base_url} | Modelo: {config.server.model}\n"
        f"Turnos en memoria: {len(session.history)}"
    )


def handle_slash_command(command: str, config: BeavrConfig, session: ChatSession) -> bool:
    """Ejecuta un comando slash. Devuelve False si el usuario pidió salir."""
    cmd = command.strip().lower()
    if cmd in {"/exit", "/quit"}:
        return False
    if cmd == "/help":
        print(HELP_TEXT)
    elif cmd == "/clear":
        session.clear()
        print("Conversación reiniciada.")
    elif cmd == "/status":
        print(format_status(config, session))
    else:
        print(f"Comando desconocido: {command}. Usa /help para ver opciones.")
    return True


def run_repl(config: BeavrConfig, *, stream: bool = True, enable_thinking: bool = False) -> int:
    """Inicia el ciclo interactivo de chat en terminal."""
    client = LlamaServerClient(
        base_url=config.server.base_url,
        timeout_seconds=config.server.timeout_seconds,
    )
    session = ChatSession(
        system_prompt=config.system_prompt,
        context_budget_tokens=config.profile.context_budget_tokens,
        max_response_tokens=config.profile.max_response_tokens,
    )

    print(f"Beavr v{__version__} · Perfil: {config.profile.name} · Modelo: {config.server.model}")
    ok, detail = client.health()
    if ok:
        print(f"Conectado a llama-server en {config.server.base_url}")
    else:
        print(f"[Aviso] llama-server no responde aún ({detail}).")
        print("Puedes iniciar llama-server en otra terminal y seguir escribiendo aquí.")
    print("Escribe /help para ver los comandos disponibles.\n")

    while True:
        try:
            user_input = input("tú > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nHasta luego.")
            return 0

        if not user_input:
            continue

        if user_input.startswith("/"):
            should_continue = handle_slash_command(user_input, config, session)
            if not should_continue:
                print("Hasta luego.")
                return 0
            continue

        session.add_user_message(user_input)
        print("beavr > ", end="", flush=True)

        try:
            if stream:
                chunks: list[str] = []
                for chunk in client.chat_stream(
                    session.messages_for_request(),
                    model=config.server.model,
                    max_tokens=config.profile.max_response_tokens,
                    temperature=config.profile.temperature,
                    enable_thinking=enable_thinking,
                ):
                    print(chunk, end="", flush=True)
                    chunks.append(chunk)
                print()
                reply = "".join(chunks)
                if not reply:
                    print("[Aviso] El modelo no generó texto visible (posiblemente agotó max_tokens).")
            else:
                reply = client.chat(
                    session.messages_for_request(),
                    model=config.server.model,
                    max_tokens=config.profile.max_response_tokens,
                    temperature=config.profile.temperature,
                    enable_thinking=enable_thinking,
                )
                if reply:
                    print(reply)
                else:
                    print("[Aviso] El modelo no generó texto visible (posiblemente agotó max_tokens).")
            session.add_assistant_message(reply)
        except LlamaServerError as exc:
            print(f"\n[Error] {exc}")
            # Revierte el último turno del usuario si el servidor falló.
            if session.history and session.history[-1]["role"] == "user":
                session.history.pop()
        except KeyboardInterrupt:
            print("\n[Interrumpido]")
            if session.history and session.history[-1]["role"] == "user":
                session.history.pop()


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada principal de la CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(
            config_path=args.config,
            profile_override=args.profile,
            url_override=args.url,
            model_override=args.model,
        )
    except ConfigError as exc:
        print(f"Error de configuración: {exc}", file=sys.stderr)
        return 2

    return run_repl(config, stream=not args.no_stream, enable_thinking=args.think)


if __name__ == "__main__":
    raise SystemExit(main())
