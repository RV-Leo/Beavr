"""Configuración y perfiles de hardware para Beavr."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tomllib

DEFAULT_SYSTEM_PROMPT = (
    "Eres Beavr, un mentor local de ingeniería de software e IA. "
    "Tu objetivo no es solo resolver tareas, sino ayudar al usuario a entender "
    "el problema, cuestionar sus supuestos con respeto y construir soluciones "
    "paso a paso. Sé claro, conciso y honesto cuando no estés seguro de algo."
)


class ConfigError(ValueError):
    """Error al cargar o validar la configuración de Beavr."""


@dataclass(frozen=True)
class ProfileConfig:
    """Límites de contexto y generación asociados a un perfil de GPU."""

    name: str
    context_budget_tokens: int
    max_response_tokens: int
    temperature: float = 0.3


@dataclass(frozen=True)
class ServerConfig:
    """Parámetros de conexión al servidor llama-server."""

    base_url: str = "http://127.0.0.1:8080"
    model: str = "qwen3.5-4b"
    timeout_seconds: int = 120


@dataclass(frozen=True)
class BeavrConfig:
    """Configuración completa de ejecución para Beavr."""

    server: ServerConfig
    profile: ProfileConfig
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    available_profiles: dict[str, ProfileConfig] = field(default_factory=dict)


DEFAULT_PROFILES: dict[str, ProfileConfig] = {
    "rtx3050_6gb": ProfileConfig(
        name="rtx3050_6gb",
        context_budget_tokens=6144,
        max_response_tokens=1024,
        temperature=0.3,
    ),
    "rtx5060ti_16gb": ProfileConfig(
        name="rtx5060ti_16gb",
        context_budget_tokens=24576,
        max_response_tokens=2048,
        temperature=0.3,
    ),
}


def load_config(
    config_path: Path | None = None,
    profile_override: str | None = None,
    url_override: str | None = None,
    model_override: str | None = None,
) -> BeavrConfig:
    """Carga la configuración desde TOML (si existe) y aplica overrides de CLI."""
    raw: dict = {}
    resolved_path = config_path if config_path is not None else Path("beavr.toml")

    if config_path is not None and not resolved_path.is_file():
        raise ConfigError(f"No se encontró el archivo de configuración: {resolved_path}")

    if resolved_path.is_file():
        try:
            with resolved_path.open("rb") as fh:
                raw = tomllib.load(fh)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"Error de sintaxis en {resolved_path}: {exc}") from exc

    server_raw = raw.get("server", {})
    server = ServerConfig(
        base_url=str(url_override or server_raw.get("base_url", "http://127.0.0.1:8080")).rstrip("/"),
        model=str(model_override or server_raw.get("model", "qwen3.5-4b")),
        timeout_seconds=int(server_raw.get("timeout_seconds", 120)),
    )

    profiles = dict(DEFAULT_PROFILES)
    for name, p_data in raw.get("profiles", {}).items():
        profiles[name] = ProfileConfig(
            name=name,
            context_budget_tokens=int(p_data["context_budget_tokens"]),
            max_response_tokens=int(p_data["max_response_tokens"]),
            temperature=float(p_data.get("temperature", 0.3)),
        )

    active_name = profile_override or str(raw.get("active_profile", "rtx3050_6gb"))
    if active_name not in profiles:
        valid = ", ".join(sorted(profiles))
        raise ConfigError(f"Perfil '{active_name}' no existe. Perfiles disponibles: {valid}")

    mentor_raw = raw.get("mentor", {})
    system_prompt = str(mentor_raw.get("system_prompt", DEFAULT_SYSTEM_PROMPT))

    return BeavrConfig(
        server=server,
        profile=profiles[active_name],
        system_prompt=system_prompt,
        available_profiles=profiles,
    )
