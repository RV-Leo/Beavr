"""Pruebas para la configuración y perfiles de Beavr."""

from pathlib import Path
import pytest

from beavr.config import ConfigError, load_config


def test_default_config_uses_rtx3050_6gb() -> None:
    cfg = load_config(config_path=None)
    assert cfg.profile.name == "rtx3050_6gb"
    assert cfg.profile.context_budget_tokens == 6144
    assert cfg.server.base_url == "http://127.0.0.1:8080"


def test_profile_override_rtx5060ti_16gb() -> None:
    cfg = load_config(profile_override="rtx5060ti_16gb")
    assert cfg.profile.name == "rtx5060ti_16gb"
    assert cfg.profile.context_budget_tokens == 24576
    assert cfg.profile.max_response_tokens == 2048


def test_unknown_profile_raises_config_error() -> None:
    with pytest.raises(ConfigError, match="no existe"):
        load_config(profile_override="gpu_inexistente")


def test_load_custom_toml(tmp_path: Path) -> None:
    toml_file = tmp_path / "beavr.toml"
    toml_file.write_text(
        """
active_profile = "rtx5060ti_16gb"

[server]
base_url = "http://localhost:9090/"
model = "qwen2.5-coder-14b"
timeout_seconds = 60
""",
        encoding="utf-8",
    )
    cfg = load_config(config_path=toml_file)
    assert cfg.server.base_url == "http://localhost:9090"
    assert cfg.server.model == "qwen2.5-coder-14b"
    assert cfg.server.timeout_seconds == 60
    assert cfg.profile.name == "rtx5060ti_16gb"
