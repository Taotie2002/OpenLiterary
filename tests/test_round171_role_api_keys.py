"""Round 171: provider-neutral, role-scoped API key names and compatibility."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest
import yaml

from src.config import (
    API_KEY_ENV_ALIASES,
    Config,
    api_key_env_hint,
    is_unresolved_api_key,
)


REPO = Path(__file__).resolve().parents[1]

ROLE_KEYS = {
    "literal_translator": ("LITERAL_TRANSLATOR_API_KEY", "QWEN_API_KEY"),
    "primary": ("PRIMARY_API_KEY", "MINIMAX_API_KEY"),
    "secondary": ("SECONDARY_API_KEY", "DEEPSEEK_API_KEY"),
    "system_one": ("SYSTEM_ONE_API_KEY", "MOARK_API_KEY"),
}

ALL_ENV_NAMES = (
    "LITERAL_TRANSLATOR_API_KEY",
    "PRIMARY_API_KEY",
    "SECONDARY_API_KEY",
    "SYSTEM_ONE_API_KEY",
    "QWEN_API_KEY",
    "MINIMAX_API_KEY",
    "DEEPSEEK_API_KEY",
    "MOARK_API_KEY",
    "TYPESAFE_API_KEY",
)


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch):
    for name in ALL_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    Config._legacy_env_warned.clear()
    yield
    Config._legacy_env_warned.clear()


@pytest.mark.parametrize("role_pair", ROLE_KEYS.values(), ids=ROLE_KEYS.keys())
def test_canonical_dotenv_key_resolves(role_pair):
    canonical, _legacy = role_pair
    assert Config._expand_env_vars(
        "${" + canonical + "}", {canonical: "dotenv-" + canonical}
    ) == "dotenv-" + canonical


@pytest.mark.parametrize("role_pair", ROLE_KEYS.values(), ids=ROLE_KEYS.keys())
def test_legacy_dotenv_key_is_compatible(role_pair):
    canonical, legacy = role_pair
    assert Config._expand_env_vars(
        "${" + canonical + "}", {legacy: "legacy-key"}
    ) == "legacy-key"


def test_canonical_dotenv_wins_every_other_source(monkeypatch):
    monkeypatch.setenv("PRIMARY_API_KEY", "shell-canonical")
    monkeypatch.setenv("MINIMAX_API_KEY", "shell-legacy")
    assert Config._expand_env_vars(
        "${PRIMARY_API_KEY}",
        {"PRIMARY_API_KEY": "dotenv-canonical", "MINIMAX_API_KEY": "dotenv-legacy"},
    ) == "dotenv-canonical"


def test_canonical_shell_beats_legacy_dotenv(monkeypatch):
    monkeypatch.setenv("PRIMARY_API_KEY", "shell-canonical")
    assert Config._expand_env_vars(
        "${PRIMARY_API_KEY}", {"MINIMAX_API_KEY": "dotenv-legacy"}
    ) == "shell-canonical"


def test_legacy_dotenv_beats_legacy_shell(monkeypatch):
    monkeypatch.setenv("MINIMAX_API_KEY", "shell-legacy")
    assert Config._expand_env_vars(
        "${PRIMARY_API_KEY}", {"MINIMAX_API_KEY": "dotenv-legacy"}
    ) == "dotenv-legacy"


def test_system_one_legacy_order_prefers_moark_over_typesafe():
    assert Config._expand_env_vars(
        "${SYSTEM_ONE_API_KEY}",
        {"MOARK_API_KEY": "moark-key", "TYPESAFE_API_KEY": "typesafe-key"},
    ) == "moark-key"
    assert Config._expand_env_vars(
        "${SYSTEM_ONE_API_KEY}", {"TYPESAFE_API_KEY": "typesafe-key"}
    ) == "typesafe-key"


def test_legacy_warning_names_variables_but_never_value(caplog):
    Config._legacy_env_warned.clear()
    with caplog.at_level(logging.WARNING, logger="src.config"):
        resolved = Config._expand_env_vars(
            "${SECONDARY_API_KEY}", {"DEEPSEEK_API_KEY": "secret-value-123"}
        )
    assert resolved == "secret-value-123"
    assert "DEEPSEEK_API_KEY" in caplog.text
    assert "SECONDARY_API_KEY" in caplog.text
    assert "secret-value-123" not in caplog.text


@pytest.mark.parametrize(
    "value",
    ["", "   ", "${PRIMARY_API_KEY}", "${SYSTEM_ONE_API_KEY}"],
)
def test_unresolved_api_key_detection(value):
    assert is_unresolved_api_key(value) is True


def test_api_key_hint_lists_compatibility_aliases():
    assert "PRIMARY_API_KEY" in api_key_env_hint("primary")
    assert "MINIMAX_API_KEY" in api_key_env_hint("primary")
    assert "SYSTEM_ONE_API_KEY" in api_key_env_hint("system_one")
    assert "MOARK_API_KEY" in api_key_env_hint("system_one")
    assert "TYPESAFE_API_KEY" in api_key_env_hint("system_one")


def test_unresolved_role_key_fails_before_client_creation():
    from src.utils.llm_adapter import _build_single_client

    with pytest.raises(RuntimeError, match="PRIMARY_API_KEY"):
        _build_single_client(
            {
                "backend": "openai_api",
                "api_base": "http://127.0.0.1:9/v1",
                "api_key": "${PRIMARY_API_KEY}",
            },
            role="primary",
        )


def test_multiple_roles_may_share_one_model_and_credential():
    from src.utils.llm_adapter import _build_single_client

    role_cfg = {
        "backend": "openai_api",
        "api_base": "http://127.0.0.1:9/v1",
        "api_key": "shared-key",
        "model_name": "shared-model",
    }
    clients = [
        _build_single_client(role_cfg, role=role)
        for role in ("literal_translator", "primary", "secondary")
    ]
    assert {client.api_key for client in clients} == {"shared-key"}
    assert {client.api_base for client in clients} == {"http://127.0.0.1:9/v1"}


def test_config_yaml_uses_only_canonical_role_placeholders():
    cfg = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8")) or {}
    models = cfg.get("models") or {}
    assert models["literal_translator"]["api_key"] == "${LITERAL_TRANSLATOR_API_KEY}"
    assert models["primary"]["api_key"] == "${PRIMARY_API_KEY}"
    assert models["secondary"]["api_key"] == "${SECONDARY_API_KEY}"
    assert (cfg.get("typesafe") or {}).get("api_key") == "${SYSTEM_ONE_API_KEY}"

    text = (REPO / "config.yaml").read_text(encoding="utf-8")
    for legacy in ("QWEN_API_KEY", "MINIMAX_API_KEY", "DEEPSEEK_API_KEY", "MOARK_API_KEY"):
        assert "${" + legacy + "}" not in text


def test_env_example_and_readme_document_role_keys_first():
    env_text = (REPO / ".env.example").read_text(encoding="utf-8")
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    for canonical, _legacy in ROLE_KEYS.values():
        assert env_text.count(canonical) >= 1
        assert canonical in readme
    for legacy in ("QWEN_API_KEY", "MINIMAX_API_KEY", "DEEPSEEK_API_KEY", "MOARK_API_KEY"):
        assert "\n" + legacy + "=" not in env_text


def test_alias_map_is_explicit_and_role_scoped():
    assert API_KEY_ENV_ALIASES == {
        "LITERAL_TRANSLATOR_API_KEY": ("QWEN_API_KEY",),
        "PRIMARY_API_KEY": ("MINIMAX_API_KEY",),
        "SECONDARY_API_KEY": ("DEEPSEEK_API_KEY",),
        "SYSTEM_ONE_API_KEY": ("MOARK_API_KEY", "TYPESAFE_API_KEY"),
    }
