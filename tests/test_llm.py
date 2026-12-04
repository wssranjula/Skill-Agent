"""create_chat_client passes endpoint, model and key from env to the SDK client explicitly."""

import pytest

from skill_orchestrator.llm import create_chat_client

ENV_VARS = [
    "LLM_PROVIDER", "OPENAI_API_KEY", "OPENAI_CHAT_MODEL", "OPENAI_MODEL", "OPENAI_BASE_URL",
    "ANTHROPIC_API_KEY", "ANTHROPIC_CHAT_MODEL", "ANTHROPIC_BASE_URL",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_openai_custom_base_url(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "my-model")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://gateway:4000/v1")
    client = create_chat_client("openai")
    assert str(client.client.base_url) == "http://gateway:4000/v1/"
    assert client.model == "my-model"


def test_openai_sends_api_key_header(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    # Authorization: Bearer is added by the SDK per request; API-Key is our extra default header.
    assert create_chat_client("openai").client.default_headers["API-Key"] == "sk-test"


@pytest.mark.parametrize("value", [None, ""])  # unset, or present-but-empty in .env
def test_openai_default_base_url(monkeypatch, value):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "my-model")
    if value is not None:
        monkeypatch.setenv("OPENAI_BASE_URL", value)
    assert str(create_chat_client("openai").client.base_url) == "https://api.openai.com/v1/"


def test_anthropic_custom_base_url(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_CHAT_MODEL", "claude-test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://gateway:5000")
    client = create_chat_client("anthropic")
    assert str(client.anthropic_client.base_url) == "http://gateway:5000"
    assert client.model == "claude-test"


@pytest.mark.parametrize("value", [None, ""])
def test_anthropic_default_base_url(monkeypatch, value):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_CHAT_MODEL", "claude-test")
    if value is not None:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", value)
    assert str(create_chat_client("anthropic").anthropic_client.base_url) == "https://api.anthropic.com"


def test_openai_default_model(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert create_chat_client("openai").model == "gpt-4o-mini"


def test_missing_settings_fail_fast(monkeypatch):
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        create_chat_client("openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    with pytest.raises(SystemExit, match="ANTHROPIC_CHAT_MODEL"):
        create_chat_client("anthropic")
