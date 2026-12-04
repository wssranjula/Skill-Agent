"""Chat-client selection driven by environment variables (see .env.example).

Every setting is read here and passed to the client explicitly, so this file is the
single place that shows which endpoint, model and key each provider uses.

    openai     OPENAI_API_KEY, OPENAI_CHAT_MODEL (default gpt-4o-mini), OPENAI_BASE_URL (default https://api.openai.com/v1)
    azure      AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_CHAT_MODEL, AZURE_OPENAI_API_KEY (else `az login`)
    anthropic  ANTHROPIC_API_KEY, ANTHROPIC_CHAT_MODEL, ANTHROPIC_BASE_URL (default https://api.anthropic.com)
"""

from __future__ import annotations

import logging
import os

from agent_framework import SupportsChatGetResponse

logger = logging.getLogger(__name__)

# Always passed explicitly: if base_url is None the SDKs read OPENAI_BASE_URL / ANTHROPIC_BASE_URL
# themselves, and an empty value in .env (e.g. `OPENAI_BASE_URL=`) would become an empty URL.
OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
ANTHROPIC_DEFAULT_BASE_URL = "https://api.anthropic.com"
OPENAI_DEFAULT_MODEL = "gpt-4o-mini"


def _env(*names: str) -> str | None:
    """First non-empty value among ``names`` (empty strings from .env count as unset)."""
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return None


def create_chat_client(provider: str | None = None) -> SupportsChatGetResponse:
    provider = (provider or _env("LLM_PROVIDER") or "openai").lower()
    required = {
        "openai": ["OPENAI_API_KEY"],
        "azure": ["AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_CHAT_MODEL"],
        "anthropic": ["ANTHROPIC_API_KEY", "ANTHROPIC_CHAT_MODEL"],
    }
    missing = [v for v in required.get(provider, []) if not _env(v)]
    if missing:
        raise SystemExit(f"LLM_PROVIDER={provider} needs {', '.join(missing)}. Copy .env.example to .env and fill it in.")

    if provider == "openai":
        from agent_framework.openai import OpenAIChatClient

        model = _env("OPENAI_CHAT_MODEL") or OPENAI_DEFAULT_MODEL
        base_url = _env("OPENAI_BASE_URL") or OPENAI_DEFAULT_BASE_URL
        api_key = _env("OPENAI_API_KEY")
        _log(provider, model, base_url)
        return OpenAIChatClient(
            model,
            api_key=api_key,
            base_url=base_url,
            # Sent alongside `Authorization: Bearer <key>` for API gateways that expect an API-Key header.
            default_headers={"API-Key": api_key},
        )

    if provider == "azure":
        from agent_framework.openai import OpenAIChatClient

        model, endpoint, api_key = _env("AZURE_OPENAI_CHAT_MODEL"), _env("AZURE_OPENAI_ENDPOINT"), _env("AZURE_OPENAI_API_KEY")
        _log(provider, model, endpoint)
        if api_key:
            return OpenAIChatClient(model, api_key=api_key, azure_endpoint=endpoint)
        from azure.identity import AzureCliCredential  # pip install azure-identity

        return OpenAIChatClient(model, azure_endpoint=endpoint, credential=AzureCliCredential())

    if provider == "anthropic":
        from agent_framework.anthropic import AnthropicClient

        model, base_url = _env("ANTHROPIC_CHAT_MODEL"), _env("ANTHROPIC_BASE_URL") or ANTHROPIC_DEFAULT_BASE_URL
        _log(provider, model, base_url)
        return AnthropicClient(api_key=_env("ANTHROPIC_API_KEY"), model=model, base_url=base_url)

    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use openai, azure or anthropic.")


def _log(provider: str, model: str | None, url: str | None) -> None:
    logger.info("LLM client: provider=%s model=%s url=%s", provider, model, url)
