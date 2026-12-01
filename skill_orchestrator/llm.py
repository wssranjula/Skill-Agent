"""Chat-client selection driven by environment variables (see .env.example)."""

from __future__ import annotations

import os

from agent_framework import SupportsChatGetResponse


def create_chat_client(provider: str | None = None) -> SupportsChatGetResponse:
    provider = (provider or os.getenv("LLM_PROVIDER") or "openai").lower()
    required = {"openai": ["OPENAI_API_KEY"], "azure": ["AZURE_OPENAI_ENDPOINT"], "anthropic": ["ANTHROPIC_API_KEY"]}
    missing = [v for v in required.get(provider, []) if not os.getenv(v)]
    if missing:
        raise SystemExit(f"LLM_PROVIDER={provider} needs {', '.join(missing)}. Copy .env.example to .env and fill it in.")

    if provider == "openai":
        from agent_framework.openai import OpenAIChatClient

        # Reads OPENAI_API_KEY and OPENAI_CHAT_MODEL / OPENAI_MODEL.
        return OpenAIChatClient()

    if provider == "azure":
        from agent_framework.openai import OpenAIChatClient
        from azure.identity import AzureCliCredential

        # Reads AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_CHAT_MODEL / deployment name.
        # Uses AZURE_OPENAI_API_KEY if set, otherwise your `az login` credentials.
        if os.getenv("AZURE_OPENAI_API_KEY"):
            return OpenAIChatClient(azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"])
        return OpenAIChatClient(azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"], credential=AzureCliCredential())

    if provider == "anthropic":
        from agent_framework.anthropic import AnthropicClient

        # Reads ANTHROPIC_API_KEY and ANTHROPIC_CHAT_MODEL.
        return AnthropicClient()

    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use openai, azure or anthropic.")
