"""Tests for lazy provider exports from dspyagent.providers."""

from __future__ import annotations

import importlib
import sys


def test_importing_providers_package_is_lazy(monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, "dspyagent.providers", raising=False)
    monkeypatch.delitem(sys.modules, "dspyagent.providers.litellm_provider", raising=False)
    monkeypatch.delitem(sys.modules, "dspyagent.providers.openai_codex_provider", raising=False)
    monkeypatch.delitem(sys.modules, "dspyagent.providers.azure_openai_provider", raising=False)

    providers = importlib.import_module("dspyagent.providers")

    assert "dspyagent.providers.litellm_provider" not in sys.modules
    assert "dspyagent.providers.openai_codex_provider" not in sys.modules
    assert "dspyagent.providers.azure_openai_provider" not in sys.modules
    assert providers.__all__ == [
        "LLMProvider",
        "LLMResponse",
        "LiteLLMProvider",
        "OpenAICodexProvider",
        "AzureOpenAIProvider",
    ]


def test_explicit_provider_import_still_works(monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, "dspyagent.providers", raising=False)
    monkeypatch.delitem(sys.modules, "dspyagent.providers.litellm_provider", raising=False)

    namespace: dict[str, object] = {}
    exec("from dspyagent.providers import LiteLLMProvider", namespace)

    assert namespace["LiteLLMProvider"].__name__ == "LiteLLMProvider"
    assert "dspyagent.providers.litellm_provider" in sys.modules
