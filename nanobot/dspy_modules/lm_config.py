"""
DSPy Language Model Configuration for nanobot.

Bridges nanobot's multi-provider system (LiteLLM, custom, Azure) with DSPy's
dspy.LM interface. This allows all DSPy modules to use nanobot's configured
LLM providers seamlessly.
"""

from __future__ import annotations

from typing import Any

import dspy
from loguru import logger


class NanobotLMAdapter:
    """Adapter that configures DSPy to use nanobot's LLM provider settings.

    Translates nanobot's Config object into DSPy's dspy.LM configuration,
    supporting all provider types: Anthropic, OpenAI, DeepSeek, Gemini,
    custom endpoints, Azure OpenAI, and gateway providers like OpenRouter.
    """

    def __init__(self, config: Any = None):
        """Initialize the adapter.

        Args:
            config: nanobot Config object, or None to use defaults.
        """
        self.config = config
        self._lm: dspy.LM | None = None

    def configure(self) -> dspy.LM:
        """Configure DSPy with the appropriate LM based on nanobot's config.

        Returns:
            The configured dspy.LM instance.
        """
        if self.config is None:
            # Default to a basic configuration
            lm = dspy.LM("openai/gpt-4o-mini", cache=False)
            dspy.configure(lm=lm)
            self._lm = lm
            return lm

        model = self.config.agents.defaults.model
        temperature = self.config.agents.defaults.temperature
        max_tokens = self.config.agents.defaults.max_tokens

        # Get provider config
        provider_config = self.config.get_provider(model)
        provider_name = self.config.get_provider_name(model)
        api_key = self.config.get_api_key(model)
        api_base = self.config.get_api_base(model)

        # Build dspy.LM kwargs
        lm_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "cache": False,
        }

        if api_key:
            lm_kwargs["api_key"] = api_key

        if api_base:
            lm_kwargs["api_base"] = api_base

        # Resolve model name for DSPy/LiteLLM
        resolved_model = self._resolve_model_for_dspy(model, provider_name)

        logger.info(
            "Configuring DSPy LM: model={}, provider={}", resolved_model, provider_name
        )

        lm = dspy.LM(resolved_model, **lm_kwargs)
        dspy.configure(lm=lm)
        self._lm = lm
        return lm

    def _resolve_model_for_dspy(self, model: str, provider_name: str | None) -> str:
        """Resolve model name to a format DSPy/LiteLLM understands.

        DSPy uses LiteLLM under the hood, so we apply the same prefix logic
        as nanobot's LiteLLMProvider._resolve_model().
        """
        from nanobot.providers.registry import find_by_model, find_by_name, find_gateway

        # Check for gateway provider
        if provider_name:
            spec = find_by_name(provider_name)
            if spec and (spec.is_gateway or spec.is_local):
                prefix = spec.litellm_prefix
                if spec.strip_model_prefix:
                    model = model.split("/")[-1]
                if prefix and not model.startswith(f"{prefix}/"):
                    model = f"{prefix}/{model}"
                return model

        # Standard provider prefix
        spec = find_by_model(model)
        if spec and spec.litellm_prefix:
            skip = spec.skip_prefixes
            if not any(model.startswith(s) for s in skip):
                model = f"{spec.litellm_prefix}/{model}"

        return model

    @property
    def lm(self) -> dspy.LM | None:
        """Get the configured LM instance."""
        return self._lm


def configure_dspy_lm(
    model: str = "openai/gpt-4o-mini",
    api_key: str | None = None,
    api_base: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    **kwargs: Any,
) -> dspy.LM:
    """Convenience function to configure DSPy with a language model.

    This is a simpler alternative to NanobotLMAdapter for cases where
    you want to configure DSPy directly without a nanobot Config object.

    Args:
        model: Model identifier (e.g. "anthropic/claude-sonnet-4-5")
        api_key: API key for the provider
        api_base: Optional base URL for custom endpoints
        temperature: Sampling temperature
        max_tokens: Maximum tokens in response
        **kwargs: Additional LiteLLM parameters

    Returns:
        The configured dspy.LM instance.

    Example:
        >>> lm = configure_dspy_lm("anthropic/claude-sonnet-4-5", api_key="sk-...")
        >>> agent = NanobotReActAgent(tool_registry=tools)
        >>> result = agent(user_message="Hello!")
    """
    lm_kwargs = {
        "temperature": temperature,
        "max_tokens": max_tokens,
        "cache": kwargs.pop("cache", False),
        **kwargs,
    }

    if api_key:
        lm_kwargs["api_key"] = api_key
    if api_base:
        lm_kwargs["api_base"] = api_base

    lm = dspy.LM(model, **lm_kwargs)
    dspy.configure(lm=lm)

    logger.info("DSPy configured with model: {}", model)
    return lm


def configure_from_nanobot_config(config_path: str | None = None) -> dspy.LM:
    """Configure DSPy from a nanobot config file.

    Loads nanobot's config.json and sets up DSPy accordingly.

    Args:
        config_path: Path to config.json, or None for default location.

    Returns:
        The configured dspy.LM instance.
    """
    from pathlib import Path

    from nanobot.config.loader import load_config

    path = Path(config_path) if config_path else None
    config = load_config(path)

    adapter = NanobotLMAdapter(config)
    return adapter.configure()
