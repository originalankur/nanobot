"""Tests for DSPy LM configuration."""

import pytest

from nanobot.dspy_modules.lm_config import (
    NanobotLMAdapter,
    configure_dspy_lm,
)


class TestNanobotLMAdapter:
    """Test the NanobotLMAdapter."""

    def test_init_without_config(self):
        """Adapter should work without config."""
        adapter = NanobotLMAdapter()
        assert adapter.config is None
        assert adapter.lm is None

    def test_init_with_config(self):
        """Adapter should accept config object."""
        from nanobot.config.schema import Config

        config = Config()
        adapter = NanobotLMAdapter(config)
        assert adapter.config is config

    def test_resolve_model_standard(self):
        """Should resolve standard provider models."""
        adapter = NanobotLMAdapter()

        # Anthropic models don't need prefix
        result = adapter._resolve_model_for_dspy("claude-sonnet-4-5", "anthropic")
        assert "claude" in result

        # DeepSeek needs prefix
        result = adapter._resolve_model_for_dspy("deepseek-chat", None)
        assert "deepseek" in result

    def test_resolve_model_gateway(self):
        """Should resolve gateway provider models."""
        adapter = NanobotLMAdapter()

        result = adapter._resolve_model_for_dspy("claude-3-opus", "openrouter")
        assert "openrouter" in result


class TestConfigureDspyLm:
    """Test the configure_dspy_lm convenience function."""

    def test_returns_lm(self):
        """Should return a dspy.LM instance."""
        import dspy

        lm = configure_dspy_lm(
            model="openai/gpt-4o-mini",
            api_key="test-key",
        )
        assert isinstance(lm, dspy.LM)

    def test_with_custom_params(self):
        """Should accept custom parameters."""
        lm = configure_dspy_lm(
            model="anthropic/claude-sonnet-4-5",
            api_key="test-key",
            temperature=0.5,
            max_tokens=2048,
        )
        assert lm is not None
