from types import SimpleNamespace

from dspyagent.providers.custom_provider import CustomProvider


def test_custom_provider_parse_handles_empty_choices() -> None:
    provider = CustomProvider()
    response = SimpleNamespace(choices=[])

    result = provider._parse(response)

    assert result.finish_reason == "error"
    assert "empty choices" in result.content
