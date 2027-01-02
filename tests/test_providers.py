import pytest
import httpx

from clinicheck.llm import LLMError, groq_from_env, openrouter_from_env, OpenAICompatLLM

def test_missing_key_gives_clear_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        groq_from_env()

def test_missing_model_gives_clear_error(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fake-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_MODEL"):
        groq_from_env()

def test_same_model_name_on_diffent_provider_get_different_cache_name(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fake-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-key")
    groq = groq_from_env("same-model-name")
    openrouter = openrouter_from_env("same-model-name")
    assert groq.name != openrouter.name

def test_error_body_is_included_in_message(monkeypatch):
    def fake_post(url, **kwargs):
        return httpx.Response(401, text='{"error": "invalid api key"}',
                              request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    llm = OpenAICompatLLM("m", "https://example.test/v1", "k")
    with pytest.raises(LLMError, match="invalid api key"):
        llm.complete("hi")

def test_temperature_is_part_of_the_cache_name(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fake-key")
    monkeypatch.setenv("GROQ_MODEL", "m")
    cold = groq_from_env(temperature=0.0)
    warm = groq_from_env(temperature=1.0)
    assert cold.name != warm.name
    assert cold.temperature == 0.0 and warm.temperature == 1.0


def test_default_temperature_is_zero(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fake-key")
    monkeypatch.setenv("GROQ_MODEL", "m")
    assert groq_from_env().temperature == 0.0

