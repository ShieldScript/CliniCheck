import httpx
import pytest
import json

from clinicheck.llm import LLMClient, OpenAICompatLLM, LLMError

def make_llm() -> LLMClient:
    return OpenAICompatLLM("test-model", "https://example.api/v1", "fake-key")

def reply(status, **kwargs) -> httpx.Response:
    request = httpx.Request("POST", "https://example.api")
    return httpx.Response(status, request=request, **kwargs)


GOOD = {"choices": [{"message": {"content": "ready"}}]}


def test_success_returns_text(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, **kw: reply(200, json=GOOD))
    assert make_llm().complete("hi") == "ready"


def test_model_shape(monkeypatch):
    seen = {}
    
    def fake_post(url, **kwargs):
        seen["url"] = url
        seen.update(kwargs)
        return reply(200, json=GOOD)

    monkeypatch.setattr(httpx, "post", fake_post)
    make_llm().complete("hi")
    assert seen["url"] == "https://example.api/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer fake-key"
    assert seen["json"]["model"] == "test-model"
    assert seen["json"]["messages"] == [{"role": "user", "content": "hi"}]


def test_bad_status_includes_body(monkeypatch):
    monkeypatch.setattr(
        httpx, "post",
        lambda url, **kw: reply(401, text='{"error": "invalid api key"}'),
    )
    with pytest.raises(LLMError, match="invalid api key"):
        make_llm().complete("hi")


def test_timeout_becomes_llm_error(monkeypatch):
    def slow(url, **kw):
        raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(httpx, "post", slow)
    with pytest.raises(LLMError, match="timed out"):
        make_llm().complete("hi")


def test_odd_reply_shape_becomes_llm_error(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, **kw: reply(200, json={"oops": 1}))
    with pytest.raises(LLMError, match="unexpected"):
        make_llm().complete("hi")

def test_status_code_is_kept_on_the_error(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, **kw: reply(429, text="slow down"))
    with pytest.raises(LLMError) as e:
        make_llm().complete("hi")
    assert e.value.status_code == 429

def test_429_is_retryable_and_reads_retry_after(monkeypatch):
    monkeypatch.setattr(
        httpx, "post",
        lambda url, **kw: reply(429, text="slow down", headers={"retry-after": "3"}),
    )
    with pytest.raises(LLMError) as e:
        make_llm().complete("hi")
    assert e.value.retryable == True
    assert e.value.retry_after == 3.0


def test_401_is_not_retryable(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, **kw: reply(401, text="no"))
    with pytest.raises(LLMError) as e:
        make_llm().complete("hi")
    assert not e.value.retryable


def test_server_error_and_timeout_are_retryable(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, **kw: reply(503, text="down"))
    with pytest.raises(LLMError) as e:
        make_llm().complete("hi")
    assert e.value.retryable == True

    def slow(url, **kw):
        raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(httpx, "post", slow)
    with pytest.raises(LLMError) as e:
        make_llm().complete("hi")
    assert e.value.retryable == True

def test_request_body_is_valid_json_with_text_content(monkeypatch):
    seen = {}

    def fake_post(url, **kw):
        seen.update(kw)
        return reply(200, json=GOOD)

    monkeypatch.setattr(httpx, "post", fake_post)
    make_llm().complete("hi")
    body = json.loads(json.dumps(seen["json"]))
    assert body["messages"][0]["content"] == "hi"


def test_non_text_prompt_is_a_programming_error():
    with pytest.raises(TypeError, match="prompt must be text"):
        make_llm().complete(str)


def test_temperature_is_sent_in_the_request(monkeypatch):
    seen = {}

    def fake_post(url, **kw):
        seen.update(kw)
        return reply(200, json=GOOD)

    monkeypatch.setattr(httpx, "post", fake_post)
    OpenAICompatLLM("m", "https://example.test/v1", "k", temperature=0.7).complete("hi")
    assert seen["json"]["temperature"] == 0.7


def test_whole_number_temperature_gets_the_same_name_as_float():
    a = OpenAICompatLLM("m", "https://example.test/v1", "k", temperature=0)
    b = OpenAICompatLLM("m", "https://example.test/v1", "k", temperature=0.0)
    assert a.name == b.name
