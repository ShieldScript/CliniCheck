import pytest

from clinicheck.llm import LLMClient, LLMError, RetryingLLM

class FlakyLLM(LLMClient):
    name = "flaky"

    def __init__(self, errors: list[LLMError], answer="ok"):
        self.errors = errors
        self.answer = answer
        self.call_count = 0

    def complete(self, prompt: str) -> str:
        self.call_count += 1
        if self.errors:
            raise self.errors.pop(0)
        return self.answer

def busy(**kwargs):
    return LLMError("busy", status_code=429, retryable=True, **kwargs)

def test_retries_then_succeed():
    sleeps = []
    llm = FlakyLLM([busy(), busy()])
    retryingLLM = RetryingLLM(llm, sleep=sleeps.append)

    assert retryingLLM.complete("hi") == "ok"
    assert llm.call_count == 3
    assert len(sleeps)== 2

def test_non_retryable_error_is_not_retried():
    sleeps = []
    llm = FlakyLLM([LLMError("bad", status_code=401)])
    retryingLLM = RetryingLLM(llm, sleep=sleeps.append)

    with pytest.raises(LLMError):
       retryingLLM.complete("hi")

    assert llm.call_count == 1
    assert len(sleeps) == 0

def test_gives_up_after_max_attempts():
    sleeps=[]
    llm = FlakyLLM([busy() for _ in range(5)])
    with pytest.raises(LLMError):
        RetryingLLM(llm, max_attempts=3, sleep=sleeps.append).complete("hi")

    assert llm.call_count == 3
    assert len(sleeps) == 2
    
def test_honours_retry_after():
    sleeps=[]
    llm = FlakyLLM([busy(retry_after=2.0)])
    RetryingLLM(llm, max_attempts=3, sleep=sleeps.append).complete("hi")

    assert llm.call_count == 2
    assert sleeps == [2.0]

def test_no_retry_when_retry_after_is_too_long():
    sleeps=[]
    llm = FlakyLLM([busy(retry_after=3600)])
    with pytest.raises(LLMError):
        RetryingLLM(llm, sleep=sleeps.append).complete("hi")

    assert llm.call_count == 1
    assert len(sleeps) == 0

def test_delay_never_exceeds_max_delay():
    # base_delay is already far above the cap, so ANY backoff formula
    # has to be clamped for these waits to stay under 5 seconds.
    sleeps=[]
    llm = FlakyLLM([busy(), busy(), busy()])
    RetryingLLM(llm, max_attempts=4, base_delay=100.0, max_delay=5.0,
                sleep=sleeps.append).complete("hi")
    assert len(sleeps) == 3
    assert all(0 <= s <= 5.0 for s in sleeps)
 

def test_max_attempts_must_be_positive():
    with pytest.raises(ValueError):
        RetryingLLM(FlakyLLM([]), max_attempts=0)

def test_wrapper_keeps_the_inner_model_name():
    assert RetryingLLM(FlakyLLM([])).name == "flaky"


def test_on_retry_is_told_about_each_wait():
    inner = FlakyLLM([busy(), busy()])
    events = []
    llm = RetryingLLM(
        inner, sleep=lambda seconds: None,
        on_retry=lambda attempt, delay, exc: events.append((attempt, exc.status_code)),
    )
    llm.complete("hi")
    assert events == [(1, 429), (2, 429)]