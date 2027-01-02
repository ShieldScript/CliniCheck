import random
import time

from .base import LLMClient, LLMError


class RetryingLLM(LLMClient):
    def __init__(self, inner: LLMClient, max_attempts: int = 4,
                 base_delay: float = 1.0, max_delay: float = 30.0,
                 sleep=None, on_retry=None):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.inner = inner
        self.name = inner.name
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.sleep = sleep if sleep is not None else time.sleep
        self.on_retry = on_retry

    def _delay(self, error: LLMError, attempt: int) -> float | None:
        """Seconds to wait before the next try, or None to give up."""
        if error.retry_after is not None:
            return error.retry_after if error.retry_after <= self.max_delay else None
        wait = min(self.max_delay, self.base_delay * 2 ** (attempt - 1))
        return wait * random.uniform(0.5, 1.0)

    def complete(self, prompt: str) -> str:
        for attempt in range(1, self.max_attempts + 1):
            try:
                return self.inner.complete(prompt)
            except LLMError as exc:
                if not exc.retryable or attempt == self.max_attempts:
                    raise
                delay = self._delay(exc, attempt)
                if delay is None:
                    raise
                if self.on_retry is not None:
                    self.on_retry(attempt, delay, exc)
                self.sleep(delay)