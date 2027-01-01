import random
import time

from .base import LLMClient, LLMError

class RetryingLLM(LLMClient):
    def __init__(
        self, llm: LLMClient, max_attempts: int=4, base_delay: float=1.0,
        max_delay: float=30.0, sleep=time.sleep):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.llm = llm
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.sleep = sleep

    def _delay(self, error: LLMError, attempts:int) -> float|None:
        """seconds to wait for the next try or None to give up"""
        if error.retry_after is not None:
            return error.retry_after if error.retry_after <= self.max_delay else None
        wait = min(self.max_delay, self.base_delay * 2 ** (attempts - 1))
        return wait * random.uniform(0.5, 1.0)

    def complete(self, prompt: str) -> str:
        for attempt in range(1, self.max_attempts+1):
            try:
                return self.llm.complete(prompt)
            except LLMError as e:
                if not e.retryable or attempt == self.max_attempts:
                    raise
                delay = self._delay(e, attempt)
                if delay is None:
                    raise
                self.sleep(delay)
     