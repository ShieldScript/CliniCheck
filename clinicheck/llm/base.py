from abc import ABC, abstractmethod

class LLMClient(ABC):
    name  = "base"

    @abstractmethod
    def complete(self, prompt: str) -> str:
        """ send a prompt, and return the model's response """
        pass

class LLMError(Exception):
    """ A model call failed (network, timoeut, bad status, bad reply) """

    def __init__(
        self, message: str, status_code: int | None = None,
        retryable: bool = False, retry_after: float | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after = retry_after
