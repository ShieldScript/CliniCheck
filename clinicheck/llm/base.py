from abc import ABC, abstractmethod

class LLMClient(ABC):
    name  = "base"

    @abstractmethod
    def complete(self, prompt: str) -> str:
        """ send a prompt, and return the model's response """
        pass