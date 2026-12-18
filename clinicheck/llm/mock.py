from .base import LLMClient

class MockLLM(LLMClient):

    def __init__(self, responses: str = None, default = "This is a mock response", name:str="mock"):
        self.responses = responses or {}
        self.default = default
        self.name = name
        self.call_count = 0

    def complete(self, prompt: str) -> str:
        self.call_count += 1
        return self.responses.get(prompt, self.default)
    