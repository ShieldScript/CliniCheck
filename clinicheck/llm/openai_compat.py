import os

import httpx

from .base import LLMClient, LLMError

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _parse_retry_after(value: str | None) -> float | None:
    """Servers may say how many seconds to wait. Ignore anything else."""
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


class OpenAICompatLLM(LLMClient):
    def __init__(self, model: str, base_url: str, api_key: str,
                 temperature: float = 0.0, timeout: float = 30.0):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = float(temperature)
        self.timeout = timeout
        self.name = f"{self.base_url}|{self.model}|temp={self.temperature}"

    def complete(self, prompt: str) -> str:
        if not isinstance(prompt, str):
            raise TypeError(f"prompt must be text, got {type(prompt).__name__}")
        try:
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": self.temperature,
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise LLMError(f"timed out after {self.timeout}s",
                           retryable=True) from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            body = exc.response.text[:300]
            raise LLMError(
                f"{self.base_url} returned {status}: {body}",
                status_code=status,
                retryable=status == 429 or status >= 500,
                retry_after=_parse_retry_after(exc.response.headers.get("retry-after")),
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"network error: {exc}", retryable=True) from exc

        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("unexpected response format") from exc
        if not isinstance(content, str):
            raise LLMError("model returned no text")
        return content


def _from_env(key_var: str, model_var: str, base_url: str,
              model: str | None, temperature: float) -> OpenAICompatLLM:
    api_key = os.environ.get(key_var)
    if not api_key:
        raise RuntimeError(f"{key_var} is not set (add it as a Codespaces secret)")
    model = model or os.environ.get(model_var)
    if not model:
        raise RuntimeError(f"Set {model_var} to a model id from the provider's list")
    return OpenAICompatLLM(model, base_url, api_key, temperature=temperature)


def groq_from_env(model: str | None = None,
                  temperature: float = 0.0) -> OpenAICompatLLM:
    return _from_env("GROQ_API_KEY", "GROQ_MODEL", GROQ_BASE_URL,
                     model, temperature)


def openrouter_from_env(model: str | None = None,
                        temperature: float = 0.0) -> OpenAICompatLLM:
    return _from_env("OPENROUTER_API_KEY", "OPENROUTER_MODEL",
                     OPENROUTER_BASE_URL, model, temperature)