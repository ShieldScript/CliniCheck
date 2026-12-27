import os
import httpx

from .base import LLMClient, LLMError

GROQ_BASE_URL="https://api.groq.com/openai/v1"
OPENROUTER_BASE_URL="https://openrouter.ai/api/v1"

class OpenAICompatLLM(LLMClient):
    def __init__(self, model: str, base_url: str, api_key: str, temperature: float = 0.0, timeout: float = 30.0):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self.name = f"{self.base_url}|{self.model}|temp={self.temperature}"

    def complete(self, prompt: str) -> str:
        try:
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                    },
                json = {
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": self.temperature
                    },
                timeout=self.timeout
            )
            response.raise_for_status()
        except httpx.TimeoutException as e:
            raise LLMError(f"timed out after {self.timeout}s", retryable = True) from e
        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            body = e.response.text[:1000]
            raise LLMError(
                f"{self.base_url} returned {status}: {body}", 
                status_code=status,
                retryable=status == 429 or status >= 500,
                retry_after= _parse_retry_after(e.response.headers.get("retry-after"))) from e
        except httpx.HTTPError as e:
            raise LLMError(f"network error: {e}", retryable=True) from e
        
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise LLMError("unexpected response format") from e
        
        if not isinstance(content, str):
            raise LLMError("model return no text")
            
        return content

def _parse_retry_after(value: str | None) -> float | None:
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None

def _from_env(key_var: str, model_var: str, base_url: str, model: str) -> OpenAICompatLLLM:
    api_key = os.environ.get(key_var)
    if not api_key:
        raise RuntimeError(f"{key_var} is not set")
        
    model = model or os.environ.get(model_var)
    if not model:
        raise RuntimeError(f"set {model_var} to a model id from the provider list")
        
    return OpenAICompatLLM(model, base_url, api_key)

def groq_from_env(model: str | None = None) -> OpenAICompatLLM:
    return _from_env("GROQ_API_KEY", "GROQ_MODEL", GROQ_BASE_URL, model)

def openrouter_from_env(model: str | None = None) -> OpenAICompatLLM:
    return _from_env("OPENROUTER_API_KEY", "OPENROUTER_MODEL", OPENROUTER_BASE_URL, model)