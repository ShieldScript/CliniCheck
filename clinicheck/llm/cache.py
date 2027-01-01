import hashlib
import json

from pathlib import Path
from .base import LLMClient

class CachedLLM(LLMClient):
    def __init__(self, llm_client: LLMCLClient,  cache_dir: str | Path = Path(".clinicheck_cache")):
        self.llm_client = llm_client
        self.name = llm_client.name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_file_path(self, prompt: str) -> Path:
        key = f"{self.name}_{prompt}".encode("utf-8")
        hash_key = hashlib.sha256(key).hexdigest()
        return self.cache_dir / f"{hash_key}.json"

    def complete(self, prompt: str) -> str:
        cache_file_path = self._get_cache_file_path(prompt)
        if cache_file_path.exists():
                return json.loads(cache_file_path.read_text(encoding="utf-8"))["response"]

        response = self.llm_client.complete(prompt)
        cache_file_path.write_text(json.dumps({"response": response}), encoding="utf-8")

        return response
