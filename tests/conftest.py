from pathlib import Path

import pytest

@pytest.fixture
def repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise RuntimeError("Could not find the repository root directory (no pyproject.toml)")

@pytest.fixture
def suites_dir(repo_root: Path) -> Path:
    return repo_root / "suites"

@pytest.fixture(autouse=True)
def hermetic_env(monkeypatch):
    for var in ("GROQ_API_KEY", "OPENROUTER_API_KEY", "GROQ_MODEL", "OPENROUTER_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("clinicheck.cli.load_dotenv", lambda: None)