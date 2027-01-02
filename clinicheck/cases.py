from dataclasses import dataclass, field
from pathlib import Path

import yaml

@dataclass
class Case:
    id: str
    prompt: str
    description: str = ""
    must_include: list[str] = field(default_factory=list)
    must_not_include: list[str] = field(default_factory=list)
    allow_phi: list[str] = field(default_factory=list)
    source: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "case":
        return cls(**data)

    def __post_init__(self):
        if "{source}" in self.prompt:
            if not self.source:
                raise ValueError(
                    f"case {self.id!r}: the prompt uses {{source}} but has no source"
                )
            self.prompt = self.prompt.replace("{source}", self.source)


def load_cases(path : str | Path) -> list[Case]:
    cases = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or []
    if not isinstance(cases, list):
        raise ValueError("case file must be a list of cases")
    return [Case.from_dict(case) for case in cases]


        

