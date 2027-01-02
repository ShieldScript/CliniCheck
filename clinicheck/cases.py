from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .grounding import numbers_in


def _check_rule(case_id: str, rule) -> None:
    """A must_include item is text, or {'any_of': [text, ...]}."""
    if isinstance(rule, str):
        return
    if isinstance(rule, dict) and set(rule) == {"any_of"}:
        options = rule["any_of"]
        if (isinstance(options, list) and options
                and all(isinstance(o, str) and o for o in options)):
            return
    raise ValueError(
        f"case {case_id!r}: each must_include item must be text or an "
        f"any_of list of text, got {rule!r}"
    )


def _rule_texts(rule) -> list[str]:
    return [rule] if isinstance(rule, str) else rule["any_of"]


@dataclass
class Case:
    id: str
    prompt: str
    description: str = ""
    must_include: list[str | dict] = field(default_factory=list)
    must_not_include: list[str] = field(default_factory=list)
    allow_phi: list[str] = field(default_factory=list)
    source: str = ""

    def __post_init__(self):
        for rule in self.must_include:
            _check_rule(self.id, rule)

        if self.source:
            known = set(numbers_in(self.source))
            for rule in self.must_include:
                for text in _rule_texts(rule):
                    for number in numbers_in(text):
                        if number not in known:
                            raise ValueError(
                                f"case {self.id!r}: must_include {text!r} contains "
                                f"{number}, which is not in the source, so a correct "
                                f"answer would fail the groundedness check"
                            )

        if "{source}" in self.prompt:
            if not self.source:
                raise ValueError(
                    f"case {self.id!r}: the prompt uses {{source}} but has no source"
                )
            self.prompt = self.prompt.replace("{source}", self.source)


def load_cases(path: str | Path) -> list[Case]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or []
    if not isinstance(data, list):
        raise ValueError(f"expected a list of cases in {path}, got {type(data)}")
    return [Case(**item) for item in data]