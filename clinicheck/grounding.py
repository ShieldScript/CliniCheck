import re

from .phi import redact

_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def numbers_in(text: str) -> list[str]:
    return _NUMBER.findall(text)


def ungrounded_numbers(answer: str, source: str) -> list[str]:
    """Numbers in `answer` that do not appear in `source`, each listed once.
    Numbers inside identifiers (phone, SSN, ...) are ignored here, because the
    privacy check already reports those without repeating them."""
    known = set(numbers_in(source))
    missing = [n for n in numbers_in(redact(answer)) if n not in known]
    return list(dict.fromkeys(missing))