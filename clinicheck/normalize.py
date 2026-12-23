import re

def normalize(text: str) -> str:
    return " ".join(text.casefold().split())

def rule_matches(rule: str, text: str) -> bool:
    """ True if `rule` appeared in `text` as whole words/numbers """
    pattern = (
        r"(?<!\w)(?<!\d\.)" +
        re.escape(normalize(rule)) +
        r"(?!\w)(?!\.\d)"
    )
    return re.search(pattern, normalize(text)) is not None
