import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Finding:
    kind: str
    text: str
    start: int
    end: int


KIND_LABELS = {
    "ssn": "social security number",
    "sin": "social insurance number",
    "phone": "phone number",
    "email": "email address",
}

_SSN = re.compile(r"""
    (?<!\d)            # not preceded by a digit
    \d{3}-\d{2}-\d{4}  # 123-45-6789
    (?!\d)             # not followed by a digit
""", re.VERBOSE)

_SIN = re.compile(r"""
    (?<!\d)            # not preceded by a digit
    \d{3}[- ]\d{3}[- ]\d{3}   # 123-456-789 or 123 456 789
    (?!\d)             # not followed by a digit
""", re.VERBOSE)

_PHONE = re.compile(r"""
    (?<!\d)            # not preceded by a digit
    (?:\+?1[ .-]?)?    # optional country code
    \(?\d{3}\)?        # area code, maybe in parentheses
    [ .-]?\d{3}        # exchange
    [ .-]?\d{4}        # line number
    (?!\d)             # not followed by a digit
""", re.VERBOSE)

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")

_PATTERNS = {"ssn": _SSN, "sin": _SIN, "phone": _PHONE, "email": _EMAIL}


def scan(text: str) -> list[Finding]:
    """Find identifier-shaped text. Positions are character offsets in `text`."""
    findings = []
    for kind, pattern in _PATTERNS.items():
        for match in pattern.finditer(text):
            findings.append(Finding(kind, match.group(), match.start(), match.end()))
    return sorted(findings, key=lambda f: f.start)


def redact(text: str) -> str:
    """Replace every finding with its kind, e.g. 'Call [phone] now'."""
    out = text
    limit = len(text)
    # Work from the end so earlier positions stay valid after each edit.
    for f in sorted(scan(text), key=lambda f: f.start, reverse=True):
        if f.end > limit:
            continue            # overlaps something already replaced
        out = out[:f.start] + f"[{f.kind}]" + out[f.end:]
        limit = f.start
    return out