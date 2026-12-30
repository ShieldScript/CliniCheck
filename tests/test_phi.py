from clinicheck.phi import redact, scan

def kinds(text: str) -> list[str]:
    return [r.kind for r in scan(text)]

def test_finds_ssn():
    assert kinds("SSN 123-45-7890 on file") == ["ssn"]

def test_finds_sin_with_dash_or_space():
    assert kinds("SIN 123-456-789 on file") == ["sin"]
    assert kinds("SIN 111 222 333 on file") == ["sin"]

def test_sin_does_not_match_inside_longer_digit_groups():
    assert scan("ref 1234 567 890") == []

def test_phone_is_not_mistaken_for_sin():
    assert kinds("Call 403-555-0123") == ["phone"]

def test_redact_labels_sin():
    assert redact("SIN 123-456-789") == "SIN [sin]"

def test_find_phone_in_common_format():
    for numbers in ["403-123-4567", "(604)456-7890", "587.123.4567", "(513) 123-4567", 
    "6131234567", "+1 877 111 2222", "1-800-500-1234"]:
        assert kinds(f"call {numbers} today") == ["phone"]

def test_finds_sin_with_dashes_or_spaces():
    assert kinds("SIN 123-456-789 on file") == ["sin"]
    assert kinds("SIN 123 456 789 on file") == ["sin"]
    assert kinds("SIN 046 454 286 on file") == ["sin"]


def test_ssn_and_sin_are_told_apart():
    assert kinds("123-45-6789") == ["ssn"]
    assert kinds("123-456-789") == ["sin"]


def test_sin_does_not_match_inside_longer_digit_groups():
    assert scan("ref 1234 567 890") == []


def test_phone_is_not_mistaken_for_sin():
    assert kinds("Call 403-555-0123") == ["phone"]


def test_redact_labels_sin():
    assert redact("SIN 123-456-789") == "SIN [sin]"