from clinicheck.normalize import normalize, rule_matches

def test_normalize_ignore_cases_and_extra_spaces():
    assert normalize("Take     500 MG\n daily")  == "take 500 mg daily"

def test_rule_ignore_cases_and_extra_spaces():
    assert rule_matches("500 mg", "Take 500 MG daily")

def test_rule_does_not_match_inside_number():
    assert not rule_matches("500 mg", "Take 1500 mg daily")
    assert not rule_matches("2 tablets", "Take 12 tablets daily")

def test_rule_does_match_inside_decimal():
    assert not rule_matches("4 mg", "Take 0.4 mg daily")
    assert rule_matches("0.4 mg", "Take 0.4 mg twice a day")

def test_rule_match_at_end_of_sentence():
    assert rule_matches("500 mg", "Take 500 mg")

def test_rule_match_at_start_of_sentence():
    assert rule_matches("2 tablets", "2 tablets a day")

