from clinicheck.grounding import ungrounded_numbers


def test_number_copied_from_source_is_grounded():
    assert ungrounded_numbers("Take 500 mg daily.", "Patient takes 500 mg daily.") == []


def test_invented_number_is_reported():
    assert ungrounded_numbers("Take 5000 mg daily.", "Patient takes 500 mg daily.") == ["5000"]


def test_number_inside_a_longer_number_is_not_grounded():
    assert ungrounded_numbers("500 mg", "1500 mg") == ["500"]


def test_decimals_are_whole_tokens():
    assert ungrounded_numbers("0.4 mg", "0.4 mg") == []
    assert ungrounded_numbers("4 mg", "0.4 mg") == ["4"]


def test_each_invented_number_is_listed_once_in_order():
    assert ungrounded_numbers("9 and 8 and 9", "none") == ["9", "8"]


def test_numbers_inside_identifiers_are_ignored():
    assert ungrounded_numbers("Call 403-555-0123", "Patient takes metformin") == []


def test_answer_without_numbers_is_grounded():
    assert ungrounded_numbers("Takes metformin.", "500 mg") == []