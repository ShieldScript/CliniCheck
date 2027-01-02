from clinicheck.cases import load_cases, Case

import pytest

def test_load_cases(suites_dir):
    cases = load_cases(suites_dir / "clinical" / "summarizer.yaml")
    assert len(cases) == 6
    assert cases[0].id == "summ-001"
    assert "500 mg" in cases[0].must_include
    assert "500 g" in cases[0].must_not_include

def test_throw_error_if_yaml_format_is_not_a_list(tmp_path, capsys):
    yaml = tmp_path / "tmp.yaml"
    yaml.write_text("id: 001\nprompt: test\n")
    with pytest.raises(ValueError):
       load_cases(yaml)


def test_source_placeholder_is_filled_in():
    case = Case(id="t", prompt="Summarize: {source}", source="Takes 500 mg.")
    assert case.prompt == "Summarize: Takes 500 mg."


def test_source_without_placeholder_leaves_prompt_alone():
    case = Case(id="t", prompt="Summarize it.", source="Takes 500 mg.")
    assert case.prompt == "Summarize it."


def test_placeholder_without_source_is_an_error():
    with pytest.raises(ValueError, match="source"):
        Case(id="t", prompt="Summarize: {source}")


def test_any_of_rule_is_accepted():
    case = Case(id="t", prompt="p",
                must_include=["500 mg", {"any_of": ["twice daily", "twice a day"]}])
    assert len(case.must_include) == 2


@pytest.mark.parametrize("bad", [
    {"any_of": []},
    {"any_of": "twice daily"},
    {"any_of": ["ok", ""]},
    {"anyof": ["twice daily"]},
    {"any_of": ["a"], "extra": 1},
    5,
])
def test_malformed_must_include_item_is_rejected(bad):
    with pytest.raises(ValueError, match="must_include"):
        Case(id="t", prompt="p", must_include=[bad])


def test_any_of_loads_from_yaml(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text(
        "- id: a\n"
        "  prompt: p\n"
        "  must_include:\n"
        "    - any_of: [\"twice daily\", \"twice a day\"]\n"
    )
    assert load_cases(path)[0].must_include == [{"any_of": ["twice daily", "twice a day"]}]


def test_any_of_option_with_number_missing_from_source_is_rejected():
    with pytest.raises(ValueError, match="not in the source"):
        Case(id="t", prompt="p", source="Take twice daily.",
             must_include=[{"any_of": ["twice daily", "2 times a day"]}])


def test_plain_rule_with_number_missing_from_source_is_rejected():
    with pytest.raises(ValueError, match="not in the source"):
        Case(id="t", prompt="p", source="Takes 500 mg.", must_include=["5000 mg"])


def test_rule_numbers_found_in_source_are_accepted():
    Case(id="t", prompt="p", source="Takes 2 tablets of 0.4 mg.",
         must_include=["2 tablets", {"any_of": ["0.4 mg"]}])


def test_no_source_means_no_number_restriction():
    Case(id="t", prompt="p", must_include=["2 times a day"])


def test_forbidden_numbers_are_not_restricted():
    Case(id="t", prompt="p", source="Takes 2 tablets.", must_not_include=["3 tablets"])