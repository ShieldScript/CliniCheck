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
