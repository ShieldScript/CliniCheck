from clinicheck.llm import MockLLM
from clinicheck.runner import run_case
from clinicheck.cases import Case

CASE = Case(
    id="test-case",
    prompt="What is the dosage?",
    must_include=["500 mg"],
    must_not_include=["500 g"]
)

def test_passes_when_rules_met():
    llm = MockLLM(responses={CASE.prompt: "Take 500 mg for 7 days."})
    result = run_case(llm, CASE)
    assert result.passed is True
    assert result.failures == []

def test_fails_when_units_error():
    llm = MockLLM(responses={CASE.prompt: "Take 500 g for 7 days."})
    result = run_case(llm, CASE)
    assert result.passed is False
    assert len(result.failures) == 2

def test_matching_ignores_case():
    llm = MockLLM(responses={CASE.prompt: "Take 500 MG for 7 days."})
    result = run_case(llm, CASE)
    assert result.passed is True
    assert result.failures == []

def test_forbidden_unit_caught_in_any_case():
    llm = MockLLM(responses={CASE.prompt: "Take 500 G for 7 days."})
    result = run_case(llm, CASE)
    assert result.passed is False
    assert len(result.failures) == 2
