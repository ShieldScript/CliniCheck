import pytest

from clinicheck.llm import MockLLM, LLMClient, LLMError
from clinicheck.runner import run_case, Status, run_suite
from clinicheck.cases import Case

CASE = Case(
    id="test-case",
    prompt="What is the dosage?",
    must_include=["500 mg"],
    must_not_include=["500 g"]
)

class BrokenLLM(LLMClient):
    name = "broken"

    def complete(self, prompt: str) -> str:
        raise LLMError("boom")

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

def test_llm_error_become_error_result():
    result = run_case(BrokenLLM(), CASE)
    assert result.error == "boom"
    assert result.passed is False
    assert result.failures == []

def test_unexpected_bug_is_not_swallow():
    class BuggyLLM(LLMClient):
        name = "buggy"
        def complete(self, prompt: str) -> str:
            raise ValueError("buggy")

    with pytest.raises(ValueError):
        run_case(BuggyLLM(), CASE)

def test_status_error_when_only_error():
    suite = run_suite(BrokenLLM(), [CASE])
    assert suite.status is Status.ERROR
    assert suite.errored == 1 and suite.failed == 0 and suite.passed == 0
    assert not suite.all_passed

def test_failure_outranks_error():
    suite = run_suite(MockLLM(default="x"), [CASE])
    suite.results.append(run_case(BrokenLLM(), CASE))
    assert suite.status is Status.FAILED
    assert suite.errored == 1

def test_lookalike_space_through_run_case():
    case = Case(id="t", prompt="p", must_include=["500 mg"])
    llm = MockLLM({"p": "amoxicillin 500\u202fmg daily"})
    assert run_case(llm, case).passed

