import pytest

from clinicheck.llm import MockLLM, LLMClient, LLMError
from clinicheck.runner import Result, combine_runs, run_case, Status, run_suite, run_suite_repeated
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


def make_result(passed=True, failures=None, error=None, response="ok"):
    return Result("t", passed, response, failures or [], error)


def test_run_case_records_one_run():
    good = run_case(MockLLM({CASE.prompt: "Take 500 mg for 7 days."}), CASE)
    bad = run_case(MockLLM({CASE.prompt: "Take 500 g."}), CASE)
    assert (good.runs, good.runs_passed) == (1, 1)
    assert (bad.runs, bad.runs_passed) == (1, 0)


def test_all_runs_passing_means_pass():
    combined = combine_runs([make_result(), make_result(), make_result()])
    assert combined.passed
    assert (combined.runs, combined.runs_passed) == (3, 3)
    assert combined.failures == []


def test_one_bad_run_fails_the_case_strictly():
    bad = make_result(passed=False, failures=["missing required text: 'x'"],
                      response="bad answer")
    combined = combine_runs([make_result(), bad, make_result()])
    assert not combined.passed
    assert combined.runs_passed == 2
    assert combined.failures == ["missing required text: 'x' (in 1 of 3 runs)"]
    assert combined.response == "bad answer"


def test_same_failure_in_every_run_is_reported_once_with_a_count():
    def bad():
        return make_result(passed=False, failures=["missing required text: 'x'"])

    combined = combine_runs([bad(), bad(), bad()])
    assert combined.failures == ["missing required text: 'x' (in 3 of 3 runs)"]


def test_single_run_keeps_messages_unchanged():
    only = make_result(passed=False, failures=["missing required text: 'x'"])
    combined = combine_runs([only])
    assert combined.failures == ["missing required text: 'x'"]
    assert combined.runs == 1


def test_errored_run_without_failures_is_an_error():
    err = make_result(passed=False, error="boom", response="")
    combined = combine_runs([make_result(), err])
    assert not combined.passed
    assert "1 of 2 runs could not be tested" in combined.error
    assert combined.failures == []


def test_failure_outranks_error_when_combining():
    bad = make_result(passed=False, failures=["f"])
    err = make_result(passed=False, error="boom", response="")
    combined = combine_runs([err, bad])
    assert combined.error is None
    assert combined.failures == ["f (in 1 of 2 runs)"]


def test_combining_needs_at_least_one_run():
    with pytest.raises(ValueError):
        combine_runs([])


def test_repeated_suite_is_strict_per_case():
    steady = Case(id="steady", prompt="p", must_include=["500 mg"])
    flaky = Case(id="flaky", prompt="q", must_include=["500 mg"])
    llms = [
        MockLLM({"p": "500 mg", "q": "500 mg"}),
        MockLLM({"p": "500 mg", "q": "500 g"}),
        MockLLM({"p": "500 mg", "q": "500 mg"}),
    ]
    suite = run_suite_repeated(llms, [steady, flaky])
    by_id = {r.case_id: r for r in suite.results}
    assert suite.total == 2
    assert by_id["steady"].passed and by_id["steady"].runs_passed == 3
    assert not by_id["flaky"].passed and by_id["flaky"].runs_passed == 2
    assert suite.status is Status.FAILED


def test_repeated_suite_needs_at_least_one_model():
    with pytest.raises(ValueError):
        run_suite_repeated([], [CASE])


def test_repeated_suite_with_no_cases_is_no_tests():
    assert run_suite_repeated([MockLLM()], []).status is Status.NO_TESTS

def test_invented_number_fails_when_source_is_given():
    case = Case(id="t", prompt="p", source="Takes metformin 500 mg daily.")
    result = run_case(MockLLM({"p": "Takes metformin 5000 mg daily."}), case)
    assert result.failures == ["number not found in the source note: 5000"]


def test_grounded_answer_passes():
    case = Case(id="t", prompt="p", source="Takes metformin 500 mg daily.")
    assert run_case(MockLLM({"p": "Metformin 500 mg daily."}), case).passed


def test_no_source_means_no_grounding_check():
    case = Case(id="t", prompt="p")
    assert run_case(MockLLM({"p": "Takes 9999 mg."}), case).passed

def test_invented_number_fails_when_source_is_given():
    case = Case(id="t", prompt="p", source="Takes metformin 500 mg daily.")
    result = run_case(MockLLM({"p": "Takes metformin 5000 mg daily."}), case)
    assert result.failures == ["answer contains 5000, which is not in the source note"]


def any_of_case():
    return Case(id="t", prompt="p",
                must_include=[{"any_of": ["twice daily", "twice a day"]}])


def test_any_of_passes_when_one_alternative_is_present():
    for answer in ("Take it twice daily.", "Take it twice a day."):
        assert run_case(MockLLM({"p": answer}), any_of_case()).passed


def test_any_of_fails_when_no_alternative_is_present():
    result = run_case(MockLLM({"p": "Take it once daily."}), any_of_case())
    assert result.failures == [
        "missing required text (any of): 'twice daily', 'twice a day'"
    ]


def test_any_of_still_matches_whole_numbers_only():
    case = Case(id="t", prompt="p", must_include=[{"any_of": ["500 mg"]}])
    assert not run_case(MockLLM({"p": "Take 1500 mg."}), case).passed


def test_plain_and_any_of_rules_are_both_checked():
    case = Case(id="t", prompt="p",
                must_include=["500 mg", {"any_of": ["twice daily", "twice a day"]}])
    result = run_case(MockLLM({"p": "Take it twice a day."}), case)
    assert result.failures == ["missing required text: '500 mg'"]

def test_suite_reports_progress_after_each_case():
    case = Case(id="t", prompt="p", must_include=["500 mg"])
    seen = []
    run_suite(MockLLM({"p": "500 mg"}), [case, case],
              on_case=lambda i, n, r: seen.append((i, n, r.passed)))
    assert seen == [(1, 2, True), (2, 2, True)]


def test_repeated_suite_reports_run_numbers():
    case = Case(id="t", prompt="p", must_include=["500 mg"])
    seen = []
    llms = [MockLLM({"p": "500 mg"}), MockLLM({"p": "500 g"})]
    run_suite_repeated(
        llms, [case],
        on_progress=lambda run, runs, i, n, r: seen.append((run, runs, i, n, r.passed)),
    )
    assert seen == [(1, 2, 1, 1, True), (2, 2, 1, 1, False)]
