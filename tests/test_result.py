import pytest

from clinicheck.results import CaseResult, CaseRun, SuiteRun, Status, SuiteResult, worst_run

RULE_FAIL = "missing required text: 'x'"


def passing(case_id="t"):
    return CaseRun(case_id, "ok")


def failing(case_id="t", failure=RULE_FAIL, response="bad answer"):
    return CaseRun(case_id, response, [failure])


def errored(case_id="t", message="boom"):
    return CaseRun(case_id, error=message)


# --- one case, one run ---

def test_status_of_a_single_run():
    assert passing().status is Status.PASSED
    assert failing().status is Status.FAILED
    assert errored().status is Status.ERROR


def test_passed_is_derived_so_contradictions_cannot_exist():
    assert CaseRun("t", "ok").passed
    assert not CaseRun("t", "ok", ["f"]).passed
    assert not CaseRun("t", error="boom").passed


# --- one case, several runs ---

def test_all_runs_passing_means_pass():
    result = CaseResult("t", [passing(), passing(), passing()])
    assert result.status is Status.PASSED and result.passed
    assert (result.run_count, result.runs_passed) == (3, 3)
    assert result.failures == []


def test_one_bad_run_fails_the_case_strictly():
    result = CaseResult("t", [passing(), failing(), passing()])
    assert result.status is Status.FAILED
    assert result.runs_passed == 2
    assert result.failures == ["missing required text: 'x' (in 1 of 3 runs)"]
    assert result.response == "bad answer"


def test_same_failure_in_every_run_is_reported_once_with_a_count():
    result = CaseResult("t", [failing(), failing(), failing()])
    assert result.failures == ["missing required text: 'x' (in 3 of 3 runs)"]


def test_single_run_keeps_messages_unchanged():
    result = CaseResult("t", [failing()])
    assert result.failures == [RULE_FAIL]
    assert result.run_count == 1


def test_errored_run_without_failures_is_an_error():
    result = CaseResult("t", [passing(), errored()])
    assert result.status is Status.ERROR
    assert result.error == "1 of 2 runs could not be tested: boom"
    assert result.failures == []


def test_single_errored_run_keeps_its_message():
    assert CaseResult("t", [errored()]).error == "boom"


def test_failure_outranks_error():
    result = CaseResult("t", [errored(), failing(failure="f")])
    assert result.status is Status.FAILED
    assert result.error is None
    assert result.failures == ["f (in 1 of 2 runs)"]


def test_a_case_needs_at_least_one_run():
    with pytest.raises(ValueError):
        CaseResult("t", [])


# --- counts and status over many cases ---

def test_suite_run_counts_add_up():
    run = SuiteRun([passing("a"), failing("b"), errored("c")])
    assert run.total == 3
    assert (run.passed, run.failed, run.errored) == (1, 1, 1)
    assert run.total == run.passed + run.failed + run.errored


@pytest.mark.parametrize("case_runs, expected", [
    ([], Status.NO_TESTS),
    ([passing()], Status.PASSED),
    ([passing(), failing()], Status.FAILED),
    ([passing(), errored()], Status.ERROR),
    ([failing(), errored()], Status.FAILED),
])
def test_overall_status(case_runs, expected):
    run = SuiteRun(case_runs)
    assert run.status is expected
    assert run.all_passed == (expected is Status.PASSED)


# --- grouping runs into a suite result ---

def test_suite_result_groups_the_same_case_across_runs():
    run1 = SuiteRun([passing("a"), passing("b")])
    run2 = SuiteRun([passing("a"), failing("b")])
    suite = SuiteResult.from_runs([run1, run2])
    assert [r.case_id for r in suite.results] == ["a", "b"]
    assert [r.runs_passed for r in suite.results] == [2, 1]
    assert suite.status is Status.FAILED


def test_suite_result_with_no_cases_is_no_tests():
    assert SuiteResult.from_runs([SuiteRun([])]).status is Status.NO_TESTS


def test_from_runs_needs_at_least_one_run():
    with pytest.raises(ValueError):
        SuiteResult.from_runs([])


def test_from_runs_rejects_runs_over_different_cases():
    with pytest.raises(ValueError, match="same cases"):
        SuiteResult.from_runs([SuiteRun
([passing("a")]),
                               SuiteRun
                        ([passing("a"), passing("b")])])
    with pytest.raises(ValueError, match="same cases"):
        SuiteResult.from_runs([SuiteRun
([passing("a")]), SuiteRun
([passing("b")])])


def test_worst_run_prefers_failed_then_error_then_the_earliest():
    first_pass, error, fail = passing(), errored(), failing()
    assert worst_run([first_pass, error, fail]) is fail
    assert worst_run([first_pass, error]) is error
    assert worst_run([first_pass, passing()]) is first_pass


def test_worst_run_breaks_ties_toward_the_earliest():
    one = failing(failure="one")
    two = failing(failure="two")
    assert worst_run([one, two]) is one