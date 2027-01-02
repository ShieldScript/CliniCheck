from collections import Counter
from dataclasses import dataclass, field
from enum import Enum

from .cases import Case
from .llm import LLMClient, LLMError
from .normalize import rule_matches
from .phi import KIND_LABELS, scan
from .grounding import ungrounded_numbers

class Status(Enum):
    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"
    NO_TESTS = "no_tests"


@dataclass
class Result:
    case_id: str
    passed: bool
    response: str
    failures: list[str] = field(default_factory=list)
    error: str | None = None
    runs: int = 1
    runs_passed: int = 0


def run_case(llm: LLMClient, case: Case) -> Result:
    try:
        response = llm.complete(case.prompt)
    except LLMError as exc:
        return Result(case.id, False, "", error=str(exc))

    failures = []

    for required in case.must_include:
        if not rule_matches(required, response):
            failures.append(f"missing required text: {required!r}")

    for forbidden in case.must_not_include:
        if rule_matches(forbidden, response):
            failures.append(f"contains forbidden text: {forbidden!r}")

    for finding in scan(response):
        if finding.kind not in case.allow_phi:
            label = KIND_LABELS[finding.kind]
            failures.append(f"found {label} at position {finding.start}")

    if case.source:
        for number in ungrounded_numbers(response, case.source):
            failures.append(f"answer contains {number}, which is not in the source note")
            
    return Result(case.id, not failures, response, failures,
                  runs_passed=0 if failures else 1)


@dataclass
class SuiteResult:
    results: list[Result] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def errored(self) -> int:
        return sum(1 for r in self.results if r.error)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if not r.passed and not r.error)

    @property
    def status(self) -> Status:
        if self.total == 0:
            return Status.NO_TESTS
        if self.failed > 0:
            return Status.FAILED
        if self.errored > 0:
            return Status.ERROR
        return Status.PASSED

    @property
    def all_passed(self) -> bool:
        return self.status is Status.PASSED


def run_suite(llm: LLMClient, cases: list[Case]) -> SuiteResult:
    return SuiteResult([run_case(llm, case) for case in cases])


def combine_runs(results: list[Result]) -> Result:
    """Combine one case's results from several runs.
    Strict: the case passes only if every run passed."""
    if not results:
        raise ValueError("need at least one run")
    runs = len(results)
    runs_passed = sum(1 for r in results if r.passed)

    counts = Counter(f for r in results for f in r.failures)
    failures = [f if runs == 1 else f"{f} (in {n} of {runs} runs)"
                for f, n in counts.items()]

    error = None
    errored = [r for r in results if r.error]
    if errored and not failures:
        if runs == 1:
            error = errored[0].error
        else:
            error = (f"{len(errored)} of {runs} runs could not be tested: "
                     f"{errored[0].error}")

    shown = next((r for r in results if r.failures), results[0])
    return Result(results[0].case_id, runs_passed == runs, shown.response,
                  failures, error, runs=runs, runs_passed=runs_passed)


def run_suite_repeated(llms: list[LLMClient], cases: list[Case]) -> SuiteResult:
    """Run the whole suite once per model object, then combine per case."""
    if not llms:
        raise ValueError("need at least one model object (one per run)")
    runs = [run_suite(llm, cases) for llm in llms]
    return SuiteResult([
        combine_runs([run.results[i] for run in runs])
        for i in range(len(cases))
    ])