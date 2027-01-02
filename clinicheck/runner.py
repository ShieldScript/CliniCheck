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
        if isinstance(required, dict):
            options = required["any_of"]
            if not any(rule_matches(option, response) for option in options):
                listed = ", ".join(repr(option) for option in options)
                failures.append(f"missing required text (any of): {listed}")
        elif not rule_matches(required, response):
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

def run_suite(llm: LLMClient, cases: list[Case], on_case=None) -> SuiteResult:
    """Run every case once. `on_case(index, total, result)` is called after each."""
    results = []
    for index, case in enumerate(cases, start=1):
        result = run_case(llm, case)
        results.append(result)
        if on_case is not None:
            on_case(index, len(cases), result)
    return SuiteResult(results)


def _progress_for(run_number: int, total_runs: int, on_progress):
    if on_progress is None:
        return None

    def callback(index, total, result):
        on_progress(run_number, total_runs, index, total, result)

    return callback


def run_suite_repeated(llms: list[LLMClient], cases: list[Case],
                       on_progress=None) -> SuiteResult:
    """Run the whole suite once per model object, then combine per case.
    `on_progress(run, runs, index, total, result)` is called after each case."""
    if not llms:
        raise ValueError("need at least one model object (one per run)")
    runs = [
        run_suite(llm, cases, _progress_for(number, len(llms), on_progress))
        for number, llm in enumerate(llms, start=1)
    ]
    return SuiteResult([
        combine_runs([run.results[i] for run in runs])
        for i in range(len(cases))
    ])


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