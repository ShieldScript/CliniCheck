from collections import Counter
from dataclasses import dataclass, field
from enum import Enum


class Status(Enum):
    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"
    NO_TESTS = "no_tests"


_SEVERITY = {Status.FAILED: 2, Status.ERROR: 1, Status.PASSED: 0}


def worst_run(runs: list[CaseRun]) -> CaseRun:
    """The run that best explains the case's outcome: failed, then errored, then any.
    Ties go to the earliest run, because max() returns the first of equals."""
    return max(runs, key=lambda run: _SEVERITY[run.status])


@dataclass
class CaseRun:
    """One case, executed once."""
    case_id: str
    response: str = ""
    failures: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def status(self) -> Status:
        if self.failures:
            return Status.FAILED
        if self.error is not None:
            return Status.ERROR
        return Status.PASSED

    @property
    def passed(self) -> bool:
        return self.status is Status.PASSED


class Tally:
    """Counts and an overall status. Subclasses provide `statuses`."""

    @property
    def statuses(self) -> list[Status]:
        raise NotImplementedError

    def _count(self, status: Status) -> int:
        return sum(1 for s in self.statuses if s is status)

    @property
    def total(self) -> int:
        return len(self.statuses)

    @property
    def passed(self) -> int:
        return self._count(Status.PASSED)

    @property
    def failed(self) -> int:
        return self._count(Status.FAILED)

    @property
    def errored(self) -> int:
        return self._count(Status.ERROR)

    @property
    def status(self) -> Status:
        if self.total == 0:
            return Status.NO_TESTS
        if self.failed:
            return Status.FAILED
        if self.errored:
            return Status.ERROR
        return Status.PASSED

    @property
    def all_passed(self) -> bool:
        return self.status is Status.PASSED


@dataclass
class SuiteRun(Tally):
    """Every case, executed once."""
    case_runs: list[CaseRun] = field(default_factory=list)

    @property
    def statuses(self) -> list[Status]:
        return [run.status for run in self.case_runs]


def summarize_failures(runs: list[CaseRun]) -> list[str]:
    """Each distinct failure once. With several runs, say how many had it."""
    counts = Counter(text for run in runs for text in run.failures)
    if len(runs) == 1:
        return list(counts)
    return [f"{text} (in {n} of {len(runs)} runs)" for text, n in counts.items()]


def summarize_error(runs: list[CaseRun]) -> str | None:
    """An error message, but only if no run failed a rule (a failure outranks it)."""
    if any(run.failures for run in runs):
        return None
    errored = [run for run in runs if run.error is not None]
    if not errored:
        return None
    if len(runs) == 1:
        return errored[0].error
    return f"{len(errored)} of {len(runs)} runs could not be tested: {errored[0].error}"


@dataclass
class CaseResult:
    """One case across all runs. Strict: it passes only if every run passed."""
    case_id: str
    runs: list[CaseRun]

    def __post_init__(self):
        if not self.runs:
            raise ValueError("a case needs at least one run")

    @property
    def run_count(self) -> int:
        return len(self.runs)

    @property
    def runs_passed(self) -> int:
        return sum(1 for run in self.runs if run.passed)

    @property
    def failures(self) -> list[str]:
        return summarize_failures(self.runs)

    @property
    def error(self) -> str | None:
        return summarize_error(self.runs)

    @property
    def response(self) -> str:
        return worst_run(self.runs).response

    @property
    def status(self) -> Status:
        if self.failures:
            return Status.FAILED
        if self.error is not None:
            return Status.ERROR
        return Status.PASSED

    @property
    def passed(self) -> bool:
        return self.status is Status.PASSED


@dataclass
class SuiteResult(Tally):
    """Every case across every run: the final result of a command."""
    results: list[CaseResult] = field(default_factory=list)

    @property
    def statuses(self) -> list[Status]:
        return [result.status for result in self.results]

    @classmethod
    def from_runs(cls, runs: list[RunResult]) -> "SuiteResult":
        if not runs:
            raise ValueError("need at least one run")
        layouts = {tuple(c.case_id for c in run.case_runs) for run in runs}
        if len(layouts) > 1:
            raise ValueError("every run must cover the same cases")
        # zip(*lists) regroups the i-th case of every run into one tuple
        grouped = zip(*(run.case_runs for run in runs))
        return cls([CaseResult(group[0].case_id, list(group)) for group in grouped])