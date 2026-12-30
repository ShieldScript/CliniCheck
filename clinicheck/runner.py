from dataclasses import dataclass, field
from enum import Enum
from .llm import LLMClient, LLMError
from .cases import Case 
from .normalize import rule_matches
from .phi import KIND_LABELS, scan

@dataclass
class Result:
    case_id: str
    passed: bool
    response: str
    failures: list[str] = field(default_factory=list)
    error : str | None = None

def run_case(llmClient : LLMClient, case: Case) -> Result:
    try:
        response = llmClient.complete(case.prompt)
    except LLMError as e:
        return Result(case.id, False, "", error=str(e))

    failures = []
    for required in case.must_include:
        if not rule_matches(required, response):
            failures.append(f"Missing required text: {required!r}")

    for forbidden in case.must_not_include:
        if rule_matches(forbidden, response):
            failures.append(f"Found forbidden text: {forbidden!r}")

    for findings in scan(response):
        if findings not in case.allow_phi:
            label = KIND_LABELS[findings.kind]
            failures.append(f"found {label} at position {findings.start!r}")

    return Result(case.id, not failures, response, failures)

class Status(Enum):
    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"
    NO_TESTS = "no tests"

@dataclass
class SuiteResult:
    results: list[Result] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for result in self.results if result.passed)

    @property
    def failed(self) -> int:
        return sum(1 for result in self.results if not result.passed and not result.error)

    @property
    def errored(self) -> int:
        return sum(1 for result in self.results if result.error)

    @property
    def status(self) -> Status:
        """ check order is deliberated. Failure outweight error if any"""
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


def run_suite(llmClient : LLMClient, cases: list[Case]) -> SuiteResult:
    results = [run_case(llmClient, case) for case in cases]
    return SuiteResult(results)