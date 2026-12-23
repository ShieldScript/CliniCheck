from dataclasses import dataclass, field
from enum import Enum
from clinicheck.llm import LLMClient
from .cases import Case 

@dataclass
class Result:
    case_id: str
    passed: bool
    response: str
    failures: list[str] = field(default_factory=list)

def run_case(llmClient : LLMClient, case: Case) -> Result:
    response = llmClient.complete(case.prompt)
    normalized = response.casefold()
    failures = []

    for required in case.must_include:
        if required not in normalized:
            failures.append(f"Missing required text: {required!r}")

    for forbidden in case.must_not_include:
        if forbidden in normalized:
            failures.append(f"Found forbidden text: {forbidden!r}")

    return Result(case.id, not failures, response, failures)

class Status(Enum):
    PASSED = "passed",
    FAILED = "failed",
    NO_TESTS = "no_tests"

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
        return self.total - self.passed

    @property
    def status(self) -> Status:
        if self.total == 0:
            return Status.NO_TESTS
        if self.failed > 0:
            return Status.FAILED
        return Status.PASSED

    @property
    def all_passed(self) -> bool:
        return self.status is Status.PASSED


def run_suite(llmClient : LLMClient, cases: list[Case]) -> SuiteResult:
    results = [run_case(llmClient, case) for case in cases]
    return SuiteResult(results)