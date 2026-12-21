from dataclasses import dataclass, field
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
