from functools import partial

from .cases import Case
from .grounding import ungrounded_numbers
from .llm import LLMClient, LLMError
from .normalize import rule_matches
from .phi import KIND_LABELS, scan
from .results import CaseRun, SuiteRun, SuiteResult


def run_case(llm: LLMClient, case: Case) -> CaseRun:
    try:
        response = llm.complete(case.prompt)
    except LLMError as exc:
        return CaseRun(case.id, error=str(exc))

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

    return CaseRun(case.id, response, failures)


def run_suite(llm: LLMClient, cases: list[Case], on_case=None) -> SuiteRun:
    """One pass over every case. `on_case(index, total, case_run)` runs after each."""
    case_runs = []
    for index, case in enumerate(cases, start=1):
        case_run = run_case(llm, case)
        case_runs.append(case_run)
        if on_case is not None:
            on_case(index, len(cases), case_run)
    return SuiteRun(case_runs)


def run_suite_repeated(llms: list[LLMClient], cases: list[Case],
                       on_progress=None) -> SuiteResult:
    """Run the suite once per model object, then group the results per case.
    `on_progress(run, runs, index, total, case_run)` runs after each case."""
    if not llms:
        raise ValueError("need at least one model object (one per run)")
    runs = []
    for number, llm in enumerate(llms, start=1):
        on_case = partial(on_progress, number, len(llms)) if on_progress else None
        runs.append(run_suite(llm, cases, on_case))
    return SuiteResult.from_runs(runs)