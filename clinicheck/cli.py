import argparse
import sys

from .cases import load_cases
from .llm import MockLLM
from .runner import run_suite, Status, SuiteResult

EXIT_CODES = {Status.PASSED: 0, Status.FAILED: 1, Status.NO_TESTS: 2}

def format_report(suite: SuiteResult) -> str:
    lines = []
    for result in suite.results:
        mark = "PASS" if result.passed else "FAIL"
        lines.append(f"{mark} {result.case_id}")
        for failure in result.failures:
            lines.append(f"     - {failure}")
    lines.append("")
    lines.append(f"{suite.passed} of {suite.total} passed ({suite.status.value})")
    return "\n".join(lines)

def build_parser() -> argparser.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinicheck",
        description="Run a clinical safety suite against a model"
    )

    parser.add_argument("suite", help="path to a YAML suite file")
    parser.add_argument(
        "--mock-answer",
        default="This is a mock response",
        help="text the mock model answers with (for trying out suites)"
    )
    return parser

def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
        
    try:
        cases = load_cases(args.suite)
    except FileNotFoundError, ValueError :
        print(f"error: suite not found {args.suite}", file=sys.stderr)
        return 2

    suite = run_suite(MockLLM(default=args.mock_answer), cases)
    print(format_report(suite)
    )
    return EXIT_CODES[suite.status]