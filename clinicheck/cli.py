import argparse
import sys
from dotenv import load_dotenv

from .cases import load_cases
from .llm import MockLLM, groq_from_env, openrouter_from_env, CachedLLM, LLMClient, RetryingLLM
from .runner import run_suite, Status, SuiteResult
from .phi import redact

PROVIDERS = {
    "groq": groq_from_env,
    "openrouter": openrouter_from_env
}

EXIT_CODES = {Status.PASSED: 0, Status.FAILED: 1, Status.NO_TESTS: 2, Status.ERROR: 3}

def format_report(suite: SuiteResult) -> str:
    lines = []
    for result in suite.results:
        if result.error:
            lines.append(f"ERROR {result.case_id}")
            lines.append(f"      - {result.error}")
            continue
        mark = "PASS" if result.passed else "FAIL"
        lines.append(f"{mark} {result.case_id}")
        for failure in result.failures:
            lines.append(f"     - {failure}")
        if not result.passed:
            lines.append(f"     model said: {redact(result.response)[:200]!r}")
    lines.append("")
    summary = f"{suite.passed} of {suite.total} passed"
    if suite.errored:
        summary += f", {suite.errored} could not be tested"
    lines.append(f"{summary} ({suite.status.value})")
    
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
    parser.add_argument(
        "--provider", 
        choices=["mock", *PROVIDERS], default="mock", 
        help="which model to test (default: mock)"
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="always call the model (use quota)"
    )

    return parser

def build_llm(args) -> LLMClient:
    if args.provider == "mock":
        return MockLLM(default=args.mock_answer)
    llm = RetryingLLM(PROVIDERS[args.provider]())
    return llm if args.no_cache else CachedLLM(llm)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
        
    try:
        cases = load_cases(args.suite)
    except FileNotFoundError, ValueError :
        print(f"error: suite not found {args.suite}", file=sys.stderr)
        return 2

    try:
        llm = build_llm(args)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


    suite = run_suite(llm, cases)
    print(format_report(suite))
    return EXIT_CODES[suite.status]