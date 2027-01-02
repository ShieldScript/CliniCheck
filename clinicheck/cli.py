import argparse
import sys

from dotenv import load_dotenv

from .cases import load_cases
from .llm import CachedLLM, LLMClient, MockLLM, RetryingLLM, groq_from_env, openrouter_from_env
from .phi import redact
from .results import Status, SuiteResult
from .runner import run_suite_repeated

PROVIDERS = {"groq": groq_from_env, "openrouter": openrouter_from_env}

EXIT_CODES = {Status.PASSED: 0, Status.FAILED: 1,
              Status.NO_TESTS: 2, Status.ERROR: 3}

CACHE_DIR = ".clinicheck_cache"


STATUS_LABELS = {Status.PASSED: "PASS", Status.FAILED: "FAIL", Status.ERROR: "ERROR"}


def format_report(suite: SuiteResult) -> str:
    lines = []
    for result in suite.results:
        if result.status is Status.ERROR:
            lines.append(f"ERROR {result.case_id}")
            lines.append(f"      - {result.error}")
            continue
        note = ""
        if result.run_count > 1:
            note = f" ({result.runs_passed} of {result.run_count} runs passed)"
        lines.append(f"{STATUS_LABELS[result.status]}  {result.case_id}{note}")
        for failure in result.failures:
            lines.append(f"      - {failure}")
        if result.status is Status.FAILED:
            lines.append(f"      model said: {redact(result.response)[:200]!r}")
    lines.append("")
    runs = max((r.run_count for r in suite.results), default=1)
    if runs > 1:
        summary = f"{suite.passed} of {suite.total} cases passed all {runs} runs"
    else:
        summary = f"{suite.passed} of {suite.total} passed"
    if suite.errored:
        summary += f", {suite.errored} could not be tested"
    lines.append(f"{summary} ({suite.status.value})")
    return "\n".join(lines)


def progress_line(run: int, runs: int, index: int, total: int, case_run) -> str:
    prefix = f"run {run}/{runs}  " if runs > 1 else ""
    label = STATUS_LABELS[case_run.status]
    return f"{prefix}[{index}/{total}] {case_run.case_id} {label}"


def show_progress(run: int, runs: int, index: int, total: int, result) -> None:
    print(progress_line(run, runs, index, total, result), file=sys.stderr, flush=True)


def show_retry(attempt: int, delay: float, error) -> None:
    status = error.status_code if error.status_code else "network"
    print(f"      attempt {attempt} failed ({status}); retrying in {delay:.0f}s",
          file=sys.stderr, flush=True)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def temperature_value(value: str) -> float:
    number = float(value)          # a bad word becomes a usage error
    if not 0.0 <= number <= 2.0:   # also rejects nan
        raise argparse.ArgumentTypeError("must be between 0 and 2")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinicheck",
        description="Run a clinical safety suite against a model.",
    )
    parser.add_argument("suite", help="path to a YAML suite file")
    parser.add_argument(
        "--mock-answer",
        default="This is a mock response.",
        help="text the mock model answers with (for trying out suites)",
    )
    parser.add_argument(
        "--provider", choices=["mock", *PROVIDERS], default="mock",
        help="which model to test (default: mock)",
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="always call the model (uses your free quota)",
    )
    parser.add_argument(
        "--runs", type=positive_int, default=1,
        help="run the whole suite this many times; a case passes only if "
             "every run passed (default: 1)",
    )
    parser.add_argument(
        "--temperature", type=temperature_value, default=0.0,
        help="randomness of the model, 0 to 2 (default: 0). Use a higher "
             "value with --runs to see real variation",
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true",
        help="do not print progress while running",
    )
    return parser


def cache_dir_for_run(run: int) -> str:
    return CACHE_DIR if run == 1 else f"{CACHE_DIR}/run-{run}"


def build_llm(args, run: int = 1) -> LLMClient:
    if args.provider == "mock":
        return MockLLM(default=args.mock_answer)
    on_retry = None if args.quiet else show_retry
    llm = RetryingLLM(PROVIDERS[args.provider](temperature=args.temperature),
                      on_retry=on_retry)
    if args.no_cache:
        return llm
    return CachedLLM(llm, cache_dir=cache_dir_for_run(run))


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)

    try:
        cases = load_cases(args.suite)
    except FileNotFoundError:
        print(f"error: suite file not found: {args.suite}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        llms = [build_llm(args, run) for run in range(1, args.runs + 1)]
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    on_progress = None
    if not args.quiet:
        print(f"running {len(cases)} cases x {args.runs} run(s) against "
              f"{args.provider}", file=sys.stderr, flush=True)
        on_progress = show_progress

    suite = run_suite_repeated(llms, cases, on_progress=on_progress)
    print(format_report(suite))
    return EXIT_CODES[suite.status]