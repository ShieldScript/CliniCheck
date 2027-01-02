import pytest


from clinicheck import cli
from clinicheck.cli import main, format_report
from clinicheck.results import CaseResult, CaseRun, SuiteResult
from clinicheck.llm import LLMClient, LLMError, MockLLM

def one_case_suite(*runs: CaseRun) -> SuiteResult:
    return SuiteResult([CaseResult(runs[0].case_id, list(runs))])

class Sequence(LLMClient):
    """Answers from a list, one per call: a model that varies between runs."""
    name = "sequence"

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = 0

    def complete(self, prompt: str) -> str:
        answer = self.answers[self.calls]
        self.calls += 1
        return answer


def write_suite(tmp_path) -> str:
    path = tmp_path / "s.yaml"
    path.write_text('- id: a\n  prompt: p\n  must_include:\n    - "500 mg"\n')
    return str(path)

def test_exit_code_when_all_passed(tmp_path):
    suite = tmp_path / "tmp.yaml"
    suite.write_text('- id: 001\n  prompt: p\n  must_include:\n  - "500 mg"\n')
    assert main([str(suite), "--mock-answer", "Take 500 mg"]) == 0

def test_exit_code_1_when_a_test_fails(suites_dir, capsys):
    code = main([str(suites_dir / "clinical" / "summarizer.yaml"), "--mock-answer", "should not return"])
    assert code == 1
    assert "FAIL" in capsys.readouterr().out

def test_exit_code_2_when_file_missing(capsys):
    assert main(["non_exist.yaml"]) == 2
    assert "not found" in capsys.readouterr().err

def test_exit_code_2_when_empty_cases(tmp_path, capsys):
    suite = tmp_path / "empty.yaml"
    suite.write_text("")
    assert main([str(suite), "--mock-answer", "test"]) == 2
    assert "no_tests" in capsys.readouterr().out

def test_exit_code_2_when_case_file_format_is_not_list(tmp_path, capsys):
    suite = tmp_path / "invalid.yaml"
    suite.write_text("id: 001\nprompt: test")
    assert main([str(suite)]) == 2
    assert "error" in capsys.readouterr().err


def test_missing_provider_key_exits_2(suites_dir, capsys):
    code = main([str(suites_dir / "clinical" / "summarizer.yaml"),
                 "--provider", "groq"])
    assert code == 2
    assert "GROQ_API_KEY" in capsys.readouterr().err


def test_call_errors_exit_3(suites_dir, monkeypatch, capsys):
    class BrokenLLM(LLMClient):
        name = "broken"

        def complete(self, prompt: str) -> str:
            raise LLMError("boom")

    monkeypatch.setitem(cli.PROVIDERS, "groq", lambda **kw: BrokenLLM())
    code = main([str(suites_dir / "clinical" / "summarizer.yaml"),
                 "--provider", "groq", "--no-cache"])
    assert code == 3
    assert "could not be tested" in capsys.readouterr().out


def test_report_shows_runs_for_repeated_cases():
    r = Result("t", False, "x", ["missing required text: 'y' (in 1 of 3 runs)"],
               runs=3, runs_passed=2)
    out = format_report(SuiteResult([r]))
    assert "2 of 3 runs passed" in out
    assert "cases passed all 3 runs" in out


def test_single_run_report_does_not_mention_runs():
    out = format_report(SuiteResult([Result("t", True, "ok", runs_passed=1)]))
    assert "runs" not in out


def test_runs_option_is_strict(tmp_path, monkeypatch, capsys):
    shared = Sequence(["Take 500 mg.", "Take 500 g.", "Take 500 mg."])
    monkeypatch.setitem(cli.PROVIDERS, "groq", lambda **kw: shared)
    code = main([write_suite(tmp_path), "--provider", "groq",
                 "--no-cache", "--runs", "3"])
    assert code == 1
    assert shared.calls == 3
    assert "2 of 3 runs passed" in capsys.readouterr().out


def test_repeated_runs_are_cached_per_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shared = Sequence(["Take 500 mg.", "Take 500 g."])
    monkeypatch.setitem(cli.PROVIDERS, "groq", lambda **kw: shared)
    args = [write_suite(tmp_path), "--provider", "groq", "--runs", "2"]
    assert main(args) == 1
    assert shared.calls == 2
    assert main(args) == 1
    assert shared.calls == 2          # the second command replayed both runs from disk


def test_runs_must_be_at_least_one(tmp_path):
    with pytest.raises(SystemExit) as info:
        main([write_suite(tmp_path), "--runs", "0"])
    assert info.value.code == 2

def test_bad_case_in_suite_exits_2(tmp_path, capsys):
    path = tmp_path / "s.yaml"
    path.write_text('- id: a\n  prompt: "Summarize: {source}"\n')
    assert main([str(path)]) == 2
    assert "source" in capsys.readouterr().err


def test_temperature_option_reaches_the_provider(tmp_path, monkeypatch):
    seen = {}

    def fake_factory(**kw):
        seen.update(kw)
        return MockLLM(default="Take 500 mg.")

    monkeypatch.setitem(cli.PROVIDERS, "groq", fake_factory)
    main([write_suite(tmp_path), "--provider", "groq", "--no-cache",
          "--temperature", "0.7"])
    assert seen == {"temperature": 0.7}


def test_default_temperature_is_zero_at_the_command_line(tmp_path, monkeypatch):
    seen = {}

    def fake_factory(**kw):
        seen.update(kw)
        return MockLLM(default="Take 500 mg.")

    monkeypatch.setitem(cli.PROVIDERS, "groq", fake_factory)
    main([write_suite(tmp_path), "--provider", "groq", "--no-cache"])
    assert seen == {"temperature": 0.0}


@pytest.mark.parametrize("bad", ["5", "-1", "nan", "hot"])
def test_bad_temperature_is_rejected(tmp_path, bad):
    with pytest.raises(SystemExit) as info:
        main([write_suite(tmp_path), "--temperature", bad])
    assert info.value.code == 2


class WarmLLM(LLMClient):
    def __init__(self, temperature):
        self.temperature = temperature
        self.name = f"fake|temp={float(temperature)}"
        self.calls = 0

    def complete(self, prompt: str) -> str:
        self.calls += 1
        return f"answer at {self.temperature}"


def test_temperatures_are_cached_separately(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    made = []

    def factory(temperature):
        llm = WarmLLM(temperature)
        made.append(llm)
        return llm

    monkeypatch.setitem(cli.PROVIDERS, "groq", factory)
    suite = write_suite(tmp_path)
    codes = [
        main([suite, "--provider", "groq", "--temperature", "1.0"]),
        main([suite, "--provider", "groq"]),
        main([suite, "--provider", "groq"]),
    ]
    print("exit codes:", codes)
    print("names and calls:", [(m.name, m.calls) for m in made])
    print("cache files:", sorted(p.name for p in (tmp_path / ".clinicheck_cache").iterdir()))
    assert sum(m.calls for m in made) == 2



def test_malformed_any_of_exits_2(tmp_path, capsys):
    path = tmp_path / "s.yaml"
    path.write_text("- id: a\n  prompt: p\n  must_include:\n    - any_of: []\n")
    assert main([str(path)]) == 2
    assert "must_include" in capsys.readouterr().err


def test_progress_goes_to_stderr_and_report_to_stdout(tmp_path, capsys):
    main([write_suite(tmp_path), "--mock-answer", "Take 500 mg."])
    out, err = capsys.readouterr()
    assert "[1/1] a PASS" in err
    assert "[1/1]" not in out


def test_quiet_silences_progress(tmp_path, capsys):
    main([write_suite(tmp_path), "--mock-answer", "Take 500 mg.", "--quiet"])
    assert capsys.readouterr().err == ""


def test_progress_shows_run_numbers(tmp_path, capsys):
    main([write_suite(tmp_path), "--mock-answer", "Take 500 mg.", "--runs", "2"])
    assert "run 2/2" in capsys.readouterr().err


def test_progress_never_contains_the_answer(tmp_path, capsys):
    main([write_suite(tmp_path), "--mock-answer", "Call 403-555-0123"])
    assert "403-555-0123" not in capsys.readouterr().err


def test_retry_notice_has_the_status_but_not_the_error_body(capsys):
    cli.show_retry(1, 4.0, LLMError("secret body text", status_code=429))
    err = capsys.readouterr().err
    assert "429" in err
    assert "secret body text" not in err


def test_contradictory_rule_exits_2_before_calling_any_model(tmp_path, capsys):
    path = tmp_path / "s.yaml"
    path.write_text(
        '- id: a\n'
        '  prompt: p\n'
        '  source: "Take twice daily."\n'
        '  must_include:\n'
        '    - any_of: ["twice daily", "2 times a day"]\n'
    )
    assert main([str(path)]) == 2
    assert "not in the source" in capsys.readouterr().err


def test_report_shows_runs_for_repeated_cases():
    suite = one_case_suite(
        CaseRun("t", "x"),
        CaseRun("t", "x", ["missing required text: 'y'"]),
        CaseRun("t", "x"),
    )
    out = format_report(suite)
    assert "2 of 3 runs passed" in out
    assert "cases passed all 3 runs" in out


def test_single_run_report_does_not_mention_runs():
    assert "runs" not in format_report(one_case_suite(CaseRun("t", "ok")))


def test_report_never_repeats_a_leaked_identifier():
    leak = CaseRun("t", "Call 403-555-0123 now", ["found phone number at position 5"])
    out = format_report(one_case_suite(leak))
    assert "403-555-0123" not in out
    assert "[phone]" in out


def test_long_answers_are_cut_to_200_characters():
    long = CaseRun("t", "x" * 500, ["missing required text: 'y'"])
    out = format_report(one_case_suite(long))
    assert "[:200]" not in out
    assert "x" * 201 not in out