from clinicheck import cli
from clinicheck.cli import main
from clinicheck.llm import LLMClient, LLMError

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
    assert "no tests" in capsys.readouterr().out

def test_exit_code_2_when_case_file_format_is_not_list(tmp_path, capsys):
    suite = tmp_path / "invalid.yaml"
    suite.write_text("id: 001\nprompt: test")
    assert main([str(suite)]) == 2
    assert "not found" in capsys.readouterr().err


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

    monkeypatch.setitem(cli.PROVIDERS, "groq", lambda: BrokenLLM())
    code = main([str(suites_dir / "clinical" / "summarizer.yaml"),
                 "--provider", "groq", "--no-cache"])
    assert code == 3
    assert "could not be tested" in capsys.readouterr().out

