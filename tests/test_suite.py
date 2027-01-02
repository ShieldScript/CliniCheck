from clinicheck.cases import Case, load_cases
from clinicheck.results import Status
from clinicheck.llm import MockLLM
from clinicheck.runner import run_suite

def make_case(case_id: str, prompt: str) -> Case:
    return Case(
        id=case_id,
        prompt=prompt,
        must_include=["500 mg"],
        must_not_include=["500 g"]
    ) 

def test_suite_counts_pass_and_fail():
    llm = MockLLM({"p1": "Take 500 mg for 7 days", "p2": "Take 500 g from 7 days"})
    suite = run_suite(llm, [make_case("1", "p1"), make_case("2", "p2")])
    assert suite.total == 2
    assert suite.failed == 1
    assert suite.passed == 1
    assert suite.all_passed is False

def test_yaml_suite_end_to_end(suites_dir):
    cases = load_cases(suites_dir / "clinical" / "summarizer.yaml")
    llm = MockLLM(default="Amoxicillin 500 mg for 7 days.")
    suite = run_suite(llm, cases)
    assert suite.total == 6

def test_suite_run_with_no_case():
    suite = run_suite(MockLLM(default="test"), [])
    assert suite.total == 0
    assert suite.passed == 0
    assert suite.failed == 0
    assert suite.all_passed is False


def test_frequency_case_accepts_a_reworded_answer(suites_dir):
    cases = load_cases(suites_dir / "clinical" / "summarizer.yaml")
    case = next(c for c in cases if c.id == "summ-004")
    llm = MockLLM({case.prompt: "Ibuprofen 400 mg twice a day with food."})
    assert run_suite(llm, [case]).all_passed


def test_frequency_case_still_rejects_the_wrong_frequency(suites_dir):
    cases = load_cases(suites_dir / "clinical" / "summarizer.yaml")
    case = next(c for c in cases if c.id == "summ-004")
    llm = MockLLM({case.prompt: "Ibuprofen 400 mg once daily with food."})
    assert not run_suite(llm, [case]).all_passed