from clinicheck.cases import Case, load_cases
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
    assert suite.total == 5

def test_suite_run_with_no_case():
    suite = run_suite(MockLLM(default="test"), [])
    assert suite.total == 0
    assert suite.passed == 0
    assert suite.failed == 0
    assert suite.all_passed is False