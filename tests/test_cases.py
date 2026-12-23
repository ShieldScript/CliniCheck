from clinicheck.cases import load_cases

def test_load_cases(suites_dir):
    cases = load_cases(suites_dir / "clinical" / "summarizer.yaml")
    assert len(cases) == 5
    assert cases[0].id == "summ-001"
    assert "500 mg" in cases[0].must_include
    assert "500 g" in cases[0].must_not_include
