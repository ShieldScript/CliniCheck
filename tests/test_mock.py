from clinicheck.llm import MockLLM


def test_mock_return_canned_response():
    llm = MockLLM(responses={"What is 2+2?": "4"})
    assert llm.complete("What is 2+2?") == "4"

def test_mock_return_default_for_unknown_prompt():
    llm = MockLLM(default="unknown")
    assert llm.complete("anything") == "unknown"

def test_mock_call_count():
    llm = MockLLM()
    for i in range(3):
        llm.complete(f"prompt{1}")
    assert llm.call_count == 3