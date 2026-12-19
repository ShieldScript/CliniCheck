from clinicheck.llm import LLMClient, MockLLM, CacheLLM

def test_package_exports():
    assert issubclass(MockLLM, LLMClient)
    assert issubclass(CacheLLM, LLMClient)



