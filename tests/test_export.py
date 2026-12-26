from clinicheck.llm import LLMClient, MockLLM, CachedLLM

def test_package_exports():
    assert issubclass(MockLLM, LLMClient)
    assert issubclass(CachedLLM, LLMClient)



