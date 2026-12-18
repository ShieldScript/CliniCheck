from clinicheck.llm import LLMClient, MockLLM, CacheLLM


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


def test_cache_avoids_second_call(tmp_path):
    llm = MockLLM()
    cache_llm = CacheLLM(llm, cache_dir=tmp_path)
    cache_llm.complete("hello")
    cache_llm.complete("hello")
    assert llm.call_count == 1

def test_cache_keep_model_separate(tmp_path):
    llm1 = MockLLM({"hi": "from mock1"},name="mock1")
    llm2 = MockLLM({"hi": "from mock2"}, name="mock2")
    cache_llm1 = CacheLLM(llm1)
    cache_llm2 = CacheLLM(llm2)
    assert cache_llm1.complete("hi") == "from mock1"
    assert cache_llm2.complete("hi") == "from mock2"

def test_package_exports():
    assert issubclass(MockLLM, LLMClient)
    assert issubclass(CacheLLM, LLMClient)



