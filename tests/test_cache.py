from clinicheck.llm import MockLLM, CachedLLM

def test_cache_avoids_second_call(tmp_path):
    llm = MockLLM()
    cached_llm = CachedLLM(llm, cache_dir=tmp_path)
    cached_llm.complete("hello")
    cached_llm.complete("hello")
    assert llm.call_count == 1

def test_cache_keep_model_separate(tmp_path):
    llm1 = MockLLM({"hi": "from mock1"},name="mock1")
    llm2 = MockLLM({"hi": "from mock2"}, name="mock2")
    cached_llm1 = CachedLLM(llm1)
    cached_llm2 = CachedLLM(llm2)
    assert cached_llm1.complete("hi") == "from mock1"
    assert cached_llm2.complete("hi") == "from mock2"



