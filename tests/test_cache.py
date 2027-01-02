from clinicheck.llm import MockLLM, CachedLLM, RetryingLLM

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


def test_cache_key_sees_through_the_retry_wrapper(tmp_path):
    a = MockLLM({"hi": "from A"}, name="a")
    b = MockLLM({"hi": "from B"}, name="b")
    one = CachedLLM(RetryingLLM(a), cache_dir=str(tmp_path))
    two = CachedLLM(RetryingLLM(b), cache_dir=str(tmp_path))
    assert one.complete("hi") == "from A"
    assert two.complete("hi") == "from B"



