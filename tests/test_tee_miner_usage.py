"""The standalone TEE miner must preserve cache counts supplied by its serve."""

from miner.tee_miner import _clean_usage


def test_cache_write_count_survives_tee_usage_boundary():
    usage = _clean_usage({
        "prompt_tokens": 100, "completion_tokens": 2,
        "prompt_tokens_details": {"cached_tokens": 64, "cache_write_tokens": 32},
    })
    assert usage["prompt_tokens_details"] == {
        "cached_tokens": 64, "cache_write_tokens": 32}


def test_tee_does_not_invent_cache_write_count():
    usage = _clean_usage({"prompt_tokens": 100, "completion_tokens": 2,
                          "prompt_tokens_details": {"cached_tokens": 64}})
    assert usage["prompt_tokens_details"] == {"cached_tokens": 64}


# --- Bounds: a serve cannot make this client forward an impossible count ----

from miner.tee_miner import _early_usage, _max_completion


def test_honest_usage_passes_through_unchanged():
    raw = {"prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107,
           "prompt_tokens_details": {"cached_tokens": 64, "cache_write_tokens": 36},
           "reasoning_tokens": 5}
    assert _clean_usage(raw, max_completion=16) == {
        "prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107,
        "prompt_tokens_details": {"cached_tokens": 64, "cache_write_tokens": 36},
        "reasoning_tokens": 5}


def test_completion_is_held_to_the_request_cap():
    u = _clean_usage({"prompt_tokens": 10, "completion_tokens": 32768},
                     max_completion=16)
    assert u["completion_tokens"] == 16 and u["total_tokens"] == 26


def test_completion_is_untouched_when_the_request_set_no_cap():
    u = _clean_usage({"prompt_tokens": 10, "completion_tokens": 900})
    assert u["completion_tokens"] == 900


def test_cache_counts_stay_inside_the_prompt():
    u = _clean_usage({"prompt_tokens": 100, "completion_tokens": 1,
                      "prompt_tokens_details": {"cached_tokens": 500000,
                                                "cache_write_tokens": 500000}})
    assert u["prompt_tokens_details"] == {"cached_tokens": 100,
                                          "cache_write_tokens": 0}


def test_a_cache_write_fits_in_what_the_read_left_over():
    u = _clean_usage({"prompt_tokens": 100, "completion_tokens": 1,
                      "prompt_tokens_details": {"cached_tokens": 60,
                                                "cache_write_tokens": 90}})
    assert u["prompt_tokens_details"] == {"cached_tokens": 60,
                                          "cache_write_tokens": 40}


def test_no_count_is_ever_negative():
    u = _clean_usage({"prompt_tokens": -5, "completion_tokens": -3,
                      "prompt_tokens_details": {"cached_tokens": -200000,
                                                "cache_write_tokens": -1},
                      "reasoning_tokens": -9})
    # prompt and completion floor at 0; a negative cache or reasoning count is
    # "unknown" and is dropped rather than forwarded as a zero
    assert u == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def test_reasoning_is_a_subset_of_completion():
    u = _clean_usage({"prompt_tokens": 10, "completion_tokens": 8,
                      "reasoning_tokens": 999999})
    assert u["reasoning_tokens"] == 8


def test_total_is_always_the_sum_of_the_bounded_parts():
    u = _clean_usage({"prompt_tokens": 10, "completion_tokens": 5,
                      "total_tokens": 262144})
    assert u["total_tokens"] == 15


def test_absent_reasoning_stays_absent():
    assert "reasoning_tokens" not in _clean_usage(
        {"prompt_tokens": 10, "completion_tokens": 5})


def test_early_usage_holds_cached_inside_the_prompt():
    assert _early_usage(10, 500000) == {
        "prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 10}}
    assert _early_usage(100, 64) == {
        "prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 64}}


def test_max_completion_follows_what_each_lane_sends_the_serve():
    # chat: any truthy value is forwarded, so any numeric one is a real limit
    assert _max_completion({"max_tokens": 256}) == 256
    assert _max_completion({"max_tokens": 16.0}) == 16
    assert _max_completion({"max_tokens": "16"}) == 16
    assert _max_completion({"max_tokens": 0}) is None       # not forwarded
    assert _max_completion({}) is None
    assert _max_completion({"max_tokens": True}) is None
    assert _max_completion({"max_tokens": -5}) is None
    assert _max_completion({"max_tokens": "n/a"}) is None
    # text: 0 is forwarded (echo scoring asks for no new tokens)
    assert _max_completion({"max_tokens": 0}, "text") == 0
    assert _max_completion({}, "text") is None
    # /generate sends `max_tokens or 1`
    assert _max_completion({}, "generate") == 1
    assert _max_completion({"max_tokens": 0}, "generate") == 1
    assert _max_completion({"max_tokens": 8}, "generate") == 8


def test_the_cap_scales_with_the_number_of_generations():
    # the serve's completion_tokens is the sum over every choice
    assert _max_completion({"max_tokens": 100, "n": 4}) == 400
    assert _max_completion({"max_tokens": 100, "n": 4}, "text") == 400
    assert _max_completion({"max_tokens": 100, "n": 2, "best_of": 5}, "text") == 500
    assert _max_completion({"max_tokens": 100, "best_of": 5}) == 100   # chat has no best_of
    assert _max_completion(
        {"max_tokens": 10, "n": 2, "prompt": ["a", "b", "c"]}, "text") == 60
    assert _max_completion(
        {"max_tokens": 10, "prompt": [[1, 2], [3]]}, "text") == 20
    assert _max_completion({"max_tokens": 10, "prompt": [1, 2, 3]}, "text") == 10
    assert _max_completion({"max_tokens": 10, "n": 4}, "generate") == 10


def test_an_honest_multi_choice_report_is_not_cut():
    req = {"max_tokens": 100, "n": 4}
    u = _clean_usage({"prompt_tokens": 50, "completion_tokens": 400,
                      "reasoning_tokens": 300},
                     max_completion=_max_completion(req))
    assert u["completion_tokens"] == 400 and u["reasoning_tokens"] == 300
    assert u["total_tokens"] == 450


def test_echo_scoring_with_a_zero_cap_reports_no_completion():
    u = _clean_usage({"prompt_tokens": 900, "completion_tokens": 32768},
                     max_completion=_max_completion({"max_tokens": 0}, "text"))
    assert u["completion_tokens"] == 0 and u["total_tokens"] == 900


def test_a_count_that_is_not_a_number_never_raises():
    for bad in ("n/a", float("inf"), float("nan"), [], {}, "1e999"):
        u = _clean_usage({"prompt_tokens": bad, "completion_tokens": bad,
                          "reasoning_tokens": bad,
                          "prompt_tokens_details": {"cached_tokens": bad,
                                                    "cache_write_tokens": bad}})
        assert u == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    assert _clean_usage("garbage") == {
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    assert _early_usage("n/a", 5) is None and _early_usage(float("inf"), 5) is None
    # numeric strings and whole floats are still counts
    u = _clean_usage({"prompt_tokens": "120", "completion_tokens": 8.0})
    assert (u["prompt_tokens"], u["completion_tokens"]) == (120, 8)


def test_a_negative_cache_count_is_unknown_not_zero():
    # A forwarded 0 makes the gateway record the whole prompt as a cache write.
    u = _clean_usage({"prompt_tokens": 100, "completion_tokens": 5,
                      "prompt_tokens_details": {"cached_tokens": -1,
                                                "cache_write_tokens": -7}})
    assert "prompt_tokens_details" not in u
    u = _clean_usage({"prompt_tokens": 100, "completion_tokens": 5,
                      "reasoning_tokens": -3})
    assert "reasoning_tokens" not in u
