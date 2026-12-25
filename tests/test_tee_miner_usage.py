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
    assert u == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                 "prompt_tokens_details": {"cached_tokens": 0,
                                           "cache_write_tokens": 0},
                 "reasoning_tokens": 0}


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


def test_max_completion_reads_only_a_positive_int_cap():
    assert _max_completion({"max_tokens": 16}) == 16
    for none in ({}, {"max_tokens": 0}, {"max_tokens": None},
                 {"max_tokens": True}, {"max_tokens": "16"}, {"max_tokens": -1}):
        assert _max_completion(none) is None, none
