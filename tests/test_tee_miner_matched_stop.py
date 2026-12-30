"""The stop string that ended a generation rides the final choice, so the
gateway can report `stop_sequence` on the Messages API. An EOS token id (an
int) or a string the caller did not send in `stop` is a natural end and is not
passed on."""
import asyncio
import json

from miner import tee_miner as tm

MSGS = {"messages": [{"role": "user", "content": "count"}], "stop": ["5"]}
USAGE = {"prompt_tokens": 9, "completion_tokens": 8, "total_tokens": 17}
REAL_CLIENT = tm.httpx.AsyncClient


def _sse(*events):
    return b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events) \
        + b"data: [DONE]\n\n"


def _done(monkeypatch, final_choice, stop=("5",)):
    sse = _sse({"choices": [{"index": 0, "delta": {"content": "1, 2, 3, 4, "}}]},
               {"choices": [{"index": 0, "delta": {}, **final_choice}]},
               {"choices": [], "usage": USAGE})

    def handler(request):
        return tm.httpx.Response(200, content=sse,
                                 headers={"content-type": "text/event-stream"})

    monkeypatch.setattr(
        tm.httpx, "AsyncClient",
        lambda *a, **kw: REAL_CLIENT(*a, transport=tm.httpx.MockTransport(handler), **kw))
    serve = tm.Serve(["http://x/v1"], "/model", 60.0, tm.resolve_dialect("glm-5.2", None))

    async def run():
        req = dict(MSGS)
        if stop is None:
            req.pop("stop")
        else:
            req["stop"] = stop if isinstance(stop, str) else list(stop)
        return [x async for x in serve.stream(req)]

    kind, out = asyncio.run(run())[-1]
    assert kind == "done"
    return out["choices"][0]


def test_matched_stop_string_reaches_the_final_choice(monkeypatch):
    choice = _done(monkeypatch, {"finish_reason": "stop", "matched_stop": "5"})
    assert choice["finish_reason"] == "stop" and choice["matched_stop"] == "5"
    assert choice["message"]["content"] == "1, 2, 3, 4, "


def test_natural_end_has_no_matched_stop(monkeypatch):
    for final in ({"finish_reason": "stop"}, {"finish_reason": "stop", "matched_stop": None},
                  {"finish_reason": "stop", "matched_stop": 151336},     # EOS token id
                  {"finish_reason": "stop", "matched_stop": ""},
                  {"finish_reason": "length"}):
        assert "matched_stop" not in _done(monkeypatch, final), final


def test_a_stop_string_the_caller_did_not_send_is_not_passed_on(monkeypatch):
    # a chat template's own stop string ends a natural turn
    final = {"finish_reason": "stop", "matched_stop": "<|im_end|>"}
    assert "matched_stop" not in _done(monkeypatch, final)
    assert "matched_stop" not in _done(monkeypatch, final, stop=None)
    assert "matched_stop" not in _done(
        monkeypatch, {"finish_reason": "stop", "matched_stop": "5"}, stop=None)


def test_stop_given_as_a_single_string(monkeypatch):
    choice = _done(monkeypatch, {"finish_reason": "stop", "matched_stop": "5"}, stop="5")
    assert choice["matched_stop"] == "5"
    # a substring of the caller's stop is not the caller's stop
    assert "matched_stop" not in _done(
        monkeypatch, {"finish_reason": "stop", "matched_stop": "5"}, stop="15")


def test_vllm_stop_reason_is_read_the_same_way(monkeypatch):
    choice = _done(monkeypatch, {"finish_reason": "stop", "stop_reason": "5"})
    assert choice["matched_stop"] == "5" and "stop_reason" not in choice
    for final in ({"finish_reason": "stop", "stop_reason": 151336},
                  {"finish_reason": "stop", "stop_reason": "<|im_end|>"}):
        assert "matched_stop" not in _done(monkeypatch, final), final


def test_chat_completion_helper_default_is_unchanged():
    out = tm._chat_completion("m", "hi", USAGE)
    assert out["choices"] == [{"index": 0, "finish_reason": "stop",
                               "message": {"role": "assistant", "content": "hi"}}]
