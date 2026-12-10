"""Engine DP-replica affinity in tee_miner (engy-core gateway knob `dp_affinity`).

deepseek-v4.1-flash workers run ONE sglang serve with --data-parallel-size 4.
Each DP replica keeps its own radix cache, so the first ~4 turns of every
conversation missed cache even though the gateway put them all on this worker.
The gateway now marks a SERVE with `engy_dp_hint`; tee_miner maps it to
sglang's `routed_dp_rank = hint % dp_size`, exactly like engy-core refminer.

Rules under test:
  * dp_size is learned per serve url from /server_info (/get_server_info
    fallback) on the kv_load (heartbeat) path, refreshed every DP_PROBE_S,
    retried after DP_PROBE_RETRY_S; None for PD / non-sglang / fronted serves;
  * the rank is attached on all three lanes only for dp_size > 1;
  * no hint / dp1 / unknown dp_size -> the engine body is byte-identical to
    before; the hint itself never reaches the engine.
"""
import asyncio
import json

import pytest

from miner import tee_miner as tm

H = tm.DP_HINT_FIELD
URL = "http://x/v1"
MSGS = [{"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"}]

SSE = (b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
       b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1,'
       b'"total_tokens":4}}\n\n'
       b'data: [DONE]\n\n')


class Engine:
    """A fake sglang behind httpx.MockTransport: answers server info on
    `info_paths`, records every POST body."""

    def __init__(self, info, info_paths=("/server_info", "/get_server_info")):
        self.info = info
        self.info_paths = info_paths
        self.posted = []      # (path, body)
        self.gets = []

    def handler(self, request):
        path = request.url.path
        if request.method == "GET":
            self.gets.append(path)
            if path in self.info_paths and self.info is not None:
                return tm.httpx.Response(200, json=self.info)
            return tm.httpx.Response(404, text="not found")
        body = json.loads(request.content)
        self.posted.append((path, body))
        if path == "/v1/chat/completions":
            return tm.httpx.Response(200, content=SSE,
                                     headers={"content-type": "text/event-stream"})
        if path == "/v1/completions":
            return tm.httpx.Response(200, json={
                "choices": [{"text": "ok", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1}})
        if path == "/generate":
            return tm.httpx.Response(200, json={
                "text": "", "meta_info": {"prompt_tokens": 3,
                                          "completion_tokens": 0,
                                          "input_token_logprobs": []}})
        return tm.httpx.Response(404, text="not found")

    def bodies(self, path):
        return [b for p, b in self.posted if p == path]


def _engine(monkeypatch, info, **kw):
    eng = Engine(info, **kw)
    real = tm.httpx.AsyncClient

    def client(*a, **k):
        return real(*a, transport=tm.httpx.MockTransport(eng.handler), **k)

    monkeypatch.setattr(tm.httpx, "AsyncClient", client)
    return eng


def _serve(**kw):
    return tm.Serve([URL], "/model", 60.0, **kw)


def _chat(serve, hint=None, **extra):
    req = {"model": "deepseek-v4.1-flash", "messages": MSGS,
           "engy_request_id": "r1", **extra}
    if hint is not None:
        req[H] = hint

    async def run():
        return [x async for x in serve.stream(req)]
    return asyncio.run(run())


def _no_engy_keys(body):
    return not any(str(k).startswith("engy_") for k in body)


# ---- pure mapping (identical to engy-core refminer) ----

def test_dp_rank_for():
    assert tm.dp_rank_for(None, 4) is None
    assert tm.dp_rank_for(7, None) is None
    assert tm.dp_rank_for(7, 1) is None              # dp1: no field at all
    assert tm.dp_rank_for(7, 0) is None
    assert tm.dp_rank_for(-1, 4) is None
    assert tm.dp_rank_for(True, 4) is None
    assert tm.dp_rank_for("7", 4) is None
    assert tm.dp_rank_for(7.0, 4) is None
    assert tm.dp_rank_for(7, True) is None
    assert {tm.dp_rank_for(h, 4) for h in range(100)} == {0, 1, 2, 3}
    assert tm.dp_rank_for(2 ** 31 - 1, 8) == (2 ** 31 - 1) % 8


def test_engine_dp_size():
    assert tm.engine_dp_size({"dp_size": 4, "disaggregation_mode": "null"}) == 4
    assert tm.engine_dp_size({"dp_size": 1}) == 1
    assert tm.engine_dp_size({"dp_size": 8, "disaggregation_mode": "prefill"}) is None
    assert tm.engine_dp_size({"dp_size": 8, "disaggregation_mode": "decode"}) is None
    assert tm.engine_dp_size({"max_total_num_tokens": 5}) is None   # not sglang
    assert tm.engine_dp_size({"dp_size": "x"}) is None
    assert tm.engine_dp_size({"dp_size": 0}) is None
    assert tm.engine_dp_size(None) is None


def test_engine_dp_size_attention_dp():
    """Newer sglang: `--data-parallel-size 4 --enable-dp-attention` reports
    dp_size 1 + attn_dp_size 4 (live d41 boxes, 2026-12-10); sglang accepts
    routed_dp_rank in [0, dp_size * attn_dp_size)."""
    live = {"dp_size": 1, "attn_dp_size": 4, "enable_dp_attention": True,
            "disaggregation_mode": "null"}
    assert tm.engine_dp_size(live) == 4
    assert tm.engine_dp_size({"dp_size": 1, "attn_dp_size": 1}) == 1
    assert tm.engine_dp_size({"dp_size": 2, "attn_dp_size": None}) == 2
    assert tm.engine_dp_size({"dp_size": 1, "attn_dp_size": 4,
                              "disaggregation_mode": "decode"}) is None
    assert tm.engine_dp_size({"dp_size": 1, "attn_dp_size": "x"}) is None
    assert tm.engine_dp_size({"dp_size": 1, "attn_dp_size": 0}) is None
    assert tm.engine_dp_size({"dp_size": 1, "attn_dp_size": True}) is None
    assert tm.engine_dp_size({"attn_dp_size": 4}) is None   # no dp_size


def test_attention_dp_serve_routes(monkeypatch):
    """End to end on the live d41 /server_info shape: rank in 0..3."""
    eng = _engine(monkeypatch, {"dp_size": 1, "attn_dp_size": 4,
                                "enable_dp_attention": True,
                                "disaggregation_mode": "null"})
    s = _serve()
    asyncio.run(s.kv_load())
    assert s.dp_size == {URL: 4}
    _chat(s, 7)
    (got,) = eng.bodies("/v1/chat/completions")
    assert got["routed_dp_rank"] == 3
    assert H not in got


# ---- end to end through Serve ----

def test_dp4_routes_stably_and_strips_the_hint(monkeypatch):
    eng = _engine(monkeypatch, {"dp_size": 4, "disaggregation_mode": "null"})
    s = _serve()
    asyncio.run(s.kv_load())                       # heartbeat path learns it
    assert s.dp_size == {URL: 4}
    out = _chat(s, 7)
    _chat(s, 7)
    _chat(s, 2 ** 31 - 2)
    assert out[-1][0] == "done"
    chats = eng.bodies("/v1/chat/completions")
    assert [b["routed_dp_rank"] for b in chats] == [3, 3, (2 ** 31 - 2) % 4]
    for b in chats:
        assert 0 <= b["routed_dp_rank"] < 4
        assert H not in b and _no_engy_keys(b)


def test_hint_absent_body_is_byte_identical(monkeypatch):
    """Gateway knob off: exactly today's body, on a dp4 serve too."""
    eng = _engine(monkeypatch, {"dp_size": 4})
    s = _serve()
    asyncio.run(s.kv_load())
    _chat(s, None)
    (got,) = eng.bodies("/v1/chat/completions")
    req = {"model": "deepseek-v4.1-flash", "messages": MSGS}
    assert got == s._chat_body(req, stream=True)
    assert "routed_dp_rank" not in got


def test_unprobed_serve_sends_no_rank(monkeypatch):
    """dp_size not learned yet (no heartbeat so far): no rank, no hint."""
    eng = _engine(monkeypatch, {"dp_size": 4})
    _chat(_serve(), 7)
    (b,) = eng.bodies("/v1/chat/completions")
    assert "routed_dp_rank" not in b and H not in b


@pytest.mark.parametrize("info", [
    {"dp_size": 1, "disaggregation_mode": "null"},     # dp1
    {"dp_size": 4, "disaggregation_mode": "prefill"},  # PD prefill serve
    {"dp_size": 4, "disaggregation_mode": "decode"},   # PD decode serve
    {"max_total_num_tokens": 1000},                    # not sglang
    None,                                              # no server info at all
])
def test_no_rank_when_not_routable(monkeypatch, info):
    eng = _engine(monkeypatch, info)
    s = _serve()
    asyncio.run(s.kv_load())
    _chat(s, 7)
    (b,) = eng.bodies("/v1/chat/completions")
    assert "routed_dp_rank" not in b and H not in b


def test_fronted_serve_is_never_probed_or_routed(monkeypatch):
    """Behind sgl-router (PD: --load-urls / --health-urls) the router owns DP
    placement; even a router that reports dp_size must not get a rank."""
    eng = _engine(monkeypatch, {"dp_size": 4})
    s = _serve(load_urls=["http://p:30000", "http://d:30001"])
    asyncio.run(s.kv_load())
    assert s.dp_size == {}
    assert not any(p in ("/server_info",) for p in eng.gets)
    _chat(s, 7)
    (b,) = eng.bodies("/v1/chat/completions")
    assert "routed_dp_rank" not in b and H not in b


def test_old_sglang_get_server_info_fallback(monkeypatch):
    eng = _engine(monkeypatch, {"dp_size": 2}, info_paths=("/get_server_info",))
    s = _serve()
    asyncio.run(s.kv_load())
    assert s.dp_size == {URL: 2}
    _chat(s, 5)
    assert [b.get("routed_dp_rank") for b in eng.bodies("/v1/chat/completions")] == [1]


def test_text_and_span_lanes_also_route(monkeypatch):
    eng = _engine(monkeypatch, {"dp_size": 4})
    s = _serve()
    asyncio.run(s.kv_load())
    asyncio.run(s.complete({"model": "m", "prompt": "p", "max_tokens": 1, H: 6}))
    asyncio.run(s.complete({"model": "m", "prompt": [1, 2, 3], "max_tokens": 0,
                            "logprob_start_len": 1, H: 9}))
    (t,) = eng.bodies("/v1/completions")
    (g,) = eng.bodies("/generate")
    assert t["routed_dp_rank"] == 2 and H not in t
    assert g["routed_dp_rank"] == 1 and H not in g
    assert H not in g["sampling_params"]


def test_text_lane_without_hint_is_unchanged(monkeypatch):
    eng = _engine(monkeypatch, {"dp_size": 4})
    s = _serve()
    asyncio.run(s.kv_load())
    req = {"model": "m", "prompt": "p", "max_tokens": 1}
    asyncio.run(s.complete(dict(req)))
    (t,) = eng.bodies("/v1/completions")
    assert t == s._text_body(req)


def test_hint_reaches_serve_through_the_serve_frame(monkeypatch):
    """The SERVE frame's request is handed to Serve as-is: nothing between the
    gateway and the request path filters the hint out."""
    eng = _engine(monkeypatch, {"dp_size": 4})
    s = _serve()
    asyncio.run(s.kv_load())

    class WS:
        def __init__(self):
            self.sent = []

        async def send(self, payload):
            self.sent.append(json.loads(payload))

    ws, load = WS(), tm.Load()
    frame = {"type": tm.P.SERVE, "corr_id": "c1",
             "request": {"model": "m", "messages": MSGS,
                         "engy_request_id": "r1", H: 11}}

    async def go():
        await tm._serve_one(ws, frame, s, load)
        while load._bcast_task is not None and not load._bcast_task.done():
            await load._bcast_task
    asyncio.run(go())
    (b,) = eng.bodies("/v1/chat/completions")
    assert b["routed_dp_rank"] == 3 and H not in b
    assert any(f.get("type") == tm.P.RESPONSE for f in ws.sent)


def test_dp_size_refresh_and_retry(monkeypatch):
    """A good read is re-read every DP_PROBE_S (a serve restarted with another
    --dp-size); a failed read keeps the last value and retries after
    DP_PROBE_RETRY_S."""
    clock = [1000.0]
    monkeypatch.setattr(tm.time, "monotonic", lambda: clock[0])
    eng = _engine(monkeypatch, {"dp_size": 4})
    s = _serve()

    asyncio.run(s.kv_load())
    assert s.dp_size[URL] == 4
    eng.info = {"dp_size": 2}
    clock[0] += tm.DP_PROBE_S - 1
    asyncio.run(s.kv_load())
    assert s.dp_size[URL] == 4                     # not yet due
    clock[0] += 2
    asyncio.run(s.kv_load())
    assert s.dp_size[URL] == 2                     # refreshed

    eng.info = None                                # serve stops answering
    clock[0] += tm.DP_PROBE_S + 1
    n = len(eng.gets)
    asyncio.run(s.kv_load())
    assert s.dp_size[URL] == 2                     # failure keeps last value
    probes = [p for p in eng.gets[n:] if p in ("/server_info", "/get_server_info")]
    assert probes == ["/server_info", "/get_server_info"]

    eng.info = {"dp_size": 8}
    clock[0] += tm.DP_PROBE_RETRY_S - 1
    asyncio.run(s.kv_load())
    assert s.dp_size[URL] == 2                     # retry not yet due
    clock[0] += 2
    asyncio.run(s.kv_load())
    assert s.dp_size[URL] == 8                     # retried after 60 s


def test_probe_is_off_the_request_path(monkeypatch):
    eng = _engine(monkeypatch, {"dp_size": 4})
    _chat(_serve(), 7)
    assert not any(p in ("/server_info", "/get_server_info") for p in eng.gets)


def test_per_url_dp_size(monkeypatch):
    """Two serves on one worker: each url carries its own dp_size."""
    def handler(request):
        if request.method == "GET" and request.url.path == "/server_info":
            dp = 4 if request.url.host == "a" else 1
            return tm.httpx.Response(200, json={"dp_size": dp})
        return tm.httpx.Response(404, text="nf")

    real = tm.httpx.AsyncClient
    monkeypatch.setattr(tm.httpx, "AsyncClient", lambda *a, **k: real(
        *a, transport=tm.httpx.MockTransport(handler), **k))
    s = tm.Serve(["http://a/v1", "http://b/v1"], "/model", 60.0)
    asyncio.run(s.kv_load())
    assert s.dp_size == {"http://a/v1": 4, "http://b/v1": 1}
    req = {H: 7}
    assert s._dp_route("http://a/v1", req, {})["routed_dp_rank"] == 3
    assert s._dp_route("http://b/v1", req, {}) == {}
