import hashlib
import json
import time

import httpx
import pytest
from bittensor_wallet import Keypair

from validator import chain as chain_mod
from validator.chain import EXPECTED_OWNER_HOTKEY
from validator.state import (
    read_state, last_applied, last_submit_block, cached_weights, cached_digest,
)
from validator.schedule import BLOCK_S, RESUBMIT_BLOCKS
from validator.sync import epoch_message, MAX_RESPONSE_BYTES
from validator.validator import (
    tick, _heartbeat_age, _watchdog_check, stall_limit, healthcheck,
    _default_chain,
)

GENESIS = 1784505600
IDX = 12
END = GENESIS + 13 * 604800
NOW = float(END + 3600)
MASTER = Keypair.create_from_uri("//Alice")
BASE_BLOCK = 5000
DUE_BLOCK = BASE_BLOCK + RESUBMIT_BLOCKS          # first block a resubmit is due
INTERVAL_S = RESUBMIT_BLOCKS * BLOCK_S            # wall-clock fallback interval


def _result_json(**over):
    result = {
        "epoch_end": END, "epoch_index": IDX, "epoch_start": END - 604800,
        "miners": [], "netuid": 53, "params": {}, "v": 1,
        "weights": [["5Aaa", 65535]],
    }
    result.update(over)
    return json.dumps(result, sort_keys=True, separators=(",", ":"))


def _payload(*, weights_top_level=None):
    rj = _result_json()
    digest = hashlib.sha256(rj.encode("utf-8")).hexdigest()
    return {
        "v": 1, "netuid": 53, "epoch_index": IDX,
        "epoch_start": END - 604800, "epoch_end": END, "digest": digest,
        "result_json": rj,
        "weights": weights_top_level if weights_top_level is not None else [["5Aaa", 65535]],
        "signed_hotkey": MASTER.ss58_address,
        "signature": MASTER.sign(epoch_message(53, IDX, digest).encode()).hex(),
        "signed_at": END + 610,
    }


def _payload_with(weights):
    """A genuine payload carrying an arbitrary verified weight vector."""
    rj = json.dumps({"epoch_end": END, "epoch_index": IDX,
                     "epoch_start": END - 604800, "miners": [], "netuid": 53,
                     "params": {}, "v": 1, "weights": weights},
                    sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(rj.encode("utf-8")).hexdigest()
    return {"v": 1, "netuid": 53, "epoch_index": IDX,
            "epoch_start": END - 604800, "epoch_end": END, "digest": digest,
            "result_json": rj, "weights": weights,
            "signed_hotkey": MASTER.ss58_address,
            "signature": MASTER.sign(epoch_message(53, IDX, digest).encode()).hex(),
            "signed_at": END + 610}


def _payload_with_epoch(idx, weights):
    """A genuinely master-signed payload for an arbitrary epoch index."""
    rj = json.dumps({"epoch_end": END, "epoch_index": idx,
                     "epoch_start": END - 604800, "miners": [], "netuid": 53,
                     "params": {}, "v": 1, "weights": weights},
                    sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(rj.encode("utf-8")).hexdigest()
    return {"v": 1, "netuid": 53, "epoch_index": idx,
            "epoch_start": END - 604800, "epoch_end": END, "digest": digest,
            "result_json": rj, "weights": weights,
            "signed_hotkey": MASTER.ss58_address,
            "signature": MASTER.sign(epoch_message(53, idx, digest).encode()).hex(),
            "signed_at": END + 610}


def _cfg(tmp_path):
    return {"api": "https://engy.example", "master_hotkey": MASTER.ss58_address,
            "netuid": 53, "network": "finney",
            "wallet": "w", "wallet_hotkey": "hk", "poll_s": 300,
            "state_file": str(tmp_path / "state.json"),
            "heartbeat_file": str(tmp_path / "heartbeat.json")}


def test_the_default_chain_is_one_reused_persistent_connection():
    # When the loop does not inject a chain it must fall back to a single
    # reused ChainClient, not a fresh connection per tick — otherwise the
    # per-tick websocket leak the fix removes would come straight back through
    # the fallback path.
    a = _default_chain()
    b = _default_chain()
    assert isinstance(a, chain_mod.ChainClient)
    assert a is b


class FakeChain:
    """Stands in for validator.chain, recording what reached the chain."""

    def __init__(self, hotkeys=("5Aaa",), block=BASE_BLOCK, ok=True, open_raises=False):
        self.hotkeys = list(hotkeys)
        self.block = block
        self.ok = ok
        self.open_raises = open_raises
        self.submitted = []
        self.opens = 0

    def open_chain(self, *, network, netuid):
        self.opens += 1
        if self.open_raises:
            raise RuntimeError("subtensor unreachable")
        return chain_mod.ChainView(sub=object(), hotkeys=self.hotkeys,
                                   block=self.block)

    resolve_uids = staticmethod(chain_mod.resolve_uids)
    skipped_hotkeys = staticmethod(chain_mod.skipped_hotkeys)
    dropped_weight_share = staticmethod(chain_mod.dropped_weight_share)

    def set_weights(self, view, *, wallet, wallet_hotkey, netuid, uids, ws):
        self.submitted.append((uids, ws))
        return self.ok


def _client(payload):
    return httpx.Client(transport=httpx.MockTransport(
        lambda req: httpx.Response(200, json=payload)))


def _dead_client():
    return httpx.Client(transport=httpx.MockTransport(
        lambda req: httpx.Response(503)))


# ── submission scheduling ────────────────────────────────────────

def test_new_epoch_applies_and_records_every_state_field(tmp_path):
    cfg = _cfg(tmp_path)
    fake = FakeChain(block=BASE_BLOCK)
    assert tick(cfg, now=NOW, client=_client(_payload()), chain=fake) == "applied"
    assert fake.submitted == [([0], [65535])]
    s = read_state(cfg["state_file"])
    assert last_applied(s) == IDX
    assert last_submit_block(s) == BASE_BLOCK
    assert cached_weights(s) == [["5Aaa", 65535]]
    # The consensus digest is persisted so the liveness heartbeat can report
    # which finalized result is on chain.
    assert cached_digest(s) == _payload()["digest"]


def test_same_epoch_holds_until_the_resubmit_interval(tmp_path):
    cfg = _cfg(tmp_path)
    fake = FakeChain(block=BASE_BLOCK)
    tick(cfg, now=NOW, client=_client(_payload()), chain=fake)
    # one block short of the interval, past the pre-gate
    fake.block = DUE_BLOCK - 1
    out = tick(cfg, now=NOW + INTERVAL_S, client=_client(_payload()), chain=fake)
    assert out == "skipped:too-soon"
    assert len(fake.submitted) == 1


def test_same_epoch_resubmits_once_the_interval_has_passed(tmp_path):
    cfg = _cfg(tmp_path)
    fake = FakeChain(block=BASE_BLOCK)
    tick(cfg, now=NOW, client=_client(_payload()), chain=fake)
    fake.block = DUE_BLOCK
    out = tick(cfg, now=NOW + INTERVAL_S, client=_client(_payload()), chain=fake)
    assert out == "resubmitted"
    assert fake.submitted == [([0], [65535]), ([0], [65535])]
    s = read_state(cfg["state_file"])
    assert last_submit_block(s) == DUE_BLOCK  # advances
    assert last_applied(s) == IDX            # unchanged — same epoch


def test_the_pregate_avoids_opening_a_connection_when_clearly_too_early(tmp_path):
    cfg = _cfg(tmp_path)
    fake = FakeChain(block=BASE_BLOCK)
    tick(cfg, now=NOW, client=_client(_payload()), chain=fake)
    assert fake.opens == 1
    out = tick(cfg, now=NOW + 300, client=_client(_payload()), chain=fake)
    assert out == "skipped:too-soon"
    assert fake.opens == 1                   # no second connection


def test_a_missing_block_number_falls_back_to_the_wall_clock(tmp_path):
    cfg = _cfg(tmp_path)
    fake = FakeChain(block=None)
    assert tick(cfg, now=NOW, client=_client(_payload()), chain=fake) == "applied"
    assert last_submit_block(read_state(cfg["state_file"])) is None
    # one second short of the fallback interval
    assert tick(cfg, now=NOW + INTERVAL_S - 1, client=_client(_payload()),
                chain=fake) == "skipped:too-soon"
    assert tick(cfg, now=NOW + INTERVAL_S, client=_client(_payload()),
                chain=fake) == "resubmitted"


# ── failure containment ──────────────────────────────────────────

def test_submit_failure_advances_no_state_field(tmp_path):
    # The invariant that makes the whole schedule safe: advancing
    # last_submit_block on a failure would make the loop believe it had just
    # submitted and wait a full interval before retrying, amplifying a
    # transient chain error into 20 minutes of silence.
    cfg = _cfg(tmp_path)
    fake = FakeChain(ok=False)
    assert tick(cfg, now=NOW, client=_client(_payload()), chain=fake) == "submit-failed"
    assert read_state(cfg["state_file"]) == {}

    fake.ok = True
    assert tick(cfg, now=NOW + 1, client=_client(_payload()), chain=fake) == "applied"


def test_a_failed_resubmit_retries_on_the_next_poll_not_a_full_interval_later(tmp_path):
    cfg = _cfg(tmp_path)
    fake = FakeChain(block=BASE_BLOCK)
    tick(cfg, now=NOW, client=_client(_payload()), chain=fake)

    fake.block, fake.ok = DUE_BLOCK, False
    assert tick(cfg, now=NOW + INTERVAL_S, client=_client(_payload()),
                chain=fake) == "submit-failed"
    assert last_submit_block(read_state(cfg["state_file"])) == BASE_BLOCK  # not advanced

    # one poll later (300s, 25 blocks) the retry goes through
    fake.block, fake.ok = DUE_BLOCK + 25, True
    assert tick(cfg, now=NOW + INTERVAL_S + 300, client=_client(_payload()),
                chain=fake) == "resubmitted"


def test_an_unreachable_chain_is_contained_and_leaves_state_alone(tmp_path):
    cfg = _cfg(tmp_path)
    fake = FakeChain(open_raises=True)
    assert tick(cfg, now=NOW, client=_client(_payload()), chain=fake) == "chain-failed"
    assert read_state(cfg["state_file"]) == {}
    assert _heartbeat_age(cfg["heartbeat_file"], now=NOW) == 0.0


def test_evil_top_level_weights_never_reach_submit(tmp_path):
    # The core security property: a compromised coordination layer swaps the
    # display-only top-level `weights` field, but the daemon must submit the
    # weights extracted from the verified result_json, not the evil field.
    cfg = _cfg(tmp_path)
    fake = FakeChain(hotkeys=["5Aaa"])
    p = _payload(weights_top_level=[["5Evil", 65535]])
    out = tick(cfg, now=NOW, client=_client(p), chain=fake)
    # 5Evil is not on chain, so had the evil field been used there would be no
    # uid to submit at all — reaching "applied" proves result_json won.
    assert out == "applied"
    assert fake.submitted == [([0], [65535])]


def test_bad_signature_never_reaches_chain(tmp_path):
    p = _payload()
    p["signature"] = "00" * 64
    fake = FakeChain()
    out = tick(_cfg(tmp_path), now=NOW, client=_client(p), chain=fake)
    assert out == "rejected:signature"
    assert fake.submitted == [] and fake.opens == 0


def test_fetch_failure_is_contained(tmp_path):
    assert tick(_cfg(tmp_path), now=NOW, client=_dead_client(),
                chain=FakeChain()) == "fetch-failed"


def test_non_dict_response_is_rejected_not_raised(tmp_path):
    client = httpx.Client(transport=httpx.MockTransport(
        lambda req: httpx.Response(200, json=[1, 2, 3])))
    out = tick(_cfg(tmp_path), now=NOW, client=client, chain=FakeChain())
    assert out == "rejected:malformed"


def test_oversized_response_is_treated_as_fetch_failure(tmp_path):
    huge = b"[" + b"1" * (MAX_RESPONSE_BYTES + 1) + b"]"
    client = httpx.Client(transport=httpx.MockTransport(
        lambda req: httpx.Response(200, content=huge,
                                   headers={"content-type": "application/json"})))
    out = tick(_cfg(tmp_path), now=NOW, client=client, chain=FakeChain())
    assert out == "fetch-failed"


# ── on-chain identity check (logs, never blocks) ─────────────────

def test_an_unregistered_hotkey_is_dropped_and_logged_never_blocking(tmp_path, capsys):
    cfg = _cfg(tmp_path)
    fake = FakeChain(hotkeys=["5Aaa"])
    client = httpx.Client(transport=httpx.MockTransport(
        lambda req: httpx.Response(200, json=_payload_with(
            [["5Aaa", 40000], ["5Gone", 25535]]))))
    assert tick(cfg, now=NOW, client=client, chain=fake) == "applied"
    assert fake.submitted == [([0], [65535])]        # renormalized onto 5Aaa
    out = capsys.readouterr().out
    assert "5Gone" in out and "39.0%" in out


# ── liveness (heartbeat + watchdog) ──────────────────────────────

def test_heartbeat_is_written_on_every_outcome_not_just_applied(tmp_path):
    # The state file only moves when a submission lands, so it is useless as a
    # liveness signal. The heartbeat must advance on every tick, including the
    # ones that skip, reject, or fail.
    cfg = _cfg(tmp_path)
    hb = cfg["heartbeat_file"]

    tick(cfg, now=NOW, client=_client(_payload()), chain=FakeChain())
    assert _heartbeat_age(hb, now=NOW) == 0.0

    # a skipped tick 100s later still proves the loop is alive
    tick(cfg, now=NOW + 100, client=_client(_payload()), chain=FakeChain())
    assert _heartbeat_age(hb, now=NOW + 100) == 0.0

    # ...and a fetch failure too
    tick(cfg, now=NOW + 200, client=_dead_client(), chain=FakeChain())
    assert _heartbeat_age(hb, now=NOW + 200) == 0.0


def test_heartbeat_age_grows_when_the_loop_stops_ticking(tmp_path):
    cfg = _cfg(tmp_path)
    tick(cfg, now=NOW, client=_client(_payload()), chain=FakeChain())
    assert _heartbeat_age(cfg["heartbeat_file"], now=NOW + 3600) == 3600.0


def test_missing_or_corrupt_heartbeat_reads_as_unknown(tmp_path):
    assert _heartbeat_age(str(tmp_path / "nope"), now=NOW) is None
    corrupt = tmp_path / "hb"
    corrupt.write_text("not json")
    assert _heartbeat_age(str(corrupt), now=NOW) is None


def test_stall_limit_leaves_room_for_a_slow_tick(tmp_path):
    # A tick that is merely slow (chain submit retrying) must not trip the
    # watchdog — only a loop that has missed several polls in a row.
    assert stall_limit(600) > 600
    assert stall_limit(600) == 1800
    # a very short poll interval still gets an absolute floor
    assert stall_limit(10) == 900


def test_watchdog_exits_only_after_the_stall_limit(tmp_path):
    cfg = _cfg(tmp_path)
    hb = cfg["heartbeat_file"]
    tick(cfg, now=NOW, client=_client(_payload()), chain=FakeChain())

    exits = []
    # healthy: one poll interval later, well inside the limit
    _watchdog_check(hb, poll_s=600, now=NOW + 600, exit_fn=lambda code: exits.append(code))
    assert exits == []
    # wedged: past the stall limit → force a non-zero exit so the container
    # restart policy can recover it
    _watchdog_check(hb, poll_s=600, now=NOW + 1801, exit_fn=lambda code: exits.append(code))
    assert exits == [1]


def test_watchdog_ignores_a_missing_heartbeat_at_startup(tmp_path):
    # before the first tick completes there is no heartbeat; that is not a stall
    exits = []
    _watchdog_check(str(tmp_path / "nope"), poll_s=600, now=NOW,
                    exit_fn=lambda code: exits.append(code))
    assert exits == []


def test_healthcheck_exits_nonzero_on_a_stale_heartbeat(tmp_path, monkeypatch, capsys):
    hb = tmp_path / "heartbeat.json"
    monkeypatch.setenv("ENGY_SN53_API", "https://engy.example")
    monkeypatch.setenv("ENGY_SN53_MASTER_HOTKEY", MASTER.ss58_address)
    monkeypatch.setenv("ENGY_SN53_WALLET", "w")
    monkeypatch.setenv("ENGY_SN53_WALLET_HOTKEY", "hk")
    monkeypatch.setenv("ENGY_SN53_HEARTBEAT_FILE", str(hb))
    monkeypatch.setenv("ENGY_SN53_POLL_S", "600")

    # no heartbeat yet → unhealthy
    with pytest.raises(SystemExit) as e:
        healthcheck()
    assert e.value.code != 0

    hb.write_text(json.dumps({"ts": time.time()}))
    healthcheck()  # fresh → exits normally
    assert "ok" in capsys.readouterr().out

    hb.write_text(json.dumps({"ts": time.time() - 5000}))
    with pytest.raises(SystemExit) as e:
        healthcheck()
    assert e.value.code != 0


# ── provider-outage fallback ─────────────────────────────────────

def test_a_provider_outage_keeps_resubmitting_the_cached_vector(tmp_path):
    # Without this the validator goes silent through the outage and passes
    # activity_cutoff, dropping out of consensus for the rest of the epoch.
    cfg = _cfg(tmp_path)
    fake = FakeChain(block=BASE_BLOCK)
    tick(cfg, now=NOW, client=_client(_payload()), chain=fake)

    fake.block = DUE_BLOCK
    out = tick(cfg, now=NOW + INTERVAL_S, client=_dead_client(), chain=fake)
    assert out == "resubmitted:cached"
    assert fake.submitted == [([0], [65535]), ([0], [65535])]
    assert last_submit_block(read_state(cfg["state_file"])) == DUE_BLOCK


def test_the_cache_still_respects_the_resubmit_interval(tmp_path):
    cfg = _cfg(tmp_path)
    fake = FakeChain(block=BASE_BLOCK)
    tick(cfg, now=NOW, client=_client(_payload()), chain=fake)
    fake.block = DUE_BLOCK - 1
    assert tick(cfg, now=NOW + INTERVAL_S, client=_dead_client(),
                chain=fake) == "skipped:too-soon"
    assert len(fake.submitted) == 1


def test_epoch_rollover_is_no_longer_a_special_window(tmp_path):
    # This used to be a hazard: after a new epoch opened but before the
    # provider published it, the served payload was rejected as stale and the
    # validator went silent. With no epoch awareness there is no rollover
    # window at all — the same payload simply resubmits on schedule, however
    # much wall-clock time has passed.
    cfg = _cfg(tmp_path)
    fake = FakeChain(block=BASE_BLOCK)
    tick(cfg, now=NOW, client=_client(_payload()), chain=fake)

    fake.block = DUE_BLOCK
    much_later = NOW + 30 * 86400
    assert tick(cfg, now=much_later, client=_client(_payload()),
                chain=fake) == "resubmitted"
    assert len(fake.submitted) == 2


def test_a_replayed_older_epoch_never_reaches_the_chain(tmp_path):
    # Verification applies no freshness test, so this validator's own state is
    # what stands between a genuinely-signed old payload and the chain.
    # Nothing here consults a clock or a notion of "current epoch" — only what
    # this validator has already applied.
    cfg = _cfg(tmp_path)
    fake = FakeChain(block=BASE_BLOCK)
    tick(cfg, now=NOW, client=_client(_payload()), chain=fake)      # applies IDX
    assert len(fake.submitted) == 1
    landed = fake.submitted[0]

    older = _payload_with_epoch(IDX - 1, [["5Evil", 65535]])
    fake.block = DUE_BLOCK
    out = tick(cfg, now=NOW + INTERVAL_S, client=_client(older), chain=fake)
    # The old vector is not used. What goes out is the one already on chain.
    assert out == "resubmitted:cached"
    assert fake.submitted[1:] == [landed]
    assert last_applied(read_state(cfg["state_file"])) == IDX      # unmoved


def test_being_served_an_older_epoch_does_not_take_the_validator_off_chain(tmp_path):
    # A verified payload older than the applied epoch used to be returned as a
    # success, so every tick ended in `skipped:too-soon` and nothing was ever
    # submitted again: last_update aged past activity_cutoff and the validator
    # fell out of consensus. Replaying an old payload did more damage than
    # serving nothing, because a failed fetch falls back to the cache. It is
    # now the same fallback.
    cfg = _cfg(tmp_path)
    fake = FakeChain(block=BASE_BLOCK)
    tick(cfg, now=NOW, client=_client(_payload()), chain=fake)      # applies IDX
    landed = fake.submitted[0]

    older = _payload_with_epoch(IDX - 1, [["5Evil", 65535]])
    for n in range(1, 51):               # 50 intervals = 6000 blocks > cutoff
        fake.block = BASE_BLOCK + n * (DUE_BLOCK - BASE_BLOCK)
        out = tick(cfg, now=NOW + n * INTERVAL_S, client=_client(older),
                   chain=fake)
        assert out == "resubmitted:cached", n
    state = read_state(cfg["state_file"])
    assert fake.submitted == [landed] * 51          # never the replayed vector
    assert last_submit_block(state) == fake.block   # the anchor kept moving
    assert last_applied(state) == IDX


def test_a_newer_epoch_still_applies_after_older_ones_were_served(tmp_path):
    cfg = _cfg(tmp_path)
    fake = FakeChain(block=BASE_BLOCK)
    tick(cfg, now=NOW, client=_client(_payload()), chain=fake)
    older = _payload_with_epoch(IDX - 1, [["5Evil", 65535]])
    fake.block = DUE_BLOCK
    tick(cfg, now=NOW + INTERVAL_S, client=_client(older), chain=fake)

    newer = _payload_with_epoch(IDX + 1, [["5Aaa", 65535]])
    assert tick(cfg, now=NOW + INTERVAL_S + 1, client=_client(newer),
                chain=fake) == "applied"
    assert last_applied(read_state(cfg["state_file"])) == IDX + 1


@pytest.mark.parametrize("body", [
    b'{"v": 1, "netuid": 53, "result_json": "\\ud800"}',   # lone surrogate
    b"[" * 200_000 + b"]" * 200_000,                        # absurd nesting
])
def test_an_unparseable_payload_falls_back_to_the_cache(tmp_path, body):
    # Both of these used to raise out of the tick instead of reaching the
    # cache fallback, which stalls a validator just as a stale payload did.
    cfg = _cfg(tmp_path)
    fake = FakeChain(block=BASE_BLOCK)
    tick(cfg, now=NOW, client=_client(_payload()), chain=fake)
    landed = fake.submitted[0]

    bad = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, content=body)))
    fake.block = DUE_BLOCK
    assert tick(cfg, now=NOW + INTERVAL_S, client=bad,
                chain=fake) == "resubmitted:cached"
    assert fake.submitted[1:] == [landed]


def test_no_cache_and_no_payload_submits_nothing(tmp_path):
    cfg = _cfg(tmp_path)
    fake = FakeChain()
    assert tick(cfg, now=NOW, client=_dead_client(), chain=fake) == "fetch-failed"
    assert fake.submitted == [] and fake.opens == 0


def test_a_recovered_provider_takes_over_from_the_cache(tmp_path):
    cfg = _cfg(tmp_path)
    fake = FakeChain(block=BASE_BLOCK)
    tick(cfg, now=NOW, client=_client(_payload()), chain=fake)
    fake.block = DUE_BLOCK
    tick(cfg, now=NOW + INTERVAL_S, client=_dead_client(), chain=fake)

    # next epoch publishes: the fresh vector wins and applies immediately
    nxt = NOW + 604800
    p = _payload_with([["5Bbb", 65535]])
    p["epoch_index"] = IDX + 1
    rj = json.loads(p["result_json"]); rj["epoch_index"] = IDX + 1
    p["result_json"] = json.dumps(rj, sort_keys=True, separators=(",", ":"))
    p["digest"] = hashlib.sha256(p["result_json"].encode()).hexdigest()
    p["signature"] = MASTER.sign(epoch_message(53, IDX + 1, p["digest"]).encode()).hex()

    fake.hotkeys = ["5Aaa", "5Bbb"]
    assert tick(cfg, now=nxt, client=_client(p), chain=fake) == "applied"
    s = read_state(cfg["state_file"])
    assert last_applied(s) == IDX + 1
    assert cached_weights(s) == [["5Bbb", 65535]]


def test_a_corrupt_cache_is_not_submitted(tmp_path):
    cfg = _cfg(tmp_path)
    with open(cfg["state_file"], "w") as f:
        json.dump({"last_applied": IDX, "last_submit_block": BASE_BLOCK,
                   "last_submit_ts": NOW, "cached_weights": "garbage"}, f)
    fake = FakeChain(block=DUE_BLOCK)
    assert tick(cfg, now=NOW + INTERVAL_S, client=_dead_client(),
                chain=fake) == "fetch-failed"
    assert fake.submitted == []


def test_poll_default_leaves_room_under_the_resubmit_interval(monkeypatch):
    # POLL_S drives resubmit scheduling, so it must stay well below the
    # interval or precision is lost to poll granularity.
    from validator.schedule import BLOCK_S, RESUBMIT_BLOCKS
    from validator.validator import load_config
    monkeypatch.setenv("ENGY_SN53_API", "https://engy.example")
    monkeypatch.setenv("ENGY_SN53_MASTER_HOTKEY", MASTER.ss58_address)
    monkeypatch.setenv("ENGY_SN53_WALLET", "w")
    monkeypatch.setenv("ENGY_SN53_WALLET_HOTKEY", "hk")
    monkeypatch.delenv("ENGY_SN53_POLL_S", raising=False)
    poll = load_config()["poll_s"]
    assert poll == 300
    assert poll * 4 <= RESUBMIT_BLOCKS * BLOCK_S


def test_resubmit_interval_is_overridable_for_a_higher_weights_rate_limit(tmp_path, monkeypatch):
    # A subnet whose weights_rate_limit exceeds 100 would refuse every
    # submission at the default cadence, so the interval must be raisable.
    from validator.validator import load_config
    monkeypatch.setenv("ENGY_SN53_API", "https://engy.example")
    monkeypatch.setenv("ENGY_SN53_MASTER_HOTKEY", MASTER.ss58_address)
    monkeypatch.setenv("ENGY_SN53_WALLET", "w")
    monkeypatch.setenv("ENGY_SN53_WALLET_HOTKEY", "hk")
    monkeypatch.setenv("ENGY_SN53_RESUBMIT_BLOCKS", "500")
    assert load_config()["resubmit_blocks"] == 500

    cfg = _cfg(tmp_path) | {"resubmit_blocks": 500}
    fake = FakeChain(block=BASE_BLOCK)
    tick(cfg, now=NOW, client=_client(_payload()), chain=fake)
    # the default interval would have been enough; 500 is not yet reached
    fake.block = BASE_BLOCK + RESUBMIT_BLOCKS
    assert tick(cfg, now=NOW + 6000, client=_client(_payload()),
                chain=fake) == "skipped:too-soon"
    fake.block = BASE_BLOCK + 500
    assert tick(cfg, now=NOW + 6000, client=_client(_payload()),
                chain=fake) == "resubmitted"


# ── burn target tripwire ─────────────────────────────────────────

def test_an_unexpected_burn_target_warns_but_still_submits(tmp_path, capsys):
    # A tripwire for provider misconfiguration, not a gate. Blocking here
    # would take every third-party validator offline the moment subnet
    # ownership legitimately changed hands.
    cfg = _cfg(tmp_path)
    fake = FakeChain(hotkeys=["5Stranger"])
    client = httpx.Client(transport=httpx.MockTransport(
        lambda req: httpx.Response(200, json=_payload_with([["5Stranger", 65535]]))))
    assert tick(cfg, now=NOW, client=client, chain=fake) == "applied"
    assert fake.submitted == [([0], [65535])]
    out = capsys.readouterr().out
    assert "5Stranger" in out and "owner" in out.lower()


def test_a_burn_to_the_signing_key_is_not_flagged(tmp_path, capsys):
    # On netuid 53 the master key that signs epoch results is also the chain's
    # SubnetOwnerHotkey, so a burn landing there is correct, not a
    # misconfiguration. 0.4.2 asserted the opposite and warned on every burn
    # epoch; a tripwire that fires on the normal case teaches operators to
    # ignore it, which is worse than not having one.
    signing_key = "5DXSBCCKH5ENuyHFNaAvtaMfbhEEWpjSJB4rzc4mJfsc1uvJ"
    assert signing_key == EXPECTED_OWNER_HOTKEY
    cfg = _cfg(tmp_path)
    fake = FakeChain(hotkeys=["5Filler", signing_key])
    client = _client(_payload_with([[signing_key, 65535]]))
    assert tick(cfg, now=NOW, client=client, chain=fake) == "applied"
    assert fake.submitted == [([1], [65535])]
    assert "expected owner" not in capsys.readouterr().out


def test_the_expected_burn_target_is_not_flagged(tmp_path, capsys):
    cfg = _cfg(tmp_path)
    fake = FakeChain(hotkeys=[EXPECTED_OWNER_HOTKEY])
    client = httpx.Client(transport=httpx.MockTransport(
        lambda req: httpx.Response(200, json=_payload_with(
            [[EXPECTED_OWNER_HOTKEY, 65535]]))))
    assert tick(cfg, now=NOW, client=client, chain=fake) == "applied"
    assert "unexpected" not in capsys.readouterr().out.lower()


def test_a_real_distribution_is_never_flagged_as_a_burn(tmp_path, capsys):
    cfg = _cfg(tmp_path)
    fake = FakeChain(hotkeys=["5A", "5B"])
    client = httpx.Client(transport=httpx.MockTransport(
        lambda req: httpx.Response(200, json=_payload_with(
            [["5A", 40000], ["5B", 25535]]))))
    assert tick(cfg, now=NOW, client=client, chain=fake) == "applied"
    assert "owner" not in capsys.readouterr().out.lower()


def test_a_fully_unregistered_vector_names_its_likely_cause(tmp_path, capsys):
    # The failure a misconfigured owner_hotkey actually produces: the burn
    # target is not on chain, resolve_uids drops it, and nothing is submitted.
    # This used to be indistinguishable from a chain error in the logs.
    # Nothing reaches the chain here only because no standby is available
    # either — no cache, and the owner hotkey is not registered.
    cfg = _cfg(tmp_path)
    fake = FakeChain(hotkeys=["5SomeoneElse"])
    client = httpx.Client(transport=httpx.MockTransport(
        lambda req: httpx.Response(200, json=_payload_with([["5Ghost", 65535]]))))
    assert tick(cfg, now=NOW, client=client, chain=fake) == "submit-failed"
    assert fake.submitted == []
    out = capsys.readouterr().out
    assert "5Ghost" in out and "owner_hotkey" in out


# ── standby: staying on chain when the payload lands nothing ─────
#
# A verified payload whose hotkeys are all unregistered used to submit nothing
# at all, which costs consensus membership once last_update passes
# activity_cutoff — the exact outcome the resubmit machinery exists to avoid.

def test_an_unlandable_payload_falls_back_to_the_cached_vector(tmp_path):
    cfg = _cfg(tmp_path)
    fake = FakeChain(hotkeys=["5Aaa"], block=BASE_BLOCK)
    assert tick(cfg, now=NOW, client=_client(_payload()), chain=fake) == "applied"

    # Same epoch, but the provider now points the whole vector at a hotkey
    # that is not on chain. The last vector we actually landed still is.
    fake.block = DUE_BLOCK
    client = _client(_payload_with([["5Ghost", 65535]]))
    out = tick(cfg, now=NOW + INTERVAL_S, client=client, chain=fake)
    assert out == "standby:cached"
    assert fake.submitted == [([0], [65535]), ([0], [65535])]


def test_an_unlandable_payload_with_no_cache_burns_to_the_owner(tmp_path):
    # Nothing has ever been landed, so there is no cache to fall back on.
    # Burning to the owner keeps this validator inside activity_cutoff.
    cfg = _cfg(tmp_path)
    fake = FakeChain(hotkeys=["5SomeoneElse", EXPECTED_OWNER_HOTKEY])
    client = _client(_payload_with([["5Ghost", 65535]]))
    assert tick(cfg, now=NOW, client=client, chain=fake) == "standby:burn"
    assert fake.submitted == [([1], [65535])]


def test_a_cache_that_no_longer_lands_falls_through_to_the_burn(tmp_path):
    # The cached vector's miner deregistered, so the cache is as unlandable as
    # the payload. Fall through rather than treat "we have a cache" as success.
    cfg = _cfg(tmp_path)
    fake = FakeChain(hotkeys=["5Aaa"], block=BASE_BLOCK)
    tick(cfg, now=NOW, client=_client(_payload()), chain=fake)

    fake.hotkeys = [EXPECTED_OWNER_HOTKEY]
    fake.block = DUE_BLOCK
    client = _client(_payload_with([["5Ghost", 65535]]))
    out = tick(cfg, now=NOW + INTERVAL_S, client=client, chain=fake)
    assert out == "standby:burn"
    assert fake.submitted[-1] == ([0], [65535])


def test_a_standby_submission_anchors_the_resubmit_interval(tmp_path):
    # Standby is a submission like any other: it must move the rate-limit
    # anchor, or the next poll would submit again 5 minutes later.
    cfg = _cfg(tmp_path)
    fake = FakeChain(hotkeys=[EXPECTED_OWNER_HOTKEY], block=BASE_BLOCK)
    client = _client(_payload_with([["5Ghost", 65535]]))
    assert tick(cfg, now=NOW, client=client, chain=fake) == "standby:burn"

    fake.block = BASE_BLOCK + 1
    out = tick(cfg, now=NOW + 300, client=_client(_payload_with([["5Ghost", 65535]])),
               chain=fake)
    assert out == "skipped:too-soon"
    assert len(fake.submitted) == 1


def test_a_standby_burn_is_not_cached_as_this_epoch_s_weights(tmp_path):
    # The burn is a liveness stopgap, not the epoch's result. Caching it would
    # let a later provider outage resubmit the burn as if it were scored.
    cfg = _cfg(tmp_path)
    fake = FakeChain(hotkeys=["5Aaa"], block=BASE_BLOCK)
    tick(cfg, now=NOW, client=_client(_payload()), chain=fake)

    # 5Aaa deregisters, so the cache no longer lands and the burn fires.
    fake.hotkeys = [EXPECTED_OWNER_HOTKEY]
    fake.block = DUE_BLOCK
    out = tick(cfg, now=NOW + INTERVAL_S,
               client=_client(_payload_with([["5Ghost", 65535]])), chain=fake)
    assert out == "standby:burn"
    s = read_state(cfg["state_file"])
    # The digest travels with the cached vector: a standby leaves both at the
    # last genuinely scored epoch, never the burn.
    assert cached_weights(s) == [["5Aaa", 65535]]
    assert cached_digest(s) == _payload()["digest"]


# ── configuration surface ────────────────────────────────────────

def _clear_env(monkeypatch):
    for k in ("ENGY_SN53_API", "ENGY_SN53_MASTER_HOTKEY", "ENGY_SN53_WALLET",
              "ENGY_SN53_WALLET_HOTKEY", "ENGY_SN53_POLL_S",
              "ENGY_SN53_RESUBMIT_BLOCKS", "ENGY_SN53_NETUID"):
        monkeypatch.delenv(k, raising=False)


def test_protocol_constants_need_no_configuration(monkeypatch):
    # An operator should not have to know the provider URL or the master
    # hotkey: both are protocol facts, identical for everyone on the subnet.
    from validator.validator import DEFAULT_API, DEFAULT_MASTER_HOTKEY, load_config
    _clear_env(monkeypatch)
    monkeypatch.setenv("ENGY_SN53_WALLET", "my-coldkey")
    monkeypatch.setenv("ENGY_SN53_WALLET_HOTKEY", "my-hotkey")
    cfg = load_config()
    assert cfg["api"] == DEFAULT_API == "https://provider.engy.ai"
    assert cfg["master_hotkey"] == DEFAULT_MASTER_HOTKEY
    assert DEFAULT_MASTER_HOTKEY == "5DXSBCCKH5ENuyHFNaAvtaMfbhEEWpjSJB4rzc4mJfsc1uvJ"


def test_the_wallet_is_the_only_thing_an_operator_must_supply(monkeypatch):
    # Wallet names identify THIS operator's keys. Defaulting them would let a
    # misconfigured validator sign with whatever wallet happens to be called
    # "default" — a different key than intended, discovered on chain.
    from validator.validator import load_config
    _clear_env(monkeypatch)
    with pytest.raises(SystemExit) as e:
        load_config()
    assert "ENGY_SN53_WALLET" in str(e.value)

    monkeypatch.setenv("ENGY_SN53_WALLET", "my-coldkey")
    with pytest.raises(SystemExit) as e:
        load_config()
    assert "ENGY_SN53_WALLET_HOTKEY" in str(e.value)

    monkeypatch.setenv("ENGY_SN53_WALLET_HOTKEY", "my-hotkey")
    cfg = load_config()
    assert cfg["wallet"] == "my-coldkey" and cfg["wallet_hotkey"] == "my-hotkey"


def test_the_protocol_defaults_stay_overridable_for_staging(monkeypatch):
    from validator.validator import load_config
    _clear_env(monkeypatch)
    monkeypatch.setenv("ENGY_SN53_WALLET", "w")
    monkeypatch.setenv("ENGY_SN53_WALLET_HOTKEY", "hk")
    monkeypatch.setenv("ENGY_SN53_API", "https://provider.teby.ai")
    monkeypatch.setenv("ENGY_SN53_MASTER_HOTKEY", "5Staging")
    cfg = load_config()
    assert cfg["api"] == "https://provider.teby.ai"
    assert cfg["master_hotkey"] == "5Staging"


# ── operator-visible liveness ────────────────────────────────────

def _outcomes_with_output(tmp_path, capsys):
    """Every tick outcome, paired with whether it printed anything."""
    seen = {}

    def run(label, cfg, **kw):
        capsys.readouterr()                       # drop prior output
        out = tick(cfg, **kw)
        seen[out] = capsys.readouterr().out.strip()
        return out

    cfg = _cfg(tmp_path)
    fake = FakeChain(block=BASE_BLOCK)
    run("applied", cfg, now=NOW, client=_client(_payload()), chain=fake)
    run("pregate", cfg, now=NOW + 60, client=_client(_payload()), chain=fake)
    fake.block = DUE_BLOCK - 1
    run("blockskip", cfg, now=NOW + INTERVAL_S, client=_client(_payload()), chain=fake)
    fake.block = DUE_BLOCK
    run("resubmit", cfg, now=NOW + INTERVAL_S, client=_client(_payload()), chain=fake)
    fake.block = DUE_BLOCK + RESUBMIT_BLOCKS
    run("cached", cfg, now=NOW + 2 * INTERVAL_S, client=_dead_client(), chain=fake)
    run("fetchfail", _cfg(tmp_path / "b"), now=NOW, client=_dead_client(), chain=FakeChain())
    run("chainfail", _cfg(tmp_path / "c"), now=NOW, client=_client(_payload()),
        chain=FakeChain(open_raises=True))
    run("submitfail", _cfg(tmp_path / "d"), now=NOW, client=_client(_payload()),
        chain=FakeChain(ok=False))
    return seen


def test_every_tick_outcome_says_something(tmp_path, capsys):
    # A validator operator's only continuous signal is the log. With a 300s
    # poll and a ~24min resubmit interval, four ticks in five legitimately
    # skip — so if skipping is silent, a healthy validator and a wedged one
    # look identical to anyone tailing the logs.
    seen = _outcomes_with_output(tmp_path, capsys)
    silent = sorted(k for k, v in seen.items() if not v)
    assert silent == [], f"these outcomes print nothing: {silent}"


def test_a_skipped_tick_says_when_it_will_act(tmp_path, capsys):
    # "Alive" is not enough on its own; the line should also show the loop
    # knows what it is waiting for.
    cfg = _cfg(tmp_path)
    fake = FakeChain(block=BASE_BLOCK)
    tick(cfg, now=NOW, client=_client(_payload()), chain=fake)

    capsys.readouterr()
    fake.block = DUE_BLOCK - 20
    assert tick(cfg, now=NOW + INTERVAL_S, client=_client(_payload()),
                chain=fake) == "skipped:too-soon"
    out = capsys.readouterr().out
    assert str(IDX) in out and "20" in out    # epoch, and blocks still to wait


# --- an applied epoch with no cached vector (the earlier submit was a standby) ---

def _burn_then(tmp_path):
    """A validator whose only submission so far was a standby burn: the anchor
    says epoch IDX is applied, and there is no cached vector."""
    cfg = _cfg(tmp_path)
    fake = FakeChain(hotkeys=["5SomeoneElse", EXPECTED_OWNER_HOTKEY])
    client = _client(_payload_with([["5Ghost", 65535]]))
    assert tick(cfg, now=NOW, client=client, chain=fake) == "standby:burn"
    s = read_state(cfg["state_file"])
    assert last_applied(s) == IDX and cached_weights(s) is None
    return cfg, fake


def test_an_older_epoch_with_no_cache_still_keeps_the_validator_on_chain(tmp_path):
    # Stale payload + applied epoch + no cache used to return the failure on
    # every tick without contacting the chain, so last_update aged out.
    cfg, fake = _burn_then(tmp_path)
    older = _payload_with_epoch(IDX - 1, [["5Evil", 65535]])
    fake.block = DUE_BLOCK
    out = tick(cfg, now=NOW + INTERVAL_S, client=_client(older), chain=fake)
    assert out == "standby:burn"
    assert fake.submitted == [([1], [65535]), ([1], [65535])]   # never 5Evil
    s = read_state(cfg["state_file"])
    assert last_applied(s) == IDX and cached_weights(s) is None


def test_a_failed_fetch_with_no_cache_still_keeps_the_validator_on_chain(tmp_path):
    cfg, fake = _burn_then(tmp_path)
    fake.block = DUE_BLOCK
    out = tick(cfg, now=NOW + INTERVAL_S, client=_dead_client(), chain=fake)
    assert out == "standby:burn"
    assert len(fake.submitted) == 2


def test_the_no_cache_standby_respects_the_resubmit_interval(tmp_path):
    cfg, fake = _burn_then(tmp_path)
    older = _payload_with_epoch(IDX - 1, [["5Evil", 65535]])
    fake.block = DUE_BLOCK - 1
    assert tick(cfg, now=NOW + 60, client=_client(older),
                chain=fake) == "skipped:too-soon"
    assert len(fake.submitted) == 1


def test_no_cache_and_no_burn_target_reports_why_there_was_no_payload(tmp_path):
    cfg, fake = _burn_then(tmp_path)
    fake.hotkeys = ["5SomeoneElse"]             # the owner is not on chain
    fake.block = DUE_BLOCK
    older = _payload_with_epoch(IDX - 1, [["5Evil", 65535]])
    out = tick(cfg, now=NOW + INTERVAL_S, client=_client(older), chain=fake)
    assert out == f"rejected:stale-epoch:{IDX - 1}"
    assert len(fake.submitted) == 1
