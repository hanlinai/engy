r"""engy tee_miner — the gateway leg for a TEE-attested worker.

A single self-contained module. It dials the engy gateway, and for every request
the gateway routes to it, streams the generation from a local OpenAI-compatible
serve (sglang / vLLM) back over the same connection.

  gateway ──(N websocket legs, one per gateway worker)──► tee_miner
                                                             │  stream from the local serve
                                                             └► chunk… chunk… response

Identity, read from the environment automatically:

  ENGY_MINER_KEY    the operator key this worker registers under (required)
  ENGY_WORKER_NAME  this machine's name among the workers sharing one key

Configuration:

  ENGY_GW_URL          gateway doors, `primary[,primary..][|backup[,backup..]]`
                       (default wss://lb.engy.ai/gw,wss://api.engy.ai/gw: half
                       the legs on each, in an order shuffled per worker).
                       Legs live on the primaries, spread evenly when there are
                       several. A door that fails to open twice in a row is
                       benched and its legs dial the next primary, then any
                       backup, meanwhile. A backup carries nothing until then.
                       A single URL behaves as it always has.
  ENGY_MODEL           model name to advertise  (default glm-5.2)
  ENGY_SERVE_URL       local serve base url, comma-separated for several
                                                (default http://127.0.0.1:8000)
  ENGY_SERVED_MODEL    the serve's --served-model-name, if it differs
  ENGY_CHECKPOINT      checkpoint dir, for the model_root identity only
  ENGY_MAX_INFLIGHT    concurrent requests this worker accepts (default 32)
  ENGY_CONTEXT_LENGTH  advertised context window
  ENGY_READ_TIMEOUT    upstream read timeout, seconds (default 1800)
  ENGY_GPUS / ENGY_PARALLELISM / ENGY_REGION   hardware descriptors

Run:

  python tee_miner.py                       # everything from the environment
  python tee_miner.py --serve-url http://127.0.0.1:8000 --model glm-5.2

Only `websockets` and `httpx` are required beyond the standard library.
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import hashlib
import json
import os
import random
import re
import socket
import subprocess
import sys
import time
import uuid

import httpx
import websockets


def _file_version(path=__file__) -> str | None:
    """First 12 hex of sha256 over the bytes of the running miner file.

    This is the identity the fleet pins to (miner/RELEASE.json `sha256`), so
    the gateway can show exactly which build every worker runs. Hashing the
    file rather than stamping a constant means hand-copied or backported
    copies report what they really are. Never fatal."""
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]
    except OSError:
        return None


MINER_VERSION = _file_version()


# --------------------------------------------------------------- wire protocol
# Inlined so this file stands alone. Mirrors engy/pool/protocol.py; frames are
# plain JSON dicts keyed by "type".
class P:
    # miner -> gateway
    HELLO = "hello"
    CHUNK = "chunk"            # streaming delta, before the terminal RESPONSE
    RESPONSE = "response"      # terminal frame, exactly one per SERVE
    HEARTBEAT = "heartbeat"
    # gateway -> miner
    ADMIT = "admit"
    DENY = "deny"
    SERVE = "serve"
    CANCEL = "cancel"          # buyer is gone; stop generating for it now
    PING = "ping"
    RECONNECT = "reconnect"    # gateway draining for deploy; re-dial now

    @staticmethod
    def hello(miner_key, model, model_root, hw=None, capacity=None,
              worker_name="", worker_id=None, miner_version=None):
        f = {"type": P.HELLO, "miner_key": miner_key, "model": model,
             "model_root": model_root, "hw": hw or {}, "versions": {},
             "capacity": capacity or {}, "worker_name": worker_name}
        if worker_id:
            f["worker_id"] = worker_id
        if miner_version:          # optional: gateways that predate it ignore it
            f["miner_version"] = miner_version
        return f

    @staticmethod
    def heartbeat(inflight=0, idle_seconds=0.0, capacity=None, kv=None):
        f = {"type": P.HEARTBEAT, "inflight": inflight,
             "idle_seconds": idle_seconds}
        if capacity:
            f["capacity"] = capacity
        if kv is not None:                 # live KV-cache pressure (optional)
            f["kv"] = kv
        return f

    @staticmethod
    def chunk(corr_id, delta=None, logprobs=None, usage=None):
        # usage: FIRST chunk only, optional -- the prompt side fixed at prefill
        # ({"prompt_tokens", "prompt_tokens_details": {"cached_tokens"}}); the
        # gateway turns it into exact Msh-Usage-Cache-Write-* stream headers.
        # Older gateways ignore the key.
        f = {"type": P.CHUNK, "corr_id": corr_id, "delta": delta or {}}
        if logprobs is not None:
            f["logprobs"] = logprobs
        if usage is not None:
            f["usage"] = usage
        return f

    @staticmethod
    def response(corr_id, request_id, commitment, output=None, error=None):
        f = {"type": P.RESPONSE, "corr_id": corr_id, "request_id": request_id,
             "commitment": commitment, "output": output or {}}
        if error:
            f["error"] = error
        return f


# sglang reports a payload IT could not decode as 500, but a truncated base64
# image is the BUYER's bytes, not a fault of this worker: the same request fails
# the same way on every miner. Relaying it as 500 makes the gateway emit an
# opaque 502, hides the real cause from the buyer, and charges the miss to our
# HTTP success rate at the 99% qualification gate. Narrow on purpose -- only
# messages that can originate in the request body are re-labelled, so a genuine
# engine fault still surfaces as the upstream failure it is.
_CLIENT_PAYLOAD_500 = (
    "while loading image data",
    "while loading data imagedata(",
    "while loading data audiodata(",
    "while loading data videodata(",
    "broken data stream when reading image file",
    "cannot identify image file",
)


def _client_facing_status(status: int, detail: str) -> int:
    if status == 500 and any(p in detail.lower() for p in _CLIENT_PAYLOAD_500):
        return 400
    return status


class ServeError(RuntimeError):
    """A non-2xx from the local serve, keeping the status for the gateway.

    The gateway honours a 4xx in the error frame and relays it verbatim, so a
    request the BUYER malformed (empty messages, top_p=2.0) comes back as that
    4xx instead of a generic 502 that reads as our fault -- and, more to the
    point, stops counting against the worker's HTTP success rate at the
    qualification gate.
    """

    def __init__(self, status: int, detail: str):
        super().__init__(f"serve {status}: {detail}")
        self.status = status


def _env(key, default=None):
    v = os.environ.get(key)
    return v if v not in (None, "") else default


# How long a drained leg keeps playing out work it already accepted before it is
# cut. This is a deploy-shedding bound, so it must never be shorter than the
# longest request the gateway will still wait for. Cutting early severs a
# request that has not timed out and books it as a 504 against a worker that was
# answering correctly. Size it from the longest generation this deployment
# actually serves rather than a round number; the default tracks the upstream
# read timeout, since a request the backend may still be working on is exactly
# the one a drained leg must not drop.
DRAIN_GRACE_S = float(_env("ENGY_DRAIN_GRACE_S",
                           _env("ENGY_READ_TIMEOUT", "1800")))

# Period of the leg's heartbeat, and so the freshness of its KV report. Only
# this periodic frame samples KV: the in-flight broadcast deliberately omits it
# to keep `kv_load()` off the request path. The gateway's KV gate treats a
# report older than ENGY_KV_TTL_S (15 s by default) as stale and FAILS OPEN, so
# a 30 s period left the gate disarmed for half of every cycle, and a full serve
# kept being admitted. 10 s stays inside that TTL with room for a late frame.
HEARTBEAT_S = float(_env("ENGY_HEARTBEAT_S", "10"))

# Proactive leg rotation. The GCP load balancer in front of the gateway cuts
# every WebSocket at exactly 24 h, and legs that connect together expire
# together: after a gateway roll every worker re-legs to gateway process N
# within seconds of it starting, so 24 h later all of that process's legs die
# in the same second, and a stream cut by it resumes onto a sibling leg on the
# same process that dies 2 s later (10-27 7:03-7:36 PM PDT: one wave per
# process). Each leg therefore retires itself at a random age in
# [LEG_ROTATE_S, LEG_ROTATE_S + LEG_ROTATE_JITTER_S], well before 24 h and
# spread so no two legs, and no gateway process, expire together.
# Retiring never cuts a stream: the leg first waits up to LEG_ROTATE_IDLE_WAIT_S
# for a moment with nothing in flight on it. If none comes, it answers new
# SERVEs with a 503 (the gateway retries those on another worker before the
# first token, and cools this worker on that gateway process only) until its
# in-flight requests finish, capped at LEG_ROTATE_DRAIN_S, then re-dials.
# ENGY_LEG_ROTATE_S=0 disables rotation.
LEG_ROTATE_S = float(_env("ENGY_LEG_ROTATE_S", "72000"))
LEG_ROTATE_JITTER_S = float(_env("ENGY_LEG_ROTATE_JITTER_S", "7200"))
LEG_ROTATE_IDLE_WAIT_S = float(_env("ENGY_LEG_ROTATE_IDLE_WAIT_S", "600"))
LEG_ROTATE_DRAIN_S = float(_env("ENGY_LEG_ROTATE_DRAIN_S", "1800"))
# Stamped 503: the gateway's _retry_class reads it as 'transient', so the
# request is retried elsewhere before its first token instead of failing.
_ROTATING_ERROR = {"status": 503, "type": "WorkerUnavailable",
                   "message": "worker leg is rotating; retry on another worker"}


def leg_lifetime(rng=random) -> float | None:
    """Age at which a freshly dialed leg retires itself, or None when rotation
    is disabled. Random per leg, so a worker's legs (and the fleet's legs on
    one gateway process) spread out instead of expiring in the same second."""
    if LEG_ROTATE_S <= 0:
        return None
    return LEG_ROTATE_S + rng.uniform(0.0, max(0.0, LEG_ROTATE_JITTER_S))


# -------------------------------------------------------------------- identity
def _resolve_miner_key(explicit: str | None) -> str:
    """The operator key this worker registers under. On a TEE box it is injected
    into the VM environment; MINER_KEY is accepted as the legacy spelling."""
    key = explicit or _env("ENGY_MINER_KEY") or _env("MINER_KEY")
    if not key:
        sys.exit("tee_miner: no miner key. Set ENGY_MINER_KEY (or pass "
                 "--miner-key). On a provisioned TEE worker this is injected "
                 "into the VM environment.")
    return key


def _gpu_uuids() -> list[str]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return []
    return [u.strip() for u in out.splitlines() if u.strip()]


def _resolve_worker_name(explicit: str | None, model: str,
                         serve_urls: list[str]) -> str:
    """This machine's worker name under one miner key. Stable across restarts so
    a restarted miner supersedes its own previous registration instead of
    briefly coexisting with the dead one."""
    name = (explicit or _env("ENGY_WORKER_NAME") or _env("ENGY_INSTANCE_ID"))
    if name:
        return name
    uuids = _gpu_uuids()
    if uuids:
        sig = hashlib.sha256(
            ("gpu:" + ",".join(sorted(uuids))).encode()).hexdigest()[:12]
        name = f"{model.strip()}@{sig}"
        slot = _env("ENGY_SLOT")
        if slot and slot.isdigit() and int(slot) >= 1:
            name += f"-{int(slot)}"
        return name
    print("[tee_miner] WARNING: could not read GPU uuids from nvidia-smi; "
          "using a host-derived worker name", flush=True)
    seed = "|".join([socket.gethostname(), model, ",".join(serve_urls)])
    return "tee-" + hashlib.sha256(seed.encode()).hexdigest()[:12]


# -------------------------------------------------------------------- hardware
def _detect_hw() -> dict:
    """Best-effort machine description for the HELLO frame. Never fatal, and
    never creates a CUDA context: the serve owns the GPUs, so they are read via
    nvidia-smi (a query) rather than by importing torch."""
    hw = {}
    for key, fn in (("host", socket.gethostname),
                    ("cpus", os.cpu_count)):
        try:
            hw[key] = fn()
        except Exception:
            pass
    try:
        hw["ram_gb"] = round(
            os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9, 1)
    except Exception:
        pass
    try:
        lines = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
        if lines:
            name, mem = (c.strip() for c in lines[0].split(",")[:2])
            hw["gpu"] = name
            hw["gpu_count"] = len(lines)
            hw["gpu_mem_gb"] = round(float(mem) / 1024, 1)
    except Exception:
        pass
    hw["gpus"] = _env("ENGY_GPUS") or \
        f"{hw.get('gpu_count', '?')}x {hw.get('gpu', 'GPU')}"
    if _env("ENGY_PARALLELISM"):
        hw["parallelism"] = _env("ENGY_PARALLELISM")
    if _env("ENGY_REGION"):
        hw["region"] = _env("ENGY_REGION")
    hw["tee"] = _detect_tee()
    return hw


def _detect_tee() -> dict:
    """Report the confidential-computing posture we can observe from inside the
    guest. Advisory only: the gateway trusts the attestation flow, never this."""
    tee = {}
    try:
        out = subprocess.run(["nvidia-smi", "conf-compute", "-f"],
                             capture_output=True, text=True, timeout=5).stdout
        if "ON" in out.upper():
            tee["gpu_cc"] = "on"
        elif out.strip():
            tee["gpu_cc"] = "off"
    except Exception:
        pass
    try:
        out = subprocess.run(["nvidia-smi", "conf-compute", "-mgm"],
                             capture_output=True, text=True, timeout=5).stdout
        if ":" in out:
            tee["gpu_cc_multigpu"] = out.split(":", 1)[1].strip()
    except Exception:
        pass
    return tee


# ------------------------------------------------------------------ model root
def _model_root(checkpoint: str) -> str:
    """Cheap checkpoint identity: sha256 over config.json plus the shard
    manifest (each *.safetensors name and byte size). It names which checkpoint
    this worker pinned; it is not itself a weight proof."""
    if not checkpoint or not os.path.isdir(checkpoint):
        return _env("ENGY_MODEL_ROOT") or "tee-root"
    cfg = os.path.join(checkpoint, "config.json")
    h = hashlib.sha256()
    h.update(open(cfg, "rb").read() if os.path.exists(cfg) else b"{}")
    for shard in sorted(glob.glob(os.path.join(checkpoint, "*.safetensors"))):
        h.update(os.path.basename(shard).encode())
        h.update(str(os.path.getsize(shard)).encode())
    return h.hexdigest()


# ----------------------------------------------------------------------- load
# ---------------------------------------------------- engine prefill backlog
# Work-based load (2026-11-19). Request counts under-read a prefill-bound box:
# on the K3.1 B300s a box with 2 requests in flight was measured spending 400 s
# on other requests' prefill. sglang /v1/loads knows the real backlog, so the
# kv block also carries (summed over serves / DP ranks):
#   uncached  `num_waiting_uncached_tokens`: uncached prompt tokens still to
#             prefill (waiting queue + the chunk-in-progress remainder);
#   pf_tps    prefill tok/s WHILE prefilling, from the cumulative
#             `total_prefill_uncached_tokens` / `total_prefill_busy_us`
#             counters between two samples (EWMA, >= PF_MIN_BUSY_S busy);
#             Computed PER DP RANK and summed: each rank's scheduler adds the
#             wall time of its own prefill steps, and under DP attention the
#             ranks step together, so Σtok/Σbusy would cancel the rank count
#             and report one rank's rate (8x low on a dp8 serve);
#   pf_busy   prefill busy share as sglang counts it (only back-to-back prefill
#             steps add time, so with --prefill-decode-interval 1 it
#             UNDER-reads: a lower bound, display only; pf_tps is unaffected).
#             The busiest rank's share (ranks overlap in wall time);
#   pf_ranks  ranks that reported the counters (the gateway scales its rate
#             clamp by it).
# The gateway (engy-core registry knobs prefill_engine_backlog /
# prefill_load_s) turns these into a backlog in seconds and routes on it.
# Mirror of engy-core `engy.refminer.prefill_backlog_fields`; keep in sync.
PF_MIN_BUSY_S = 0.5
PF_RATE_ALPHA = 0.3


def prefill_backlog_fields(loads, prev):
    """(fields, new_state) from one /v1/loads `loads` list; `prev` is the
    previous call's state for the same serve (None first). Ranks are keyed by
    `dp_rank` (list position when absent). Fields are omitted when the serve
    does not expose them. Pure; never raises."""
    fields: dict = {}
    if not isinstance(loads, list):
        return fields, prev
    unc = 0
    have_unc = False
    cur: dict = {}
    ts = None
    for i, x in enumerate(loads):
        if not isinstance(x, dict):
            continue
        try:
            if x.get("num_waiting_uncached_tokens") is not None:
                unc += max(0, int(x["num_waiting_uncached_tokens"]))
                have_unc = True
            if (x.get("total_prefill_uncached_tokens") is not None
                    and x.get("total_prefill_busy_us") is not None):
                r = x.get("dp_rank")
                cur[i if r is None else int(r)] = (
                    int(x["total_prefill_uncached_tokens"]),
                    int(x["total_prefill_busy_us"]))
            if x.get("timestamp") is not None:
                ts = max(ts or 0.0, float(x["timestamp"]))
        except (TypeError, ValueError):
            continue
    if have_unc:
        fields["uncached"] = unc
    if not cur:
        return fields, prev
    now = ts if ts is not None else time.time()
    old_ranks = (prev or {}).get("ranks") or {}
    dt = now - prev["t"] if prev and now > prev.get("t", now) else 0.0
    ranks: dict = {}
    shares = []
    for k, (tok, busy) in cur.items():
        o = old_ranks.get(k)
        rate = o.get("rate") if o else None
        if o and dt > 0:
            d_tok = tok - o["tok"]
            d_busy_s = (busy - o["busy"]) / 1e6
            if d_tok >= 0 and d_busy_s >= 0:      # a serve restart resets both
                shares.append(min(1.0, d_busy_s / dt))
                if d_busy_s >= PF_MIN_BUSY_S and d_tok > 0:
                    r = d_tok / d_busy_s
                    rate = r if rate is None else (
                        PF_RATE_ALPHA * r + (1 - PF_RATE_ALPHA) * rate)
        ranks[k] = {"tok": tok, "busy": busy, "rate": rate}
    state = {"t": now, "ranks": ranks}
    fields["pf_ranks"] = len(ranks)
    if shares:
        fields["pf_busy"] = round(max(shares), 4)
    total = sum(v["rate"] for v in ranks.values() if v["rate"])
    if total:
        fields["pf_tps"] = int(total)
    return fields, state



# ------------------------------------------------- decode rate + PD roles
# Idle-gated prewarm (2026-11-27): the gateway only prewarms an engine that is
# truly idle -- no queued uncached prefill AND decode per request above a
# floor. Decode per request = gen_tps / gen_reqs, from the same /v1/loads:
#   gen_tps   Σ `gen_throughput` (decode tok/s, per DP rank) over the
#             decode-capable engines; omitted when no engine reports it (a real
#             0.0 from an idle engine IS sent);
#   gen_reqs  Σ `num_running_reqs` over those same engines (the denominator;
#             `reqs` keeps its old meaning, every engine summed);
#   pd        true when the load-urls are a PD pair (some engine reports the
#             prefill role); then uncached / pf_tps / pf_busy / pf_ranks come
#             from the prefill engine(s) only and gen_* from the decode one(s).
# Role: sglang's own disaggregation mode -- /v1/loads `disaggregation.mode`
# per rank ("prefill" | "decode" | "null"), else /get_server_info
# `disaggregation_mode`. Only when neither says, and more than one load-url is
# configured, an engine with no decode output (gen_throughput ~0) that shows
# prefill work (counters or uncached backlog) is taken as prefill. That guess
# can only move backlog fields between engines of ONE worker, never invent one.
GEN_IDLE_TPS = 0.5


def engine_role(loads, info_mode=None):
    """'prefill' | 'decode' | 'null' (sglang says: not disaggregated) | None
    (not reported) for one serve, from the /v1/loads `loads` list, else
    `info_mode` (/get_server_info `disaggregation_mode`). Pure; never raises."""
    for x in loads if isinstance(loads, list) else ():
        d = x.get("disaggregation") if isinstance(x, dict) else None
        m = d.get("mode") if isinstance(d, dict) else None
        if m in ("prefill", "decode", "null"):
            return m
    return info_mode if info_mode in ("prefill", "decode", "null") else None


def looks_like_prefill(loads) -> bool:
    """Heuristic fallback when no explicit mode is reported: no decode output
    on any rank, and prefill work seen. Pure; never raises."""
    gen = work = 0.0
    seen = False
    for x in loads if isinstance(loads, list) else ():
        if not isinstance(x, dict):
            continue
        try:
            if x.get("gen_throughput") is not None:
                gen += float(x["gen_throughput"])
                seen = True
            work += float(x.get("total_prefill_uncached_tokens") or 0)
            work += float(x.get("num_waiting_uncached_tokens") or 0)
        except (TypeError, ValueError):
            return False
    return seen and gen < GEN_IDLE_TPS and work > 0


def decode_fields(loads) -> dict:
    """{gen_tps, gen_reqs} from one /v1/loads `loads` list; {} when no rank
    reports `gen_throughput`. Pure; never raises."""
    tps = 0.0
    reqs = 0
    seen = False
    for x in loads if isinstance(loads, list) else ():
        if not isinstance(x, dict):
            continue
        try:
            g = x.get("gen_throughput")
            if g is None:
                continue
            g = float(g)
            n = int(x.get("num_running_reqs", 0) or 0)
        except (TypeError, ValueError):
            continue
        if g != g or g < 0:                 # NaN / garbage
            continue
        tps += g
        reqs += max(0, n)
        seen = True
    return {"gen_tps": round(tps, 1), "gen_reqs": reqs} if seen else {}

# Event-driven backlog push. The 10 s heartbeat is too slow for a backlog that
# jumps by a whole cold 300k prompt in one request: every ENGY_BACKLOG_PUSH_S
# one process-wide task re-reads the serve and pushes a kv frame to every leg
# when the uncached backlog moved >= ENGY_BACKLOG_PUSH_MIN_TOKENS (or crossed
# zero), and at least every BACKLOG_PUSH_MAX_S. 0 = off. Cost: one local GET
# per serve per period.
BACKLOG_PUSH_S = float(_env("ENGY_BACKLOG_PUSH_S", "2"))
BACKLOG_PUSH_MIN_TOKENS = int(_env("ENGY_BACKLOG_PUSH_MIN_TOKENS", "8192"))
BACKLOG_PUSH_MAX_S = 10.0


def backlog_moved(prev, cur, min_tokens: int = BACKLOG_PUSH_MIN_TOKENS) -> bool:
    """Is the change from `prev` to `cur` uncached tokens worth a frame? Pure."""
    if cur is None:
        return False
    if prev is None:
        return True
    if (prev == 0) != (cur == 0):
        return True
    return abs(cur - prev) >= min_tokens


BCAST_SEND_TIMEOUT_S = 2.0


class Load:
    """In-flight count shared across every leg of this process. A per-leg
    counter would report only that leg's share, which is exactly the partial
    view the gateway already has."""

    def __init__(self):
        self.inflight = 0
        self.last_idle = time.time()
        self._channels: set = set()
        self._bcast_task = None
        self._bcast_dirty = False

    def attach(self, ws):
        self._channels.add(ws)

    def detach(self, ws):
        self._channels.discard(ws)

    def start(self):
        self.inflight += 1

    def done(self):
        self.inflight = max(0, self.inflight - 1)
        if self.inflight == 0:
            self.last_idle = time.time()

    def idle_seconds(self) -> float:
        return 0.0 if self.inflight else time.time() - self.last_idle

    async def push_kv(self, kv: dict) -> None:
        """One heartbeat frame with a fresh kv sample to EVERY leg (see
        `_backlog_watch`). Best-effort per leg, like `broadcast`."""
        for ws in list(self._channels):
            try:
                await ws.send(json.dumps(P.heartbeat(
                    inflight=self.inflight,
                    idle_seconds=self.idle_seconds(), kv=kv)))
            except Exception:
                self._channels.discard(ws)

    async def broadcast(self) -> None:
        """Push the true count to EVERY leg the moment it changes.

        The periodic heartbeat is far too coarse to admit against. A reported
        count is authoritative only while it is fresh; once it goes stale the
        gateway falls back to its own partial per-leg view. On a 30s timer that
        fallback is the common case, so admission ends up running against the
        very view this counter exists to replace.

        Reporting only to the leg that handled the request is not enough
        either. Each leg lands on a different gateway worker, and a request
        finishing on one frees capacity that a caller queued on another should
        get — a completion that other worker can never observe directly. Queued
        callers are released when a report DROPS, so without a broadcast a
        freed slot wakes nobody and the caller waits out its own timeout
        against capacity that is already idle.

        `capacity` and `kv` are both omitted. The gateway merges capacity
        across heartbeats and only re-reads KV when the frame actually carries
        it, so leaving them out preserves the last good values rather than
        clobbering them — and `kv_load()` costs two GETs per serve, which has no
        business on the request path. KV keeps riding the periodic frame.

        Best-effort per leg. This runs on the request path and must never fail
        the request it describes, so a dead leg is dropped, never raised.
        """
        frame = json.dumps(P.heartbeat(inflight=self.inflight,
                                       idle_seconds=self.idle_seconds()))

        async def one(ws):
            try:
                await asyncio.wait_for(ws.send(frame), BCAST_SEND_TIMEOUT_S)
            except asyncio.TimeoutError:
                pass                        # slow leg: skip this report, keep the leg
            except Exception:
                self._channels.discard(ws)

        chans = list(self._channels)
        if chans:
            await asyncio.gather(*(one(ws) for ws in chans))

    def kick(self) -> None:
        """Schedule a broadcast WITHOUT blocking the request path (11-25: an awaited,
        sequential, timeout-less broadcast stalled every new request behind one slow leg).
        Coalesced: at most one broadcast in flight; changes during it trigger one more."""
        if self._bcast_task is not None and not self._bcast_task.done():
            self._bcast_dirty = True
            return
        self._bcast_task = asyncio.get_running_loop().create_task(self._bcast_loop())

    async def _bcast_loop(self) -> None:
        while True:
            self._bcast_dirty = False
            try:
                await self.broadcast()
            except Exception:
                pass
            if not self._bcast_dirty:
                return


# ------------------------------------------------------------------ the lanes
# Sampling and tooling params the gateway may forward, passed straight through so
# a buyer's temperature/top_p/stop/tools/response_format/seed take effect.
# reasoning_effort and chat_template_kwargs BOTH gate thinking on GLM-5.2.
_PASSTHROUGH = ("temperature", "top_p", "n", "stop", "presence_penalty",
                "frequency_penalty", "seed", "logit_bias", "logprobs",
                "top_logprobs", "response_format", "tools", "tool_choice",
                "parallel_tool_calls", "user", "top_k", "min_p",
                "repetition_penalty", "stop_token_ids", "chat_template_kwargs",
                "reasoning_effort")

# Prefix continuation, in the engine's dialect. The gateway turns a buyer's
# prefill (Moonshot `partial`, DeepSeek `prefix`, a bare trailing assistant
# message) into these two keys. sglang reads `continue_final_message`: it drops
# the trailing assistant turn, renders the generation prompt and appends the
# prefix tokens, so the model resumes mid-answer. Without it the turn renders
# as closed history plus a fresh assistant turn, and the model re-answers from
# scratch: kimi-k3 prefix continuation went 0/10 on every TEE worker
# (2026-10-19). vLLM additionally wants `add_generation_prompt: false`. Chat
# lane only: the text lane sends a raw prompt and has no messages to continue.
_ENGINE_PREFILL = ("continue_final_message", "add_generation_prompt")

# Meaningful only on the raw text-completions lane. `echo` is the one that
# matters: with echo=true plus logprobs, sglang returns per-token logprobs over
# the PROMPT tokens, which is the point of the lane.
_TEXT_PASSTHROUGH = ("echo", "suffix", "best_of")


# ---- chat-template dialects ----
# One image serves the whole fleet, but the templates behind it are NOT
# interchangeable: a quirk worked around for one model is a regression on
# another, so every entry is opt-in per model rather than unconditional.
#
# * `effort` -- Qwen3.8's template accepts only xhigh (its default AND maximum) /
#   medium / low and `raise_exception`s a 400 on anything else, so OpenAI's
#   "high" and GLM's "max" have to fold onto xhigh. The prod gateway normalizes
#   every buyer effort into exactly that pair, so without this map a Qwen3.8
#   worker 400s most reasoning traffic. DeepSeek-V4 must NOT get the mapping:
#   its ladder is a preamble sglang injects (`encoding_dsv4`), and an effort the
#   active profile does not list is silently DROPPED to the profile default --
#   "xhigh" there does not 400, it quietly answers at the default instead.
# * `system_first_only` -- Qwen3.8 hard-rejects a `system` message anywhere but
#   position 0 ("System message must be at the beginning"), which 400s clients
#   that inject mid-conversation system turns (Claude Code after an auto-compact).
#   Demoting those to `user` rescues the request there, but on a template that
#   accepts them it rewrites the prompt for no reason, so it stays opt-in.
#
# Every mapping must be IDEMPOTENT: the gateway may already speak the model's
# dialect, and the miner has to be a no-op then rather than translating twice.
_DIALECTS = {
    "qwen3.8": {"effort": {"high": "xhigh", "max": "xhigh"},
                "system_first_only": True},
}
# Neutral: forward what the buyer asked for, rewrite nothing. Any model without
# a proven template quirk belongs here -- including DeepSeek-V4, whose efforts
# are all valid upstream values.
_DEFAULT_DIALECT = {"effort": {}, "system_first_only": False}


def resolve_dialect(model: str | None, override: str | None = None) -> dict:
    """The template dialect for the model this miner serves, matched on the engy
    model id (`qwen3.8-27b` -> the `qwen3.8` entry).

    `override` (--dialect / ENGY_TEMPLATE_DIALECT) names one explicitly, for a
    model id the table does not know yet. An unrecognised name resolves to the
    neutral default rather than raising: a miner that refuses to start is worse
    than one that forwards the buyer's request unmodified."""
    if override:
        return _DIALECTS.get(override.strip().lower(), _DEFAULT_DIALECT)
    name = (model or "").strip().lower()
    for prefix, dialect in _DIALECTS.items():
        if name.startswith(prefix):
            return dialect
    return _DEFAULT_DIALECT


def _raise_with_body(r) -> None:
    """httpx raises on 4xx/5xx with only the status line and an MDN link, which
    hides what the serve actually said. Surface the body."""
    if r.status_code < 400:
        return
    try:
        detail = r.text
    except Exception:
        detail = ""
    raise ServeError(_client_facing_status(r.status_code, detail), detail[:1000])


_LONE_SURROGATE = re.compile(r"[\ud800-\udfff]")
_JSON_HEADERS = {"Content-Type": "application/json"}


def _json_body(obj) -> bytes:
    """Encode a request body for the local serve.

    httpx's `json=` encodes UTF-8 strictly, so one lone surrogate (half an emoji
    from a buggy client) raised UnicodeEncodeError and the request failed. The
    engine's tokenizer rejects lone surrogates too, so they become U+FFFD, the
    way most APIs treat malformed text, and the request goes through."""
    text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False)
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError:
        return _LONE_SURROGATE.sub("\ufffd", text).encode("utf-8")


def _log_safe_error(e: BaseException, limit: int = 160) -> str:
    """One line about a serve error that is safe to write to the miner log.

    Never the request. `repr()` of a UnicodeError carries the whole string it
    failed on, which here was the buyer's JSON body (tens of KB of messages),
    and an engine validation error can echo the offending input after
    `"input"`. Keep the type, the status and the head of the message."""
    if isinstance(e, UnicodeError):
        return (f"{type(e).__name__}: {getattr(e, 'reason', '')} "
                f"at position {getattr(e, 'start', '?')}")
    msg = " ".join(str(e).split()).split('"input"')[0][:limit]
    status = getattr(e, "status", None)
    return f"{type(e).__name__}{f' status={status}' if status else ''}: {msg}"


def _merge_tool_calls(acc: list, deltas: list) -> list:
    """Accumulate streamed tool-call fragments by index. OpenAI streams
    `function.arguments` as partial strings across chunks, so the pieces must be
    concatenated rather than overwritten or the call arrives truncated."""
    out = list(acc)
    for d in deltas or []:
        i = d.get("index", 0)
        while len(out) <= i:
            out.append({"index": len(out), "type": "function",
                        "function": {"name": "", "arguments": ""}})
        cur = out[i]
        if d.get("id"):
            cur["id"] = d["id"]
        if d.get("type"):
            cur["type"] = d["type"]
        fn = d.get("function") or {}
        if fn.get("name"):
            cur["function"]["name"] = fn["name"]
        if fn.get("arguments"):
            cur["function"]["arguments"] += fn["arguments"]
    return out


def is_text_completion(request: dict) -> bool:
    """True if this is a raw text completion rather than a chat request.

    Keyed on `prompt` being present rather than on a flag the gateway sets, so
    there is exactly one source of truth. `prompt` may be a string or a list of
    token ids. An empty-string prompt is still a prompt, so test for None."""
    return request.get("prompt") is not None and not request.get("messages")


def is_span_scoring(request: dict) -> bool:
    """True if the caller wants logprobs for a SPAN, not the whole prompt.

    `logprob_start_len` is a native /generate parameter; the OpenAI
    /v1/completions surface has no equivalent, which is why `echo` there is
    all-or-nothing. That all-or-nothing behaviour is what makes long-prefix
    scoring expensive: `echo` materialises a logits tensor over the WHOLE
    prompt, so its cost scales with the prefix and can exceed the memory a
    backend has left. Scoring a span costs scored_tokens x vocab x 4 instead,
    which is bounded by the span rather than by the prompt."""
    return request.get("logprob_start_len") is not None


def _span_logprobs(meta: dict) -> dict:
    """Map /generate's `input_token_logprobs` to the OpenAI logprobs shape.

    sglang returns [logprob, token_id, token_text] triples, one per scored
    token.

    We deliberately do NOT ask for `return_text_in_logprobs`. Measured on the
    live engine, that flag COLLAPSES the array: scoring 5 tokens returns 5
    entries with a null text field, but with the flag it returns ONE entry whose
    text is the whole span concatenated. That destroys the per-token breakdown a
    scorer exists to read, and it fails as a plausible-looking 200.

    So the logprobs come back with their TOKEN IDS instead of text, which is the
    stronger alignment anyway for a caller that sent input_ids. `tokens` and
    `text_offset` are omitted rather than faked."""
    triples = meta.get("input_token_logprobs") or []
    return {"token_logprobs": [t[0] if len(t) > 0 else None for t in triples],
            "token_ids": [t[1] if len(t) > 1 else None for t in triples]}


def _assistant_message(msg: dict) -> dict:
    """Preserve `tool_calls` (essential for agentic clients) and
    `reasoning_content`; drop upstream extras.

    `content` is passed through verbatim INCLUDING when empty because the model
    spent its whole budget thinking. Falling back to the reasoning text there
    would publish the model's raw chain of thought to end users as if it were
    the answer, silently and in the dangerous direction."""
    out = {"role": "assistant", "content": msg.get("content")}
    if msg.get("tool_calls"):
        out["tool_calls"] = msg["tool_calls"]
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if reasoning:
        out["reasoning_content"] = reasoning
    return out


#: A missing `prompt_tokens_details.cached_tokens` on the OpenAI wire means a
#: cache hit of 0, not "unknown". True for sglang with --enable-cache-report:
#: 0.5.20 drops the whole `prompt_tokens_details` block when nothing was
#: cached, so without this a 0-hit request reached the gateway with no read
#: count -- the first chunk carried no usage (gateway fell back to its
#: estimate) and the final usage recorded a cache write of 0.
#:
#: OFF by default: the same absence is ALSO what a serve with no cache
#: accounting sends (sglang without --enable-cache-report, vLLM without
#: --enable-prompt-tokens-details), and there it really is unknown -- reporting
#: 0 would make the gateway record the whole prompt as a cache write and send
#: exact-looking cache headers it has no basis for. Set
#: ENGY_CACHED_ZERO_DEFAULT=1 only when every serve behind this miner runs
#: with cache reporting on (all first-party engy boxes do).
_CACHED_ZERO_DEFAULT = os.environ.get("ENGY_CACHED_ZERO_DEFAULT", "0") not in ("", "0")


def _count(value) -> int | None:
    """A serve-reported token count as an int, or None when it is not one.

    The counts come off the wire from a serve this client does not control, so
    a string, a float, `"n/a"`, NaN or infinity must not raise: by the time
    usage is read the tokens have already been generated and delivered, and an
    exception here would turn a served request into an error with no usage at
    all. A value that is not a finite number is treated as not reported."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return int(f)


def _bounded_prompt_details(details, prompt_tokens: int) -> dict:
    """`cached_tokens` / `cache_write_tokens` as counts that fit inside the
    prompt they describe: a cache read cannot exceed the prompt, and a cache
    write cannot exceed what the read left over. Keys the serve did not report
    stay absent, and so does one it reported as negative or as something that
    is not a number: that is "unknown", and unknown must not be forwarded as a
    zero (see _CACHED_ZERO_DEFAULT: a 0 makes the gateway record the whole
    prompt as a cache write)."""
    out = {}
    if not isinstance(details, dict):
        return out
    cached = _count(details.get("cached_tokens"))
    if cached is not None and cached >= 0:
        out["cached_tokens"] = min(cached, prompt_tokens)
    write = _count(details.get("cache_write_tokens"))
    if write is not None and write >= 0:
        out["cache_write_tokens"] = min(
            write, prompt_tokens - out.get("cached_tokens", 0))
    return out


def _generations(request: dict, lane: str) -> int:
    """How many completions one request asks the serve for. The serve's
    `completion_tokens` is the sum over all of them, so the cap has to be too.

    `n` multiplies on the chat and text lanes; the text lane also forwards
    `best_of` (every candidate is generated and counted) and a batched
    `prompt` (a list of strings, or a list of token-id lists). The native
    /generate lane forwards none of these."""
    if lane == "generate":
        return 1
    per_prompt = max(1, _count(request.get("n")) or 1)
    batch = 1
    if lane == "text":
        per_prompt = max(per_prompt, _count(request.get("best_of")) or 1)
        p = request.get("prompt")
        if isinstance(p, list) and p and all(
                isinstance(x, (str, list)) for x in p):
            batch = len(p)
    return per_prompt * batch


def _max_completion(request: dict, lane: str = "chat") -> int | None:
    """The most completion tokens the serve can honestly report for this
    request, or None when there is no limit to hold the report against.

    Derived from the limit each lane actually SENDS the serve (`_chat_body`,
    `_text_body`, `_generate_body`), times the number of generations:
    the chat lane forwards any truthy `max_tokens`, the text lane forwards
    everything but None (so echo-scoring's `max_tokens: 0` is a real limit of
    zero), and /generate sends `max_tokens or 1`."""
    raw = request.get("max_tokens")
    if lane == "generate":
        raw = raw or 1
    elif lane == "text":
        if raw is None:
            return None
    elif not raw:
        return None
    per_choice = _count(raw)
    if per_choice is None or per_choice < 0:
        return None
    return per_choice * _generations(request, lane)


def _clean_usage(raw: dict, *, max_completion: int | None = None) -> dict:
    """The serve's usage in the shape the gateway takes, with every count
    bounded by what it can physically be: nothing negative, no more completion
    tokens than the request allowed, cache counts inside the prompt, reasoning
    inside the completion. A serve that reports honestly passes through
    unchanged; a broken or dishonest one cannot make this client forward a
    number that is impossible on its face. `engy_miner.py` applies the same
    rule to the counts it derives itself."""
    if not isinstance(raw, dict):
        raw = {}
    prompt = max(0, _count(raw.get("prompt_tokens")) or 0)
    completion = max(0, _count(raw.get("completion_tokens")) or 0)
    if max_completion is not None:
        completion = min(completion, max_completion)
    u = {"prompt_tokens": prompt, "completion_tokens": completion,
         "total_tokens": prompt + completion}
    prompt_details = _bounded_prompt_details(raw.get("prompt_tokens_details"),
                                             prompt)
    if (_CACHED_ZERO_DEFAULT and "cached_tokens" not in prompt_details
            and u["prompt_tokens"] > 0):
        prompt_details["cached_tokens"] = 0      # see _CACHED_ZERO_DEFAULT
    if prompt_details:
        u["prompt_tokens_details"] = prompt_details
    # Thinking tokens, a SUBSET of completion_tokens. sglang reports this FLAT
    # on `usage.reasoning_tokens` (its own UsageInfo field); the gateway edge
    # translates it into OpenAI's nested `completion_tokens_details` before a
    # buyer sees it, so the upstream dialect is kept here and converted once,
    # in one place. Dropping it here is what made the count invisible: a live
    # qwen3.8-27b answers 53 of 67 completion tokens on reasoning_effort=medium
    # and none of it reached the buyer.
    #
    # Absent stays absent -- a serve with no reasoning parser reports nothing,
    # and "we do not know" must not be forwarded as a zero.
    reasoning = raw.get("reasoning_tokens")
    if reasoning is None:
        nested = raw.get("completion_tokens_details")
        if isinstance(nested, dict):
            reasoning = nested.get("reasoning_tokens")
    reasoning = _count(reasoning)
    if reasoning is not None and reasoning >= 0:
        u["reasoning_tokens"] = min(reasoning, completion)
    return u


def _early_usage(prompt_tokens, cached_tokens) -> dict | None:
    """The prompt side of a serve's usage as the gateway's first-chunk `usage`
    wants it, or None when either count is missing (a serve without
    --enable-cache-report reports no cached count: send nothing rather than
    a guessed zero)."""
    pt, cached = _count(prompt_tokens), _count(cached_tokens)
    if pt is None or cached is None or pt <= 0 or cached < 0:
        return None
    # A cache read is part of the prompt, so it cannot be larger than it.
    return {"prompt_tokens": pt,
            "prompt_tokens_details": {"cached_tokens": min(cached, pt)}}


def _early_usage_from_headers(headers) -> dict | None:
    """sglang's Kimi-K3 wire never puts usage on a content chunk (its
    `continuous_usage` is off), but with SGLANG_USAGE_HEADER_PREFIX set it
    answers a stream with `<prefix>-Prompt-Tokens` / `<prefix>-Cached-Tokens`
    response headers taken from the first engine event -- the same counts its
    final usage reports. Any prefix is accepted."""
    try:
        low = {str(k).lower(): v for k, v in headers.items()}
    except Exception:
        return None
    for k, v in low.items():
        if k.endswith("-prompt-tokens"):
            cached = low.get(k[:-len("-prompt-tokens")] + "-cached-tokens")
            if cached is not None:
                return _early_usage(v, cached)
    return None


def _early_usage_from_chunk(usage) -> dict | None:
    """First-chunk usage from an OpenAI-wire serve asked for
    `stream_options.continuous_usage_stats` (sglang / vLLM)."""
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    if cached is None:
        if not _CACHED_ZERO_DEFAULT:
            return None
        cached = 0                               # see _CACHED_ZERO_DEFAULT
    return _early_usage(usage.get("prompt_tokens"), cached)


def _is_final_usage_event(ev: dict) -> bool:
    """The serve's own usage summary (the include_usage chunk, choices=[]), or
    usage riding a finishing choice -- what the final usage always came from.
    The per-chunk usage that continuous_usage_stats adds to every other chunk
    is not: it is read only for the first chunk's prompt side."""
    choices = ev.get("choices") or []
    return not choices or any(isinstance(ch, dict) and ch.get("finish_reason")
                              for ch in choices)


def _chat_completion(model, message, usage, finish_reason="stop",
                     logprobs=None) -> dict:
    if isinstance(message, str):
        message = {"role": "assistant", "content": message}
    choice = {"index": 0, "finish_reason": finish_reason, "message": message}
    if logprobs is not None:
        choice["logprobs"] = logprobs
    return {"id": "chatcmpl-" + uuid.uuid4().hex[:12],
            "object": "chat.completion", "model": model,
            "choices": [choice], "usage": usage}


def _text_completion(model, text, usage, finish_reason="stop",
                     logprobs=None) -> dict:
    """The logprobs block is passed through VERBATIM. On an echo request sglang
    fills token_logprobs/tokens/text_offset over the prompt tokens with a
    leading None for the first token, which has no predecessor to be
    conditioned on. That None is meaningful and must survive, so nothing here
    filters or re-indexes the array."""
    choice = {"index": 0, "finish_reason": finish_reason,
              "text": text if isinstance(text, str) else str(text)}
    if logprobs is not None:
        choice["logprobs"] = logprobs
    return {"id": "cmpl-" + uuid.uuid4().hex[:12], "object": "text_completion",
            "model": model, "choices": [choice], "usage": usage}


# --------------------------------------------------------------------- backend
# How long to wait before re-probing a serve whose /get_server_info did not
# yield a KV pool size. Long enough that a serve which will never answer costs
# ~one GET a minute, short enough that a serve still loading weights starts
# reporting KV pressure within a minute of coming up.
_MTT_RETRY_S = 60.0

# Engine DP-replica affinity (engy-core gateway knob `dp_affinity`, mirrors
# engy-core refminer). An sglang serve run with --data-parallel-size N keeps
# one radix cache PER DP replica and spreads requests over the replicas by
# load, so the turns of one conversation land on different replicas and the
# first ~N turns are cold even though the gateway put them all on this worker
# (2026-12-08, deepseek-v4.1-flash dp4: exactly 4 cold of 20 same-prefix
# requests). The gateway marks a SERVE with `engy_dp_hint` (a stable 31-bit
# int per conversation); this miner turns it into sglang's per-request
# `routed_dp_rank` = hint % dp_size (data_parallel_controller
# `maybe_external_dp_rank_routing`, honoured before every load-balance
# method). The hint itself is never forwarded: the engine bodies are built
# from whitelists.
DP_HINT_FIELD = "engy_dp_hint"
# How often a serve's dp_size is re-read from /server_info on the heartbeat
# path (a serve restarted with another --dp-size must not keep the old one: a
# routed_dp_rank >= dp_size is a 400), and how soon a failed read retries.
DP_PROBE_S = 300.0
DP_PROBE_RETRY_S = 60.0


def dp_rank_for(hint, dp_size) -> int | None:
    """sglang `routed_dp_rank` for gateway hint `hint` on a serve with
    `dp_size` DP replicas, or None = send no rank (the engine balances as
    before): no / malformed hint, unknown dp_size, or dp_size <= 1."""
    if isinstance(hint, bool) or not isinstance(hint, int) or hint < 0:
        return None
    if isinstance(dp_size, bool) or not isinstance(dp_size, int) or dp_size <= 1:
        return None
    return hint % dp_size


def engine_dp_size(info) -> int | None:
    """Number of DP ranks an sglang serve accepts in `routed_dp_rank`, from its
    /server_info body, or None when it cannot be routed by rank: not sglang
    (no `dp_size`), a PD (disaggregated) serve, where the router owns DP
    placement, or a garbage value. 1 for a dp1 serve.

    sglang validates `routed_dp_rank` against `num_dp_ranks = dp_size *
    attn_dp_size` (runtime_context.num_dp_ranks_of). Newer builds resolve
    `--data-parallel-size N --enable-dp-attention` into `attn_dp_size = N`
    and report `dp_size = 1`; every DP-attention rank still keeps its own
    prefix cache. The deepseek-v4.1-flash boxes run this way (/server_info:
    dp_size 1, attn_dp_size 4), so reading `dp_size` alone gave 1 and no
    rank was ever sent. Older builds report no `attn_dp_size` (taken as 1)
    and put N in `dp_size`."""
    if not isinstance(info, dict):
        return None
    mode = info.get("disaggregation_mode")
    if mode not in (None, "", "null"):
        return None
    try:
        n = int(info.get("dp_size"))
        attn = info.get("attn_dp_size")
        a = 1 if attn is None else int(attn)
    except (TypeError, ValueError):
        return None
    if isinstance(info.get("dp_size"), bool) or isinstance(attn, bool):
        return None
    if n < 1 or a < 1:
        return None
    return n * a

# vLLM has no /get_load. It publishes the same pressure on its Prometheus
# /metrics instead: `vllm:kv_cache_usage_perc` (0..1, one sample per engine;
# vLLM before the V1 rename called it `vllm:gpu_cache_usage_perc`), running and
# waiting request counts, and the pool size as labels of the info gauge
# `vllm:cache_config_info` (num_gpu_blocks x block_size tokens).
_PROM_SAMPLE = re.compile(r'^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{(.*)\})?\s+(\S+)')
_PROM_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"')
_VLLM_METRICS = frozenset({
    "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc",
    "vllm:num_requests_running", "vllm:num_requests_waiting",
    "vllm:cache_config_info"})


def _vllm_kv_from_metrics(text: str) -> dict | None:
    """One vLLM serve's KV pressure from its /metrics text, in the shape
    `Serve.kv_load` sums: used/limit in tokens, reqs, waiting, ranks (one per
    engine, so a data-parallel serve counts each engine like sglang's DP ranks)
    and frac. `limit` is 0 when the pool size is not published (vLLM before
    num_gpu_blocks became a label, or a scrape taken before the engine finished
    profiling memory); `frac` is then the mean usage across engines, which is
    what the gateway's KV gate reads. None when the text carries no vLLM usage
    gauge at all: not a vLLM serve."""
    usage: dict = {}
    usage_v0: dict = {}
    running: dict = {}
    waiting: dict = {}
    pools: dict = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        m = _PROM_SAMPLE.match(line)
        if not m or m.group(1) not in _VLLM_METRICS:
            continue
        name = m.group(1)
        labels = dict(_PROM_LABEL.findall(m.group(2) or ""))
        engine = labels.get("engine") or "0"
        if name == "vllm:cache_config_info":
            try:
                pools[engine] = (int(labels["num_gpu_blocks"])
                                 * int(labels["block_size"]))
            except (KeyError, ValueError):
                pass                   # "None" before memory profiling is done
            continue
        try:
            value = float(m.group(3))
        except ValueError:
            continue
        if name == "vllm:kv_cache_usage_perc":
            usage[engine] = value
        elif name == "vllm:gpu_cache_usage_perc":
            usage_v0[engine] = value
        elif name == "vllm:num_requests_running":
            running[engine] = running.get(engine, 0) + int(value)
        else:
            waiting[engine] = waiting.get(engine, 0) + int(value)
    usage = usage or usage_v0
    if not usage:
        return None
    used = limit = 0
    for engine, frac in usage.items():
        frac = min(max(frac, 0.0), 1.0)
        # The cache config is shared by every engine of a serve, so a sample
        # without its own engine label still sizes the pool.
        pool = pools.get(engine) or next(iter(pools.values()), 0)
        if not pool:
            used = limit = 0
            break
        used += round(frac * pool)
        limit += pool
    fracs = [min(max(f, 0.0), 1.0) for f in usage.values()]
    return {"used": used, "limit": limit,
            "frac": round(used / limit if limit else sum(fracs) / len(fracs), 4),
            "reqs": sum(running.values()), "waiting": sum(waiting.values()),
            "ranks": len(usage)}


class Serve:
    """The local OpenAI-compatible serve, least-in-flight balanced across urls.

    Three lanes, picked from the request rather than from a gateway flag:
      chat            -> /v1/chat/completions   (streamed)
      text completion -> /v1/completions        (whole prompt, echo lane)
      span scoring    -> /generate              (native, logprob_start_len)
    """

    def __init__(self, urls: list[str], served_model: str, read_timeout: float,
                 dialect: dict | None = None, health_urls: list[str] | None = None,
                 load_urls: list[str] | None = None):
        self.urls = urls
        # Behind a front such as sgl-router (PD disaggregation) the request url
        # is not the engine: the router's /health answers 200 whatever its
        # engines do, and it has no /get_load or /v1/loads. `health_urls` are
        # engines that must ALL be healthy for this worker to take work (on top
        # of the request urls, so a dead router still counts); `load_urls` are
        # where kv_load / scheduler_alive read engine state. Both default to
        # the request urls, i.e. no change for a plain serve.
        self.health_urls = list(health_urls or [])
        self.load_urls = list(load_urls or urls)
        self.served_model = served_model
        self.read_timeout = read_timeout
        self.dialect = dialect or _DEFAULT_DIALECT
        self._n = {u: 0 for u in urls}
        self._down: set[str] = set()
        self._mtt: dict = {}   # per-serve KV pool size, cached (fixed per serve)
        self._mtt_retry: dict = {}   # per-serve: earliest monotonic retry
        self._pf_prev: dict = {}     # per-serve /v1/loads prefill counters
        self._mode: dict = {}        # per-serve /get_server_info PD mode
        # Per request url: the serve's DP replica count (engine_dp_size),
        # refreshed on the heartbeat path (_probe_dp); missing / None =
        # unknown -> no routed_dp_rank. `_dp_next`: monotonic next probe.
        self.dp_size: dict[str, int | None] = {}
        self._dp_next: dict[str, float] = {}

    def _pick(self) -> str:
        pool = [u for u in self.urls if u not in self._down] or self.urls
        u = min(pool, key=lambda s: self._n.get(s, 0))
        self._n[u] = self._n.get(u, 0) + 1
        return u

    async def probe(self, timeout: float = 8.0) -> str:
        """Backend liveness, as one of 'ok' | 'dead' | 'timeout'.

        The three outcomes are genuinely different and the caller must treat
        them differently:

        - 'dead'    the connection is refused/reset, or /health answers non-200.
                    Unambiguous, and both come back in milliseconds: the process
                    is gone, or sglang is telling us its scheduler/detokenizer
                    is hung. Act immediately.
        - 'timeout' /health accepted the connection and did not answer in time.
                    This is NOT proof of anything on its own. sglang's /health
                    round-trips through the detokenizer, so it also stalls when
                    the detokenizer is merely behind, and measured on prod
                    kimi-k3 the overwhelming majority of those clear by
                    themselves: 58 of 69 stalls on one worker lasted 13-19 s
                    (a single missed probe) while /get_load never missed a beat.
                    Only a stall that PERSISTS means the backend is unusable —
                    which is why sglang's own detokenizer watchdog waits 20 s
                    before it complains.
        - 'ok'      answered 200.

        Also refreshes the down-set `_pick` routes around; a timing-out serve is
        left routable, since the caller decides when a stall has gone on long
        enough to matter."""
        down: set[str] = set()
        worst = "ok"
        async with httpx.AsyncClient(
                timeout=httpx.Timeout(timeout, connect=4.0)) as c:
            for u in self.urls:
                try:
                    state = ("ok" if (await c.get(self._root(u) + "/health")
                                      ).status_code == 200 else "dead")
                except httpx.TimeoutException:
                    state = "timeout"
                except (httpx.NetworkError, httpx.RemoteProtocolError):
                    state = "dead"
                except Exception:
                    state = "timeout"      # unknown: treat as inconclusive
                if state == "dead":
                    down.add(u)
                if state != "ok" and worst == "ok":
                    worst = state
                elif state == "dead":
                    worst = "dead"
            # Engines behind the request url(s): every one is required, so the
            # "another serve can still take work" relief does not apply.
            extra = "ok"
            for u in self.health_urls:
                try:
                    state = ("ok" if (await c.get(self._root(u) + "/health")
                                      ).status_code == 200 else "dead")
                except httpx.TimeoutException:
                    state = "timeout"
                except (httpx.NetworkError, httpx.RemoteProtocolError):
                    state = "dead"
                except Exception:
                    state = "timeout"
                if state == "dead" or (state == "timeout" and extra == "ok"):
                    extra = state
        self._down = down
        if len(down) < len(self.urls) and worst == "dead":
            worst = "ok"                   # another serve can still take work
        if extra == "dead" or (extra == "timeout" and worst == "ok"):
            worst = extra
        return worst

    async def scheduler_alive(self, timeout: float = 3.0) -> bool:
        """Is the SCHEDULER answering, even though /health did not?

        /health round-trips through the detokenizer, so it stalls whenever the
        detokenizer is merely behind — see `probe`. /get_load is served off the
        scheduler's own state and does not, which is why it "never missed a
        beat" through the kimi-k3 stalls: measured on an IDLE Ornith-1.5 serve
        /get_load answered in 1.2 ms against /health's 1.0 s, ~800x apart.

        True  -> at least one serve answered /get_load 200: the process is up
                 and scheduling, so a /health stall is queueing, not a wedge.
        False -> every serve failed to answer. That includes a serve too old to
                 expose /get_load at all (404), which deliberately keeps the
                 pre-existing withdraw-on-two-timeouts behaviour for it rather
                 than inventing health it cannot see.

        Never raises; only called on the timeout path, never on every probe."""
        try:
            async with httpx.AsyncClient(
                    timeout=httpx.Timeout(timeout, connect=2.0)) as c:
                for u in self.load_urls:
                    try:
                        r = await c.get(self._root(u) + "/get_load")
                        if r.status_code == 200 and isinstance(r.json(), list):
                            return True
                    except Exception:
                        continue
        except Exception:
            pass
        return False

    def _release(self, u: str):
        self._n[u] = max(0, self._n.get(u, 0) - 1)

    async def _max_total(self, c, root: str):
        """KV pool size of the serve at `root` in TOKENS, cached (fixed per serve).
        sglang reports `max_total_num_tokens` PER DCP RANK, while /get_load's
        num_tokens is GLOBAL, so the true pool is max_total_num_tokens * dcp_size
        (dcp_size defaults to 1 → no change for non-DCP serves).

        Only a SUCCESS is cached. A failure is retried after _MTT_RETRY_S,
        because the overwhelmingly common failure is a startup race, not a serve
        that will never answer: the deploy scripts launch the miner alongside
        the serve, so the first probes land while sglang is still loading
        weights and the connection is simply refused. Caching that permanently
        (which is what `if root not in self._mtt: ... except: self._mtt[root] =
        None` did) left the worker reporting `used`/`reqs` with no `limit` for
        the entire life of the process, so the gateway's KV admission gate could
        never judge it and silently fell back to in-flight count alone. Seen in
        prod on m5-31's two qwen3.8 miners.

        The backoff matters as much as the retry: a serve that genuinely has no
        `/get_server_info` (older sglang, vLLM) must not be re-probed on every
        heartbeat, which is every few seconds."""
        if root in self._mtt:
            return self._mtt[root]
        if time.monotonic() < self._mtt_retry.get(root, 0.0):
            return None
        try:
            r = await c.get(root + "/get_server_info")
            r.raise_for_status()
            info = r.json()
            mtt = int(info.get("max_total_num_tokens") or 0)
            dcp = int(info.get("dcp_size") or 1) or 1
            if mtt > 0:
                self._mtt[root] = mtt * dcp
                return self._mtt[root]
        except Exception:
            pass
        # Answered with nothing usable, or did not answer at all: same handling,
        # since both are indistinguishable from "not ready yet" at this point.
        self._mtt_retry[root] = time.monotonic() + _MTT_RETRY_S
        return None

    async def _sglang_v1_loads(self, c, root: str):
        """KV pressure of a newer sglang serve at `root` from `/v1/loads`, the
        successor of /get_load: {"loads": [{num_used_tokens,
        max_total_num_tokens, num_running_reqs, num_waiting_reqs,
        token_usage, ...}, ...]}, one entry per DP rank. None if the serve does
        not answer it.

        The pool here is already at the same (global) scale as
        num_used_tokens: on a DCP8 serve num_used_tokens / token_usage ==
        max_total_num_tokens. So unlike /get_server_info's figure for
        /get_load, it is NOT multiplied by dcp_size. token_usage, the engine's
        own used/max ratio, sets `used` when present."""
        try:
            r = await c.get(root + "/v1/loads")
            r.raise_for_status()
            loads = (r.json() or {}).get("loads")
        except Exception:
            return None
        if not isinstance(loads, list) or not loads:
            return None
        used = reqs = waiting = pending = limit = ranks = 0
        for x in loads:
            if not isinstance(x, dict):
                continue
            mtt = int(x.get("max_total_num_tokens", 0) or 0)
            u = int(x.get("num_used_tokens", 0) or 0)
            tu = x.get("token_usage")
            if mtt and isinstance(tu, (int, float)):
                u = int(round(float(tu) * mtt))
            used += u
            limit += mtt
            reqs += int(x.get("num_running_reqs", 0) or 0)
            waiting += int(x.get("num_waiting_reqs", 0) or 0)
            pending += int(x.get("num_pending_tokens", 0) or 0)
            ranks += 1
        if not ranks:
            return None
        pf, self._pf_prev[root] = prefill_backlog_fields(
            loads, self._pf_prev.get(root))
        role = engine_role(loads)
        if role is None and len(self.load_urls) > 1:
            role = engine_role(loads, await self._pd_mode(c, root))
            if role is None and looks_like_prefill(loads):
                role = "prefill"
        return {"used": used, "reqs": reqs, "waiting": waiting, "ranks": ranks,
                "pending": pending, "limit": limit or None,
                "frac": round(used / limit, 4) if limit else None, "pf": pf,
                "gen": decode_fields(loads), "role": role}

    async def _pd_mode(self, c, root: str):
        """sglang `disaggregation_mode` of the serve at `root` from
        /get_server_info, cached once answered (fixed per serve); None if it
        does not say. Only asked when /v1/loads carries no mode."""
        if root in self._mode:
            return self._mode[root]
        try:
            r = await c.get(root + "/get_server_info")
            r.raise_for_status()
            m = (r.json() or {}).get("disaggregation_mode")
        except Exception:
            return None
        self._mode[root] = m if m in ("prefill", "decode", "null") else None
        return self._mode[root]

    async def _vllm_kv(self, c, root: str):
        """KV pressure of a vLLM serve at `root`, from its /metrics. None if the
        serve does not answer or is not vLLM. See `_vllm_kv_from_metrics`."""
        try:
            r = await c.get(root + "/metrics")
            r.raise_for_status()
            return _vllm_kv_from_metrics(r.text)
        except Exception:
            return None

    def _fronted(self) -> bool:
        """True when the request url is a front (sgl-router, PD) rather than
        the engine itself: the router owns DP placement there, so no rank."""
        return bool(self.health_urls) or self.load_urls != self.urls

    async def _probe_dp(self, c) -> None:
        """Refresh `dp_size[url]` for every request url from the serve's
        /server_info (/get_server_info on older sglang) every DP_PROBE_S; a
        failed read keeps the last value and retries after DP_PROBE_RETRY_S.
        Heartbeat path only (kv_load), never the request path. A fronted
        serve (see `_fronted`) is never probed and never routed. Never
        raises."""
        if self._fronted():
            return
        for u in self.urls:
            now = time.monotonic()
            if now < self._dp_next.get(u, 0.0):
                continue
            # Claim the slot first: concurrent kv_load callers (one heartbeat
            # per leg, the backlog watch, PING) must not all probe at once.
            self._dp_next[u] = now + DP_PROBE_RETRY_S
            root = self._root(u)
            for path in ("/server_info", "/get_server_info"):
                try:
                    r = await c.get(root + path)
                    if getattr(r, "status_code", 0) != 200:
                        continue
                    self.dp_size[u] = engine_dp_size(r.json())
                    self._dp_next[u] = now + DP_PROBE_S
                    break
                except Exception:
                    continue

    def _dp_route(self, url: str, request: dict, body: dict) -> dict:
        """`body` plus sglang `routed_dp_rank` when the gateway sent a DP hint
        (`engy_dp_hint`) and the serve at `url` has dp_size > 1
        (`dp_rank_for`); otherwise `body` unchanged. The hint itself is
        never copied into `body`."""
        rank = dp_rank_for(request.get(DP_HINT_FIELD), self.dp_size.get(url))
        if rank is not None:
            body["routed_dp_rank"] = rank
        return body

    async def kv_load(self):
        """Live KV-cache pressure across the local serve(s): tokens occupied vs
        the pool size, summed over every scheduler of every serve url, from
        sglang `/v1/loads` (preferred: the only source of the prefill backlog,
        decode rate and PD mode), else an older sglang's `/get_load` +
        `max_total_num_tokens`, else a vLLM serve's /metrics. Cheap (one GET per
        serve on a /v1/loads sglang) and never
        raises. Returns None if no serve exposes either (older sglang, or an
        engine that is neither) — the gateway then judges this worker on
        in-flight count alone."""
        used = reqs = waiting = pending = ranks = 0
        limit = 0
        fracs = []          # serves that report a fraction but no pool size
        got = False
        unc = None          # engine prefill backlog, summed over serves
        tps = []            # per-serve prefill rates (summed)
        busy = []
        pf_ranks = 0        # DP ranks behind those rates
        engines = []        # (role, pf, gen) per /v1/loads serve, for PD
        try:
            timeout = httpx.Timeout(4.0, connect=3.0)
            async with httpx.AsyncClient(timeout=timeout) as c:
                await self._probe_dp(c)
                for u in self.load_urls:
                    root = self._root(u)
                    # /v1/loads FIRST. sglang 0.5.20 (kimi-k3 B300s) answers
                    # BOTH endpoints, and only /v1/loads carries the prefill
                    # backlog (uncached/pf_tps/pf_busy), decode rate (gen_tps)
                    # and PD mode; asking /get_load first starved the gateway
                    # of all of those. /get_load (older sglang), then vLLM
                    # /metrics, only when /v1/loads is not served — one probe
                    # per serve when it is.
                    v = await self._sglang_v1_loads(c, root)
                    load = None
                    if v is None:
                        try:
                            r = await c.get(root + "/get_load")
                            r.raise_for_status()
                            load = r.json()
                        except Exception:
                            load = None
                        if not isinstance(load, list) or not load:
                            load = None
                            v = await self._vllm_kv(c, root)
                    if load is None:
                        if v is None:
                            continue
                        used += v["used"]
                        reqs += v["reqs"]
                        waiting += v["waiting"]
                        pending += v.get("pending") or 0
                        ranks += v["ranks"]
                        if v["limit"]:
                            limit += v["limit"]
                        else:
                            fracs.append(v["frac"])
                        pf = v.get("pf") or {}
                        engines.append((v.get("role"), pf, v.get("gen") or {}))
                        if "uncached" in pf:
                            unc = (unc or 0) + pf["uncached"]
                        if pf.get("pf_tps"):
                            tps.append(pf["pf_tps"])
                        if "pf_busy" in pf:
                            busy.append(pf["pf_busy"])
                        if pf.get("pf_ranks"):
                            pf_ranks += pf["pf_ranks"]
                        got = True
                        continue
                    mtt = await self._max_total(c, root)
                    for x in load:
                        if not isinstance(x, dict):
                            continue
                        used += int(x.get("num_tokens", 0) or 0)
                        reqs += int(x.get("num_reqs", 0) or 0)
                        waiting += int(x.get("num_waiting_reqs", 0) or 0)
                        pending += int(x.get("num_pending_tokens", 0) or 0)
                        ranks += 1
                        if mtt:
                            limit += int(mtt)
                    got = True
        except Exception:
            return None
        if not got:
            return None
        kv = {"used": used, "reqs": reqs, "waiting": waiting,
              "pending": pending, "ranks": ranks}
        if limit:
            kv["limit"] = limit
            kv["frac"] = round(used / limit, 4) if limit else None
        if fracs:
            # A serve with no pool size can only say how full it is. Report the
            # fullest view rather than diluting it with a pool it isn't part of.
            kv["frac"] = round(max([kv.get("frac") or 0.0] + fracs), 4)
        pd = (len(self.load_urls) > 1
              and any(r == "prefill" for r, _, _ in engines))
        if pd:
            # PD pair: the backlog that delays a new request is the prefill
            # engine's; the decode engine's prefill counters are KV-transfer
            # noise. Re-derive the backlog fields from prefill engines only.
            kv["pd"] = True
            pre = [pf for r, pf, _ in engines if r == "prefill"]
            unc = (sum(p["uncached"] for p in pre if "uncached" in p)
                   if any("uncached" in p for p in pre) else None)
            tps = [p["pf_tps"] for p in pre if p.get("pf_tps")]
            busy = [p["pf_busy"] for p in pre if "pf_busy" in p]
            pf_ranks = sum(p.get("pf_ranks") or 0 for p in pre)
        if unc is not None:
            kv["uncached"] = unc
        if tps:
            # One worker, several serves: their prefill rates add up (each
            # serve prefills its own queue in parallel).
            kv["pf_tps"] = int(sum(tps))
        if busy:
            kv["pf_busy"] = round(max(busy), 4)
        if pf_ranks:
            kv["pf_ranks"] = pf_ranks
        gens = [g for r, _, g in engines if g and not (pd and r == "prefill")]
        if gens:
            kv["gen_tps"] = round(sum(g["gen_tps"] for g in gens), 1)
            kv["gen_reqs"] = sum(g["gen_reqs"] for g in gens)
        return kv

    @staticmethod
    def _root(url: str) -> str:
        """Base without a trailing /v1: /generate does not live under /v1."""
        return url[:-3].rstrip("/") if url.endswith("/v1") else url.rstrip("/")

    @staticmethod
    def _v1(url: str) -> str:
        return url.rstrip("/") if url.endswith("/v1") else url.rstrip("/") + "/v1"

    def _chat_body(self, request: dict, *, stream: bool) -> dict:
        # Scrub for templates that reject a `system` message anywhere but
        # position 0 -- see `_DIALECTS`. Off unless this model needs it: on a
        # template that accepts mid-conversation system turns, demoting them
        # silently rewrites the prompt.
        msgs = request.get("messages", []) or []
        if self.dialect["system_first_only"] and any(
                m.get("role") == "system" for m in msgs[1:]):
            msgs = [m if i == 0 or m.get("role") != "system"
                    else {**m, "role": "user"}
                    for i, m in enumerate(msgs)]
        body = {"model": self.served_model or request.get("model"),
                "messages": msgs}
        if request.get("max_tokens"):
            body["max_tokens"] = request["max_tokens"]
        for k in _PASSTHROUGH + _ENGINE_PREFILL:
            if request.get(k) is not None:
                body[k] = request[k]
        # Translate the effort AFTER the passthrough copy, so the dialect maps
        # the value that is actually on the wire. Unmapped efforts (and every
        # effort on the neutral dialect) go upstream untouched.
        effort = self.dialect["effort"].get(body.get("reasoning_effort"))
        if effort:
            body["reasoning_effort"] = effort
        if stream:
            body["stream"] = True
            # continuous_usage_stats: usage (prompt + cached) on every chunk,
            # so the FIRST chunk can carry the prompt side to the gateway (exact
            # Msh-Usage-Cache-Write-* headers). Only that first one is used;
            # the final usage still comes from the include_usage summary.
            body["stream_options"] = {"include_usage": True,
                                      "continuous_usage_stats": True}
        return body

    def _text_body(self, request: dict) -> dict:
        """Body for the RAW text-completions lane.

        The contract is byte fidelity: `prompt` is forwarded EXACTLY as the
        buyer sent it, no chat template and no normalisation, because the caller
        rendered the template itself and is scoring a span at a known offset.
        A list-of-ints prompt stays pre-tokenised.

        `max_tokens: 0` is preserved rather than dropped: echo-scoring asks for
        no new tokens at all, so the truthiness idiom used on the chat lane
        would wrongly treat 0 as absent."""
        body = {"model": self.served_model or request.get("model"),
                "prompt": request.get("prompt")}
        if request.get("max_tokens") is not None:
            body["max_tokens"] = request["max_tokens"]
        for k in _PASSTHROUGH + _TEXT_PASSTHROUGH:
            if request.get(k) is not None:
                body[k] = request[k]
        # top_logprobs is the chat-lane spelling; the text lane carries the
        # count in `logprobs` itself, so never forward both.
        body.pop("top_logprobs", None)
        return body

    def _generate_body(self, request: dict) -> dict:
        """Translate a span-scoring completion into a native /generate call.

        `prompt` maps to `text` for a string and `input_ids` for token ids,
        keeping pre-tokenised input pre-tokenised, which is the whole reason a
        scorer sends ids. `return_text_in_logprobs` is deliberately unset; see
        _span_logprobs."""
        p = request.get("prompt")
        body: dict = {
            "sampling_params": {
                "max_new_tokens": request.get("max_tokens") or 1,
                "temperature": request.get("temperature", 0),
            },
            "return_logprob": True,
            "logprob_start_len": int(request["logprob_start_len"]),
        }
        if isinstance(p, list) and p and all(isinstance(x, int) for x in p):
            body["input_ids"] = p
        else:
            body["text"] = p
        for k in ("top_p", "top_k", "min_p", "stop", "seed",
                  "repetition_penalty", "frequency_penalty",
                  "presence_penalty"):
            if request.get(k) is not None:
                body["sampling_params"][k] = request[k]
        return body

    async def complete(self, request: dict) -> dict:
        """The two non-streaming lanes: span scoring and raw text completion."""
        url = self._pick()
        model = request.get("model")
        timeout = httpx.Timeout(self.read_timeout, connect=10.0)
        try:
            async with httpx.AsyncClient(timeout=timeout) as c:
                if is_span_scoring(request):
                    r = await c.post(self._root(url) + "/generate",
                                     content=_json_body(self._dp_route(
                                         url, request, self._generate_body(request))),
                                     headers=_JSON_HEADERS)
                    _raise_with_body(r)
                    j = r.json()
                    meta = j.get("meta_info") or {}
                    usage = {
                        "prompt_tokens": max(0, _count(meta.get("prompt_tokens")) or 0),
                        "completion_tokens": max(0, _count(meta.get("completion_tokens")) or 0)}
                    cap = _max_completion(request, "generate")
                    if cap is not None:
                        usage["completion_tokens"] = min(usage["completion_tokens"], cap)
                    usage["total_tokens"] = (usage["prompt_tokens"]
                                             + usage["completion_tokens"])
                    # Native /generate reports the prefix-cache hit as a FLAT
                    # `cached_tokens`, not the nested OpenAI shape the other
                    # lanes give. Without re-nesting it the gateway sees no
                    # cache hit and bills the whole prefix at the full input
                    # rate, which is exactly backwards for span scoring, the
                    # one workload that re-sends an identical multi-thousand
                    # token prefix on every request.
                    # Bounded like every other lane: floored at 0 and held
                    # inside the prompt.
                    prompt_details = _bounded_prompt_details(
                        meta, usage["prompt_tokens"])
                    if prompt_details:
                        usage["prompt_tokens_details"] = prompt_details
                    fr = meta.get("finish_reason")
                    finish = (fr.get("type") if isinstance(fr, dict) else fr) or "stop"
                    return _text_completion(model, j.get("text") or "", usage,
                                            finish, _span_logprobs(meta))

                r = await c.post(self._v1(url) + "/completions",
                                 content=_json_body(self._dp_route(
                                     url, request, self._text_body(request))),
                                 headers=_JSON_HEADERS)
                _raise_with_body(r)
                j = r.json()
            choice = (j.get("choices") or [{}])[0]
            return _text_completion(model, choice.get("text") or "",
                                    _clean_usage(j.get("usage") or {},
                                                 max_completion=_max_completion(request, "text")),
                                    choice.get("finish_reason") or "stop",
                                    choice.get("logprobs"))
        finally:
            self._release(url)

    async def stream(self, request: dict):
        """Yield ("delta", delta_dict) as the serve produces tokens, then
        ("done", output) once with the assembled OpenAI-shaped body."""
        url = self._pick()
        body = self._dp_route(url, request, self._chat_body(request, stream=True))
        text_parts: list[str] = []
        usage: dict = {}
        finish = "stop"
        timeout = httpx.Timeout(self.read_timeout, connect=10.0)
        reasoning_parts: list[str] = []
        tool_calls: list = []
        logprobs_seen = None
        early = None            # first chunk's prompt-side usage (see P.chunk)
        first_delta = True
        try:
            async with httpx.AsyncClient(timeout=timeout) as c:
                async with c.stream("POST", self._v1(url) + "/chat/completions",
                                    content=_json_body(body),
                                    headers=_JSON_HEADERS) as r:
                    if r.status_code >= 400:
                        detail = (await r.aread()).decode("utf-8", "replace")
                        raise ServeError(
                            _client_facing_status(r.status_code, detail),
                            detail[:600])
                    early = _early_usage_from_headers(r.headers)
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            break
                        try:
                            ev = json.loads(payload)
                        except json.JSONDecodeError:
                            continue
                        if ev.get("usage"):
                            if _is_final_usage_event(ev):
                                usage = ev["usage"]
                            elif first_delta and early is None:
                                early = _early_usage_from_chunk(ev["usage"])
                        for ch in ev.get("choices") or []:
                            d = ch.get("delta") or {}
                            out = {}
                            if d.get("content"):
                                text_parts.append(d["content"])
                                out["content"] = d["content"]
                            # Reasoning deltas keep the stream from going silent
                            # while the model thinks; tool_calls are essential
                            # for agentic clients.
                            if d.get("reasoning_content"):
                                reasoning_parts.append(d["reasoning_content"])
                                out["reasoning_content"] = d["reasoning_content"]
                            if d.get("tool_calls"):
                                tool_calls = _merge_tool_calls(
                                    tool_calls, d["tool_calls"])
                                out["tool_calls"] = d["tool_calls"]
                            if ch.get("logprobs") is not None:
                                logprobs_seen = ch["logprobs"]
                            if out:
                                # choice-level logprobs ride beside the delta so
                                # a streaming buyer gets them per chunk, not
                                # just on the terminal frame
                                payload = {"delta": out,
                                           "logprobs": ch.get("logprobs")}
                                if first_delta:
                                    first_delta = False
                                    if early is not None:
                                        payload["usage"] = early
                                yield "delta", payload
                            if ch.get("finish_reason"):
                                finish = ch["finish_reason"]
        finally:
            self._release(url)

        msg = {"role": "assistant", "content": "".join(text_parts)}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        if reasoning_parts:
            msg["reasoning_content"] = "".join(reasoning_parts)
        yield "done", _chat_completion(
            request.get("model"), _assistant_message(msg),
            _clean_usage(usage, max_completion=_max_completion(request, "chat")) if usage else {
                "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            finish, logprobs_seen)


# --------------------------------------------------------------------- session
async def _serve_one(ws, frame, backend: Serve, load: Load):
    corr = frame["corr_id"]
    request = frame.get("request") or {}
    rid = request.get("engy_request_id") or uuid.uuid4().hex
    load.start()
    try:
        # Report the acquire from INSIDE the try: `load.start()` has already
        # incremented, so anything raised here must still reach `finally` or the
        # slot leaks.
        load.kick()
        if is_text_completion(request):
            # Both raw-completion lanes answer in one shot. Streaming a span
            # score is meaningless: max_tokens is 0 and the payload is the
            # logprob array, not tokens.
            output = await backend.complete(request)
            await ws.send(json.dumps(P.response(corr, rid, {}, output=output)))
        else:
            async for kind, payload in backend.stream(request):
                if kind == "delta":
                    await ws.send(json.dumps(P.chunk(
                        corr, payload["delta"],
                        logprobs=payload.get("logprobs"),
                        usage=payload.get("usage"))))
                else:
                    await ws.send(json.dumps(
                        P.response(corr, rid, {}, output=payload)))
    except asyncio.CancelledError:
        # The buyer is gone. Unwinding here tears down the upstream stream,
        # which makes the engine abort the generation and free the KV slot.
        raise
    except Exception as e:
        try:
            await ws.send(json.dumps(P.response(
                corr, rid, {}, error={"message": str(e)[:500],
                                      "type": type(e).__name__,
                                      "status": getattr(e, "status", None)})))
        except Exception:
            pass
        print(f"[tee_miner] serve error: {_log_safe_error(e)}", flush=True)
    finally:
        # MUST be in `finally`: a slot leaked on the error path would shrink the
        # advertised capacity permanently, and the count only ever drifts one
        # way, so the miner would slowly strangle itself.
        load.done()
        load.kick()


async def _backlog_watch(load: Load, backend, interval: float = BACKLOG_PUSH_S):
    """Process-wide: push a kv frame to every leg when the engine's prefill
    backlog moved (see BACKLOG_PUSH_S). Never raises out of the loop."""
    if backend is None or interval <= 0:
        return
    last = None
    last_t = 0.0
    while True:
        await asyncio.sleep(interval)
        try:
            kv = await backend.kv_load()
        except asyncio.CancelledError:
            raise
        except Exception:
            continue
        if not isinstance(kv, dict) or "uncached" not in kv:
            continue
        cur = int(kv["uncached"])
        now = time.monotonic()
        if backlog_moved(last, cur) or (now - last_t) >= BACKLOG_PUSH_MAX_S:
            await load.push_kv(kv)
            last, last_t = cur, now


async def _heartbeat(ws, interval: float, load: Load, cap: dict, backend=None):
    try:
        while True:
            await asyncio.sleep(interval)
            kv = await backend.kv_load() if backend is not None else None
            await ws.send(json.dumps(P.heartbeat(
                inflight=load.inflight, idle_seconds=load.idle_seconds(),
                capacity=cap, kv=kv)))
    except (websockets.ConnectionClosed, asyncio.CancelledError):
        pass


async def _retire(ws, hb, serving: dict, load: Load, tag: str,
                  grace: float = DRAIN_GRACE_S):
    """A drained leg keeps serving what it already accepted, then closes.

    It stays attached on purpose: the gateway worker behind it must keep
    receiving load reports until the last request lands. Closing at the drain
    instant is what 504s every in-flight request.

    `grace` bounds that wait, and is sized from the longest generation this
    deployment serves rather than picked as a round number — see
    DRAIN_GRACE_S. Anything below it hands the same 504 back on a slower path:
    the request is cut while the gateway is still waiting for it.
    """
    deadline = time.time() + grace
    try:
        while serving and time.time() < deadline:
            await asyncio.sleep(0.5)
    finally:
        hb.cancel()
        load.detach(ws)
        try:
            await ws.close()
        except Exception:
            pass
        left = len(serving)
        print(f"[tee_miner] {tag} retired"
              + (f" with {left} still in flight" if left else ""), flush=True)


class _LegRotation:
    """One leg's self-retirement (see LEG_ROTATE_S). After `after` seconds it
    waits up to LEG_ROTATE_IDLE_WAIT_S for this leg's in-flight requests to be
    gone; past that it turns on `bouncing` (_session answers new SERVEs with
    _ROTATING_ERROR) and waits up to LEG_ROTATE_DRAIN_S for them to finish.
    Then it marks `rotated` and closes the socket, which ends _session; the leg
    loop re-dials.

    `bouncing` is turned on BEFORE the final emptiness check, so a SERVE that
    arrives between the check and the close is handed back, never cut."""

    def __init__(self, ws, serving: dict, after: float, tag: str):
        self.bouncing = False
        self.rotated = False
        self.task = asyncio.create_task(self._run(ws, serving, after, tag))

    @staticmethod
    async def _until_empty(serving: dict, timeout: float) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        while serving:
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            await asyncio.wait(set(serving.values()), timeout=left,
                               return_when=asyncio.FIRST_COMPLETED)
        return True

    async def _run(self, ws, serving: dict, after: float, tag: str) -> None:
        await asyncio.sleep(after)
        idle = await self._until_empty(serving, LEG_ROTATE_IDLE_WAIT_S)
        self.bouncing = True
        if not idle:
            print(f"[tee_miner] {tag} rotating after {after / 3600:.1f}h; no idle "
                  f"moment in {LEG_ROTATE_IDLE_WAIT_S:.0f}s, handing new requests "
                  f"back while {len(serving)} finish", flush=True)
        if not await self._until_empty(serving, LEG_ROTATE_DRAIN_S):
            print(f"[tee_miner] {tag} rotation drain cap {LEG_ROTATE_DRAIN_S:.0f}s "
                  f"reached with {len(serving)} still in flight; rotating anyway",
                  flush=True)
        self.rotated = True
        print(f"[tee_miner] {tag} leg rotated after {after / 3600:.1f}h "
              f"({'idle' if idle else 'drained'}); re-dialing", flush=True)
        try:
            await ws.close()
        except Exception:
            pass


_worker_id_announced = False


def _announce_worker_id(worker_id, worker_name) -> None:
    global _worker_id_announced
    if _worker_id_announced:
        return
    _worker_id_announced = True
    print(f"[tee_miner] worker_id={worker_id or 'unknown'} "
          f"worker_name={worker_name}", flush=True)


async def _session(ws, cfg, cap, load: Load, tag: str,
                   rotate_after: float | None = None) -> bool:
    """One leg. Returns True if the gateway asked us to rotate (RECONNECT), in
    which case this leg is handed to _retire and the caller must NOT close it.
    With `rotate_after`, the leg also retires itself at that age (LEG_ROTATE_S);
    that ends the session normally (False) with nothing in flight."""
    load.attach(ws)
    await ws.send(json.dumps(P.hello(
        cfg["miner_key"], cfg["model"], cfg["model_root"], hw=cfg["hw"],
        capacity=cap, worker_name=cfg["worker_name"],
        worker_id=cfg.get("worker_id"),
        miner_version=cfg.get("miner_version", MINER_VERSION))))
    print(f"[tee_miner] {tag} HELLO sent (max_inflight={cap['max_inflight']}, "
          f"miner_version={cfg.get('miner_version', MINER_VERSION)})",
          flush=True)
    hb = asyncio.create_task(
        _heartbeat(ws, cfg.get("hb_s", HEARTBEAT_S), load, cap, cfg["backend"]))
    serving: dict[str, asyncio.Task] = {}
    drained = False
    rot = (_LegRotation(ws, serving, rotate_after, tag)
           if rotate_after is not None else None)
    try:
        async for msg in ws:
            frame = json.loads(msg)
            t = frame.get("type")
            if t == P.SERVE:
                corr = frame["corr_id"]
                if rot is not None and rot.bouncing:
                    # This leg is retiring: hand the request back before its
                    # first token so the gateway serves it on another worker.
                    req = frame.get("request") or {}
                    rid = req.get("engy_request_id") or uuid.uuid4().hex
                    try:
                        await ws.send(json.dumps(P.response(
                            corr, rid, {}, error=_ROTATING_ERROR)))
                    except Exception:
                        pass
                    continue
                task = asyncio.create_task(
                    _serve_one(ws, frame, cfg["backend"], load))
                serving[corr] = task
                task.add_done_callback(lambda _t, c=corr: serving.pop(c, None))
            elif t == P.CANCEL:
                task = serving.get(frame.get("corr_id") or "")
                if task is not None:
                    task.cancel()
            elif t == P.PING:
                kv = await cfg["backend"].kv_load()
                await ws.send(json.dumps(P.heartbeat(
                    inflight=load.inflight, idle_seconds=load.idle_seconds(),
                    capacity=cap, kv=kv)))
            elif t == P.RECONNECT:
                # Gateway is draining for a deploy. Return at once so the caller
                # re-dials onto the new colour, but do NOT close this socket:
                # requests still streaming on it would 504 the instant it shut.
                drained = True
                break
            elif t == P.ADMIT:
                print(f"[tee_miner] {tag} ADMITTED", flush=True)
                wid = frame.get("worker_id")
                _announce_worker_id(wid, cfg["worker_name"])
            elif t == P.DENY:
                print(f"[tee_miner] {tag} DENIED: {frame.get('reason')}",
                      flush=True)
                break
    except websockets.ConnectionClosed:
        pass
    finally:
        if rot is not None and not rot.rotated:
            rot.task.cancel()            # the leg ended some other way first
        if drained:
            # Hand the socket to _retire; the caller re-dials at once.
            asyncio.create_task(_retire(ws, hb, serving, load, tag))
        else:
            hb.cancel()
            load.detach(ws)
            lost = len(serving)
            for task in list(serving.values()):
                task.cancel()
            if lost:
                # The gateway is still waiting on every one of these; each
                # becomes a 504 the instant this socket goes. This is the only
                # place that number exists — the gateway logs the 504 but not
                # that a whole leg took the request down with it.
                print(f"[tee_miner] {tag} dropping {lost} in-flight request(s)",
                      flush=True)
    return drained


# WebSocket close codes worth naming in a log line. 1006 is the one that matters
# most here: it is synthesised locally when the transport died WITHOUT a close
# frame — the peer never got to say goodbye. A gateway that keeps writing SERVE
# frames into such a socket sees the writes succeed (they land in the kernel
# buffer) and only discovers the leg is gone when its own keepalive gives up,
# 20-40 s later. Every request dispatched in that window 504s having never
# reached the serve.
_CLOSE_NAMES = {
    1000: "normal", 1001: "going away", 1002: "protocol error",
    1003: "unsupported data", 1005: "no status",
    1006: "abnormal - transport died, no close frame",
    1007: "invalid payload", 1008: "policy violation",
    1009: "message too big", 1010: "extension negotiation failed",
    1011: "server error or keepalive timeout", 1012: "service restart",
    1013: "try again later", 1015: "TLS failure",
}


def _close_note(ws) -> str:
    """Human-readable close code + reason, for a log line that can be triaged
    without a packet capture."""
    if ws is None:
        return "never connected"
    code = getattr(ws, "close_code", None)
    if code is None:
        return "close code unknown"
    reason = (getattr(ws, "close_reason", "") or "").strip()
    note = f"close {code} ({_CLOSE_NAMES.get(code, 'unspecified')})"
    return f"{note} {reason!r}" if reason else note


# Half the legs through the load balancer, half through Cloudflare, in an order
# shuffled per worker: a stall on one edge cuts at most half of a worker's legs,
# and a different half on each worker. A door that will not open hands its legs
# to the other one until its bench runs out.
DEFAULT_GW = "wss://lb.engy.ai/gw,wss://api.engy.ai/gw"
# A door that fails to OPEN this many times in a row is benched...
_DOOR_OPEN_FAILS = 2
# ...for this long, doubling on each bench up to the cap, so a door that is
# down for hours is retried a few times an hour rather than on every re-dial.
_DOOR_BENCH_S = 60.0
_DOOR_BENCH_MAX_S = 900.0


def _host(url: str) -> str:
    return url.split("://", 1)[-1].split("/", 1)[0]


def _clean(urls) -> list[str]:
    return [u.strip().rstrip("/") for u in urls if u and u.strip()]


class Doors:
    """The gateway doors this worker dials, and which of them are failing.

    The spec is `primary[,primary...][|backup[,backup...]]`. Every door reaches
    the same gateway through its own edge.

    Legs live on the primaries. With one primary that is every leg; with
    several, each gets an equal share of slots (a door listed twice gets twice
    the share), shuffled with a seed from this worker's id: stable across
    restarts, different between workers, so every gateway process receives
    legs through every primary.

    Backups carry nothing while a primary opens. A door that fails to open
    _DOOR_OPEN_FAILS times in a row is benched, and its legs dial the next
    primary, then the backups, until the bench runs out. They go home on their
    next dial after that; a live leg is never torn down to move it. This is the
    way out for networks that cannot reach the primary at all (on some
    mainland China networks lb.engy.ai does not resolve).

    Only a failed OPEN counts against a door. A session that opened and was
    later cut is the edge doing what it does, and is no reason to leave it."""

    def __init__(self, urls, seed: str = "", clock=time.monotonic, backups=()):
        self.slots = _clean(urls)
        backups = [u for u in _clean(backups) if u not in self.slots]
        if not self.slots:                  # "|x": a backup with no primary
            self.slots, backups = backups, []
        if not self.slots:
            raise ValueError("no gateway door configured")
        self.primaries = list(dict.fromkeys(self.slots))   # distinct, in order
        self.backups = list(dict.fromkeys(backups))
        self.urls = self.primaries + self.backups
        self._seed = seed
        self._clock = clock
        self._fails = dict.fromkeys(self.urls, 0)
        self._until = dict.fromkeys(self.urls, 0.0)
        self._bench = dict.fromkeys(self.urls, _DOOR_BENCH_S)

    @classmethod
    def parse(cls, spec: str, seed: str = "", clock=time.monotonic):
        primary, _, backup = spec.partition("|")
        return cls(primary.split(","), seed, clock, backup.split(","))

    def homes(self, n: int) -> list[str]:
        """Leg i's home door, for an n-leg dial. Always a primary."""
        k = len(self.slots)
        slots = [self.slots[j % k] for j in range(n)]
        random.Random(f"{self._seed}:{n}").shuffle(slots)
        return slots

    def benched(self, url: str) -> bool:
        return self._clock() < self._until[url]

    def pick(self, home: str) -> str:
        """The door a leg should dial now: its home unless the home is benched,
        then the primaries after it, then the backups. All benched: the one
        back soonest."""
        i = self.primaries.index(home)
        order = self.primaries[i:] + self.primaries[:i] + self.backups
        for u in order:
            if not self.benched(u):
                return u
        return min(order, key=lambda u: self._until[u])

    def opened(self, url: str):
        self._fails[url] = 0
        self._bench[url] = _DOOR_BENCH_S

    def failed(self, url: str):
        if self.benched(url):
            # Legs that dialed before the bench landed are still failing in.
            # They are the same outage, not a reason to bench it for longer.
            return
        self._fails[url] += 1
        if self._fails[url] < _DOOR_OPEN_FAILS:
            return
        bench = self._bench[url]
        self._until[url] = self._clock() + bench
        self._bench[url] = min(bench * 2, _DOOR_BENCH_MAX_S)
        self._fails[url] = 0
        print(f"[tee_miner] door {_host(url)} failed to open "
              f"{_DOOR_OPEN_FAILS}x in a row; benched {bench:.0f}s, its legs "
              "dial the other doors meanwhile", flush=True)

    def by_preference(self) -> list[str]:
        """Doors for a one-shot request like /gw/meta: open ones first,
        primaries before backups."""
        return sorted(self.urls, key=lambda u: (self.benched(u),
                                                self.urls.index(u)))


async def _leg(i: int, n: int, cfg, cap, load: Load):
    doors: Doors = cfg["doors"]
    home = doors.homes(n)[i]
    while True:
        door = doors.pick(home)
        url = door if n <= 1 else f"{door}/{i}"
        tag = f"gw{i}@{_host(door)}"
        ws = None
        try:
            ws = await websockets.connect(
                url, ping_interval=15, ping_timeout=60,
                close_timeout=10, max_queue=128,
                # websockets caps inbound frames at 1 MiB by default, which is
                # smaller than a long-context request: ~156k prompt tokens is
                # already ~1 MiB of JSON. The oversized frame closes the
                # session, so the gateway books the worker as timed out and
                # answers 504 for a request the serve never even received.
                max_size=64 * 1024 * 1024)
            doors.opened(door)
            # A fresh random lifetime per dial (LEG_ROTATE_S).
            drained = await _session(ws, cfg, cap, load, tag,
                                     rotate_after=leg_lifetime())
            if drained:
                # _retire owns the socket now. Re-dial immediately so the
                # replacement leg lands on the new colour without a gap.
                print(f"[tee_miner] {tag} draining; re-dialing now", flush=True)
                continue
            await ws.close()
            # `except websockets.ConnectionClosed: pass` in _session swallows a
            # clean 1000, an abnormal 1006 and a server-side 1011 alike, so a
            # bare "session ended" cannot tell a normal rotation from a dropped
            # connection. That gap is why a 504 had to be diagnosed from a
            # duration histogram instead of from the reason. Print the code.
            print(f"[tee_miner] {tag} session ended; {_close_note(ws)}; "
                  f"reconnecting", flush=True)
        except Exception as e:
            if ws is None:              # never opened: a mark against the door
                doors.failed(door)
            else:
                try:
                    await ws.close()
                except Exception:
                    pass
            print(f"[tee_miner] {tag} disconnected: {e!r}; {_close_note(ws)}",
                  flush=True)
        await asyncio.sleep(0.5)


def _split_capacity(capacity: dict, n: int) -> dict:
    """Per-leg capacity for an n-leg dial: each leg enforces its share of
    max_inflight. Ceil, so the legs together never advertise less than the
    real total."""
    if n <= 1 or not capacity.get("max_inflight"):
        return capacity
    cap = dict(capacity)
    cap["max_inflight"] = -(-int(cap["max_inflight"]) // n)
    return cap


def _fetch_worker_count(gws) -> int | None:
    """One leg per gateway worker process, so we receive all buyer traffic; a
    single-dial miner only ever lands on worker 0.

    `gws` is one door or several; they reach the same gateway, so the first
    that answers decides.

    Returns None (not 1) when /gw/meta is unreachable, so the supervisor KEEPS
    the current count on a transient failure instead of collapsing a live
    multi-worker miner to a single leg — dropping legs 1..N-1 504s their
    in-flight streams and sheds capacity (measured on the reference miner:
    under load the sole /gw/meta responder CPU-saturates, the GET times out,
    and the fallback-to-1 flapping cost ~60% of fleet throughput)."""
    n = _env("ENGY_GW_WORKERS")
    if n:
        return max(1, int(n))
    for gw in ([gws] if isinstance(gws, str) else gws):
        try:
            meta = gw.replace("wss://", "https://").replace("ws://", "http://") + "/meta"
            r = httpx.get(meta, timeout=5.0)
            r.raise_for_status()
            return max(1, min(int((r.json() or {}).get("workers") or 1), 64))
        except Exception:
            continue
    return None


# How often the supervisor re-reads /gw/meta so a gateway worker-count change
# (a scale event) is picked up without a miner restart, and re-probes the
# serve's /health.
META_RECHECK_S = 5.0
# Backend health gate: an OOM/hang is detected within ~META_RECHECK_S and every
# leg drops so the gateway routes buyers elsewhere; _HEALTH_OK_STREAK
# consecutive good probes are required before reconnecting, to ride out a
# flapping/relaunching backend.
_HEALTH_OK_STREAK = 2
# Consecutive TIMED-OUT probes before withdrawing. 1 is too trigger-happy: on
# prod kimi-k3, 58 of 69 /health stalls were a single missed probe (13-19 s)
# that cleared itself, while the real faults — a hung detokenizer — ran 34 s and
# 72 s. At the 8 s timeout + 5 s interval cadence, 2 means ~26 s, just past
# sglang's own 20 s detokenizer watchdog.
_HEALTH_FAIL_STREAK = 2
# ...and then only if the SCHEDULER has gone quiet too. A stall that /get_load
# rides out still withdraws once it has lasted this long, so a genuinely wedged
# serve — the known O(N^2) detokenizer hang keeps scheduling while it serves
# nobody — is still caught. 120 s is ~4.6x the old trip point and past every
# self-clearing stall on record (13-19 s typical, 72 s worst), so it is a
# backstop, not the primary detector.
_HEALTH_STALL_MAX_S = 120.0
# While riding a stall out, say so at most this often.
_HEALTH_NOTE_S = 30.0


class _HealthGate:
    """Should the miner be withdrawn right now? One probe outcome per tick.

    The three probe outcomes are not symmetric:

    - 'dead'    connection refused/reset or /health non-200. Unambiguous, and
                back in milliseconds — withdraw on the first one.
    - 'ok'      clears the gate; reconnect after _HEALTH_OK_STREAK of them.
    - 'timeout' NOT proof of anything. sglang's /health round-trips through the
                DETOKENIZER, so it stalls whenever the detokenizer is behind,
                which a healthy worker does routinely. Withdrawing on two of
                them cancels every leg, and the gateway books each in-flight
                request as `504 miner timeout or disconnect`: all 5 of the 504s
                the Ornith canary served across 1183 requests were this, with
                no backend fault behind any of them (the largest prompt in any
                failure window was 379 tokens, and a 1421-request load test
                never tripped it once).

    So on a timeout, ask the scheduler directly via /get_load before believing
    /health. If it answers, the backend is alive and busy, not dead: stay up
    and let the in-flight work finish. Only a stall where /get_load has gone
    quiet TOO, or one that outlasts _HEALTH_STALL_MAX_S however lively
    /get_load looks, is treated as a fault."""

    def __init__(self, backend, *, clock=time.monotonic):
        self._backend = backend
        self._clock = clock
        self.down = False
        self.ok_streak = 0
        self.fail_streak = 0
        self._stall_since = None
        self._last_note = 0.0

    async def update(self, state: str) -> bool:
        """Fold in one probe outcome; returns True while legs must stay down."""
        if state == "ok":
            self.ok_streak += 1
            self.fail_streak = 0
            self._stall_since = None
            self._last_note = 0.0
            if self.down and self.ok_streak >= _HEALTH_OK_STREAK:
                self.down = False
                print("[tee_miner] backend RECOVERED — reconnecting legs",
                      flush=True)
            return self.down
        self.ok_streak = 0
        self.fail_streak += 1
        now = self._clock()
        if self._stall_since is None:
            self._stall_since = now
        if self.down:
            return True      # already withdrawn; recovery is ok_streak's job
        why = await self._verdict(state, now - self._stall_since)
        if why:
            self.down = True
            print("[tee_miner] backend UNHEALTHY (%s) — disconnecting all legs"
                  % why, flush=True)
        return self.down

    async def _verdict(self, state: str, stalled: float):
        """A reason to withdraw, or None to stay up. Consults /get_load ONLY
        once /health has timed out _HEALTH_FAIL_STREAK times running."""
        if state == "dead":
            return "dead"
        if self.fail_streak < _HEALTH_FAIL_STREAK:
            return None
        if not await self._backend.scheduler_alive():
            return ("/health timeout x%d for %.0fs and /get_load silent too"
                    % (self.fail_streak, stalled))
        if stalled >= _HEALTH_STALL_MAX_S:
            return ("/health timeout x%d — /get_load still answers, but %.0fs "
                    "of stall is a wedge" % (self.fail_streak, stalled))
        self._note(stalled)
        return None

    def _note(self, stalled: float):
        now = self._clock()
        if self._last_note and now - self._last_note < _HEALTH_NOTE_S:
            return
        self._last_note = now
        print("[tee_miner] /health stalled %.0fs (timeout x%d) but /get_load "
              "answers — scheduler alive, staying up"
              % (stalled, self.fail_streak), flush=True)


async def _supervise(cfg, capacity: dict, load: Load):
    """Leg supervisor, ported from the reference miner.

    Two jobs beyond keeping N legs dialed:
    - Backend health gate (_HealthGate): when the serve OOMs or wedges,
      DISCONNECT every leg so the gateway stops routing buyers here (the
      alternative is advertising a dead backend and 502ing everything). A
      /health stall alone is not that — it is confirmed against /get_load
      first, since cancelling legs 504s whatever they were serving. Reconnect
      only after _HEALTH_OK_STREAK consecutive good probes.
    - Incremental leg management keyed by worker INDEX: a gateway scale event
      adds legs for new workers and drops legs for removed ones, but never
      touches an existing leg — cancelling a live leg 504s its streams.
    """
    backend: Serve = cfg["backend"]
    # Held on a local so the task lives as long as the supervisor.
    _bw = (asyncio.create_task(_backlog_watch(load, backend))
           if BACKLOG_PUSH_S > 0 else None)
    legs: dict[int, asyncio.Task] = {}
    cur_n = 0
    # Startup bootstrap: retry /gw/meta before committing, so leg 0 is created
    # with the split for the REAL worker count. Existing legs keep their
    # capacity, so a wrong first split would stick.
    fetched = None
    for _ in range(3):
        fetched = await asyncio.to_thread(
            _fetch_worker_count, cfg["doors"].by_preference())
        if fetched is not None:
            break
        await asyncio.sleep(1.0)
    gate = _HealthGate(backend)
    try:
        while True:
            if await gate.update(await backend.probe()):
                if legs:
                    for t in legs.values():
                        t.cancel()
                    await asyncio.gather(*legs.values(), return_exceptions=True)
                    legs.clear()
                    cur_n = 0
                await asyncio.sleep(META_RECHECK_S)
                continue
            # KEEP the current count on a transient meta failure (None); fall
            # back to 1 only at startup, when no count has ever resolved.
            n = fetched if fetched is not None else (cur_n or 1)
            if n != cur_n or any(t.done() for t in legs.values()):
                cap = _split_capacity(capacity, n)
                for i in range(n):              # add missing / dead legs
                    if i not in legs or legs[i].done():
                        legs[i] = asyncio.create_task(_leg(i, n, cfg, cap, load))
                for i in [i for i in legs if i >= n]:   # drop removed workers
                    legs[i].cancel()
                    legs.pop(i)
                if n != cur_n:
                    homes = cfg["doors"].homes(n)
                    print("[tee_miner] legs -> doors: " + " ".join(
                        f"{i}:{_host(h)}" for i, h in enumerate(homes)),
                        flush=True)
                if cur_n and n != cur_n:
                    print(f"[tee_miner] worker count {cur_n} -> {n} "
                          f"({'added' if n > cur_n else 'removed'} legs, "
                          "existing kept)", flush=True)
                cur_n = n
            await asyncio.sleep(META_RECHECK_S)
            fetched = await asyncio.to_thread(
                _fetch_worker_count, cfg["doors"].by_preference())
    finally:
        for t in legs.values():
            t.cancel()
        await asyncio.gather(*legs.values(), return_exceptions=True)


# ------------------------------------------------------------------------ main
def _csv(v) -> list[str]:
    return [u.strip() for u in (v or "").split(",") if u.strip()]


def main(argv=None):
    p = argparse.ArgumentParser(
        description="engy tee_miner (gateway leg for a TEE-attested worker)")
    p.add_argument("--gw", default=_env("ENGY_GW_URL", DEFAULT_GW),
                   help="gateway doors: primary[,primary..][|backup[,..]]")
    p.add_argument("--model", default=_env("ENGY_MODEL", "glm-5.2"))
    p.add_argument("--miner-key", "--miner_key", dest="miner_key", default=None,
                   help="default $ENGY_MINER_KEY, injected on a TEE worker")
    p.add_argument("--worker-name", "--worker_name", dest="worker_name",
                   default=None, help="default $ENGY_WORKER_NAME")
    p.add_argument("--worker-id", "--worker_id", dest="worker_id",
                   default=None, help="default $ENGY_WORKER_ID")
    p.add_argument("--serve-url", dest="serve_url",
                   default=_env("ENGY_SERVE_URL", "http://127.0.0.1:8000"),
                   help="local serve base url, comma-separated for several")
    p.add_argument("--health-urls", dest="health_urls",
                   default=_env("ENGY_HEALTH_URLS", ""),
                   help="engine base urls that must ALL answer /health, in "
                        "addition to --serve-url (e.g. the prefill and decode "
                        "engines behind an sgl-router), comma-separated")
    p.add_argument("--load-urls", dest="load_urls",
                   default=_env("ENGY_LOAD_URLS", ""),
                   help="engine base urls to read KV load from instead of "
                        "--serve-url, comma-separated")
    p.add_argument("--served-model", dest="served_model",
                   default=_env("ENGY_SERVED_MODEL"),
                   help="the serve's --served-model-name, if it differs")
    p.add_argument("--checkpoint", default=_env("ENGY_CHECKPOINT", ""),
                   help="checkpoint dir, for the model_root identity only")
    p.add_argument("--max-inflight", type=int,
                   default=int(_env("ENGY_MAX_INFLIGHT", "32")))
    p.add_argument("--context-length", type=int,
                   default=int(_env("ENGY_CONTEXT_LENGTH", "0")) or None)
    p.add_argument("--read-timeout", type=float,
                   default=float(_env("ENGY_READ_TIMEOUT", "1800")))
    p.add_argument("--modalities", default=_env("ENGY_MODALITIES", "text"),
                   help="comma-separated input modalities the serve accepts, "
                        "e.g. 'text,image' for a VLM serve (default: text)")
    p.add_argument("--dialect", default=_env("ENGY_TEMPLATE_DIALECT"),
                   help="force a chat-template dialect (see _DIALECTS) instead "
                        "of matching on the model id")
    args = p.parse_args(argv)

    miner_key = _resolve_miner_key(args.miner_key)
    serve_urls = [u.strip() for u in args.serve_url.split(",") if u.strip()]
    worker_name = _resolve_worker_name(args.worker_name, args.model, serve_urls)

    worker_id = args.worker_id or _env("ENGY_WORKER_ID") or None

    cap = {"max_inflight": args.max_inflight,
           # Rides undivided past _split_capacity: the gateway routes on the
           # per-leg share but records the total on the worker, and denies the
           # HELLO outright ("capacity.max_inflight_total not declared").
           "max_inflight_total": args.max_inflight}
    if args.context_length:
        cap["context_length"] = args.context_length
    mods = [s.strip() for s in (args.modalities or "").split(",") if s.strip()]
    if mods and mods != ["text"]:       # text-only is the registry default
        cap["input_modalities"] = mods
    # Shape limits (max_input_tokens / max_output_tokens / max_request_s) are
    # operator-owned per-model spec, injected by the gateway from the models
    # table. Self-reported values for those keys are ignored, so we omit them.

    cfg = {
        "gw": args.gw,
        # Seeded by worker name: the same legs take the same doors after a
        # restart, while different workers spread differently.
        "doors": Doors.parse(args.gw, seed=worker_name),
        "model": args.model,
        "miner_key": miner_key,
        "worker_name": worker_name,
        "worker_id": worker_id,
        "model_root": _model_root(args.checkpoint),
        "hw": _detect_hw(),
        "backend": Serve(serve_urls, args.served_model, args.read_timeout,
                         resolve_dialect(args.model, args.dialect),
                         health_urls=_csv(args.health_urls),
                         load_urls=_csv(args.load_urls)),
        "hb_s": HEARTBEAT_S,
    }

    # The supervisor splits max_inflight per leg (each leg advertises its SHARE,
    # not the whole thing — advertising the full value on every leg tells the
    # gateway this worker can take n times what it can), re-reads the worker
    # count for scale events, and health-gates the legs on the serve's /health.
    load = Load()
    print(f"[tee_miner] supervising legs via "
          f"{', '.join(_host(u) for u in cfg['doors'].urls)} as {cfg['model']} "
          f"worker={worker_name} "
          f"root={cfg['model_root'][:12]} serves={serve_urls} "
          f"health+={cfg['backend'].health_urls or '-'} "
          f"load={cfg['backend'].load_urls} "
          f"total_inflight={cap['max_inflight']} "
          f"modalities={mods or ['text']}", flush=True)
    hw = cfg["hw"]
    print(f"[tee_miner] hw: {hw.get('gpus')} | {hw.get('gpu_mem_gb')}GB/gpu | "
          f"{hw.get('cpus')} cpu | {hw.get('ram_gb')}GB ram | "
          f"cc={hw.get('tee', {}).get('gpu_cc', '?')} "
          f"multigpu={hw.get('tee', {}).get('gpu_cc_multigpu', '?')}",
          flush=True)

    asyncio.run(_supervise(cfg, cap, load))


if __name__ == "__main__":
    main()
