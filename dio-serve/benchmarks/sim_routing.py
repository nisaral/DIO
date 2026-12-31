"""Compare routing policies on simulated engines, in virtual time. No GPU, no network.

It drives the real ``dio.scheduler.Scheduler`` (pick / feedback) against a model of
engines with a fixed number of slots, a FIFO queue, a per-session prompt cache and
some slowdown from batching. The model is deliberately simple: use it to compare
policies and catch routing bugs, not to predict real latencies.

    python benchmarks/sim_routing.py               # the standard table
    python benchmarks/sim_routing.py --seeds 3     # quicker
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import random
import statistics
from collections import OrderedDict, deque

from dio.scheduler import Scheduler

try:  # newer versions derive the affinity key from the conversation
    from dio.affinity import affinity_key
except ImportError:  # pragma: no cover - lets the benchmark run against older releases
    affinity_key = None

PREFILL_MS = 0.4  # per uncached prompt token, on a speed-1 engine
DECODE_MS = 8.0  # per output token
BATCH_PENALTY = 0.08  # extra time per additional request already running
CACHE_SESSIONS = 16  # conversations an engine keeps cached
SYSTEM_SLOTS = 2  # distinct shared system prompts an engine keeps cached (shared-prefix runs)

SYSTEM = "You are a coding agent. Follow the repository rules. " * 40  # ~2,000 characters, shared

POLICIES = ("round-robin", "sticky", "least-loaded", "dio")


class Engine:
    def __init__(self, speed: float, slots: int, shared_prefix: bool = False) -> None:
        self.speed, self.slots = speed, slots
        self.shared_prefix = shared_prefix  # does the engine reuse a cached shared system prompt?
        self.systems: "OrderedDict[int, None]" = OrderedDict()  # shared prompts currently cached
        self.active = 0
        self.queue: deque = deque()
        self.cache: "OrderedDict[int, int]" = OrderedDict()  # session -> cached prompt tokens

    def service_ms(self, session: int, prompt_tokens: int, out_tokens: int, system: int = 0) -> float:
        cached = self.cache.pop(session, 0)
        if self.shared_prefix:
            if not cached and system in self.systems:
                cached = len(SYSTEM) // 4  # a new conversation still reuses a cached shared system prompt
            self.systems[system] = None
            self.systems.move_to_end(system)
            while len(self.systems) > SYSTEM_SLOTS:
                self.systems.popitem(last=False)
        self.cache[session] = prompt_tokens + out_tokens
        while len(self.cache) > CACHE_SESSIONS:
            self.cache.popitem(last=False)
        work = PREFILL_MS * max(0, prompt_tokens - cached) + DECODE_MS * out_tokens
        return self.speed * work * (1.0 + BATCH_PENALTY * self.active)


def simulate(
    policy: str, speeds, *, slots=4, sessions=12, turns=8, slow_factor=1.0, seed=0, shared_prefix=False, prompts=1, **options
) -> dict:
    """One run. ``slow_factor`` > 1 slows the first engine after a third of the requests."""
    rng = random.Random(seed)
    engines = {f"e{i}": Engine(s, slots, shared_prefix) for i, s in enumerate(speeds)}
    sched = None
    if policy in ("dio", "dio+blocks"):
        if policy == "dio+blocks":
            options = {"prefix_block_chars": 256, **options}
        sched = Scheduler(admission_off=True, use_engine_metrics=False, **options)
        for wid in engines:
            sched.register(wid)
    rotation = itertools.cycle(engines)
    names = list(engines)

    events: list = []  # (time, order, kind, payload)
    order = itertools.count()
    history = {
        s: [
            {"role": "system", "content": SYSTEM if prompts == 1 else f"Agent {s % prompts} rules. " * 120},
            {"role": "user", "content": f"Task {seed}-{s}: fix the failing test."},
        ]
        for s in range(sessions)
    }
    for s in range(sessions):
        heapq.heappush(events, (rng.uniform(0, 500), next(order), "send", s))

    done, total = 0, sessions * turns
    latencies, chosen = [], {s: [] for s in range(sessions)}

    def start(wid: str, job: tuple, now: float) -> None:
        engine = engines[wid]
        session, prompt_tokens, out_tokens = job[0], job[1], job[2]
        duration = engine.service_ms(session, prompt_tokens, out_tokens, session % prompts)
        engine.active += 1
        heapq.heappush(events, (now + duration, next(order), "done", (wid, job)))

    while events:
        now, _, kind, payload = heapq.heappop(events)
        if kind == "send":
            session = payload
            prompt = "\n".join(f"{m['role']}: {m['content']}" for m in history[session])
            prompt_tokens = len(prompt) // 4
            out_tokens = rng.randint(16, 96)
            feature = prompt_tokens + 128  # what the gateway passes: prompt + max_tokens
            decision = None
            if policy == "round-robin":
                wid = next(rotation)
            elif policy == "sticky":
                wid = names[session % len(names)]
            elif policy == "least-loaded":
                wid = min(names, key=lambda n: (engines[n].active + len(engines[n].queue), rng.random()))
            else:
                extra = {"affinity_key": affinity_key({"messages": history[session]})} if affinity_key else {}
                wid, decision = sched.pick(prompt, tokens=feature, **extra)
            chosen[session].append(wid)
            job = (session, prompt_tokens, out_tokens, now, feature, decision)
            if engines[wid].active < engines[wid].slots:
                start(wid, job, now)
            else:
                engines[wid].queue.append(job)
        else:
            wid, (session, _, _, sent, feature, decision) = payload
            engine = engines[wid]
            engine.active -= 1
            latencies.append(now - sent)
            if sched:
                sched.feedback(wid, now - sent, feature, decision=decision)
            done += 1
            if done == total // 3 and slow_factor > 1:
                engines["e0"].speed *= slow_factor
            if engine.queue:
                start(wid, engine.queue.popleft(), now)
            turn = len(chosen[session])
            if turn < turns:
                history[session] += [
                    {"role": "assistant", "content": "Done. " * 20},
                    {"role": "user", "content": f"Step {turn}: run the tests again."},
                ]
                heapq.heappush(events, (now + rng.uniform(100, 1500), next(order), "send", session))

    latencies.sort()
    per_session = [sum(a != b for a, b in zip(v, v[1:])) for v in chosen.values()]
    return {
        "mean": statistics.fmean(latencies),
        "p95": latencies[int(0.95 * (len(latencies) - 1))],
        "switches": statistics.fmean(per_session),
        "requests": len(latencies),
    }


SCENARIOS = {
    "equal engines": {"speeds": (1.0, 1.0, 1.0)},
    "mixed speeds 1x/2x/3x": {"speeds": (1.0, 2.0, 3.0)},
    "one engine slows 6x": {"speeds": (1.0, 1.0, 1.0), "slow_factor": 6.0},
}
LOADS = {"light": 9, "heavy": 30}


def run(seeds: int = 10) -> dict:
    """{(scenario, load, policy): {"mean", "p95", "switches"}} averaged over seeds."""
    table = {}
    for (scenario, kwargs), (load, sessions) in itertools.product(SCENARIOS.items(), LOADS.items()):
        for policy in POLICIES:
            runs = [simulate(policy, sessions=sessions, seed=s, **kwargs) for s in range(seeds)]
            table[scenario, load, policy] = {
                k: statistics.fmean(r[k] for r in runs) for k in ("mean", "p95", "switches")
            }
    return table


def run_shared_prefix(seeds: int = 10) -> dict:
    """Many short conversations that share one system prompt: does a block-level prefix index help?"""
    table = {}
    for policy in ("round-robin", "least-loaded", "dio", "dio+blocks"):
        runs = [simulate(policy, (1.0, 1.0, 1.0), sessions=40, turns=2, seed=s, shared_prefix=True, prompts=6)
                for s in range(seeds)]
        table[policy] = {k: statistics.fmean(r[k] for r in runs) for k in ("mean", "p95")}
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--shared-prefix", action="store_true",
                    help="short conversations sharing one system prompt; compares dio with and without the block index")
    args = ap.parse_args()
    if args.shared_prefix:
        print(f"6 shared system prompts (engines cache 2), 40 conversations x 2 turns, 3 equal engines ({args.seeds} seeds)")
        for policy, r in run_shared_prefix(args.seeds).items():
            print(f"{policy:14} mean {r['mean']:8.0f} ms   p95 {r['p95']:8.0f} ms")
        return
    table = run(args.seeds)
    print(f"mean / p95 latency in ms (engine switches per session), {args.seeds} seeds")
    print(f"{'scenario':24}{'load':7}" + "".join(f"{p:>24}" for p in POLICIES))
    for scenario, load in itertools.product(SCENARIOS, LOADS):
        cells = []
        for policy in POLICIES:
            r = table[scenario, load, policy]
            cells.append(f"{r['mean']:7.0f} /{r['p95']:7.0f} ({r['switches']:.1f})")
        print(f"{scenario:24}{load:7}" + "".join(f"{c:>24}" for c in cells))


if __name__ == "__main__":
    main()
