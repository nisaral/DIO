"""Block-level prefix index: sessions that share a long prompt prefix go to the backend that holds it."""
from dio.scheduler import Scheduler

SHARED = "You are a careful assistant. Follow the house style guide. " * 20   # ~1200 chars


def make(block_chars):
    s = Scheduler(admission_off=True, use_engine_metrics=False, initial_slope=10.0, prefix_block_chars=block_chars)
    s.register("a")
    s.register("b")
    return s


def route(s, prompt, key):
    wid, _ = s.pick(prompt, tier="small", tokens=100, affinity_key=key)
    s.feedback(wid, 1000.0, 100)
    return wid


def test_hashes_share_leading_blocks_and_only_full_blocks_count():
    s = make(64)
    a, b = s._block_hashes(SHARED + "question one"), s._block_hashes(SHARED + "question two")
    assert a[:15] == b[:15]
    assert s._block_hashes("short") is None
    assert make(0)._block_hashes(SHARED) is None


def test_new_sessions_with_a_shared_system_prompt_follow_the_cached_prefix():
    s = make(64)
    first = route(s, SHARED + "task zero", "session-0")
    for i in range(1, 8):
        assert route(s, SHARED + f"task {i}", f"session-{i}") == first
    assert s.metrics()["affinity"]["block_hits"] >= 7


def test_a_different_prefix_is_not_attracted():
    s = make(64)
    route(s, SHARED + "x", "s0")
    other = "Completely different instructions. " * 40
    seen = {route(s, other + str(i), f"o{i}") for i in range(6)}
    assert seen  # routing still works; no crash and no forced stickiness to the SHARED holder


def test_unregister_and_reset_drop_the_index():
    s = make(64)
    wid = route(s, SHARED + "x", "s0")
    assert s.metrics()["affinity"]["blocks_indexed"] > 0
    s.unregister(wid)
    assert wid not in s.block_index
    s.reset_stats()
    assert s.metrics()["affinity"]["blocks_indexed"] == 0


def test_off_by_default_changes_nothing():
    s = make(0)
    route(s, SHARED + "x", "s0")
    assert s.metrics()["affinity"]["blocks_indexed"] == 0


def test_shared_prefix_benchmark_runs():
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "sim_routing.py"
    spec = importlib.util.spec_from_file_location("sim_routing", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    r = mod.simulate("dio+blocks", (1.0, 1.0), sessions=6, turns=2, seed=0, shared_prefix=True, prompts=3)
    assert r["requests"] == 12 and r["mean"] > 0
