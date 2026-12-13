"""Conversation affinity: the key, and how strongly a session sticks."""

from __future__ import annotations

from dio.affinity import affinity_key
from dio.scheduler import Scheduler

SYSTEM = {"role": "system", "content": "You are a coding agent. " * 100}


def chat(task: str, *later: str) -> dict:
    messages = [SYSTEM, {"role": "user", "content": task}]
    for text in later:
        messages += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": text}]
    return {"messages": messages}


def test_sessions_that_share_a_long_system_prompt_get_different_keys():
    assert affinity_key(chat("fix the parser")) != affinity_key(chat("write the docs"))


def test_key_is_stable_across_turns():
    assert affinity_key(chat("fix the parser")) == affinity_key(
        chat("fix the parser", "now add a test", "run it")
    )


def test_an_explicit_session_id_wins():
    assert affinity_key(chat("a"), "s1") == affinity_key(chat("b"), "s1")
    assert affinity_key({"prompt_cache_key": "k", **chat("a")}) == affinity_key({"prompt_cache_key": "k"})


def _pinned_scheduler(**options) -> Scheduler:
    sched = Scheduler(admission_off=True, use_engine_metrics=False, initial_slope=10.0, **options)
    sched.register("a")
    sched.register("b")
    return sched


def test_a_session_stays_put_under_moderate_load_when_requests_are_slow():
    # ~10 s per request: a fixed 200 ms bonus would be lost in the noise.
    sched = _pinned_scheduler()
    first, _ = sched.pick("p", tokens=1000, affinity_key="session")
    again, decision = sched.pick("p", tokens=1000, affinity_key="session")
    assert again == first and decision.affinity_hit


def test_a_session_moves_when_its_engine_backs_up():
    sched = _pinned_scheduler()
    first, _ = sched.pick("p", tokens=1000, affinity_key="session")
    for _ in range(8):
        sched.predictors[first].pending += 1
    moved, _ = sched.pick("p", tokens=1000, affinity_key="session")
    assert moved != first
