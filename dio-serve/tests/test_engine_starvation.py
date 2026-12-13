"""An engine must not be written off before, or because of, a single measurement."""

from __future__ import annotations

from collections import Counter

from dio.scheduler import Scheduler


def _scheduler(**options) -> Scheduler:
    sched = Scheduler(admission_off=True, use_engine_metrics=False, **options)
    sched.register("e0")
    sched.register("e1")
    return sched


def _serve(sched: Scheduler, requests: int, latency_ms, start: int = 0) -> Counter:
    """One request at a time; returns how many each engine got."""
    chosen: Counter = Counter()
    for i in range(start, start + requests):
        worker, decision = sched.pick("p", tokens=700, affinity_key=f"s{i}")
        chosen[worker] += 1
        sched.feedback(worker, latency_ms(worker, i), 700, decision=decision)
    return chosen


def test_the_second_engine_is_tried_even_when_the_first_beats_the_cold_start_prior():
    assert _serve(_scheduler(), 10, lambda w, i: 50)["e1"] > 0


def test_a_slow_first_request_does_not_shut_an_engine_out():
    chosen = _serve(_scheduler(), 300, lambda w, i: 30_000 if i == 0 else 50)
    assert chosen["e0"] > 100


def test_a_slow_engine_is_still_avoided_apart_from_occasional_checks():
    chosen = _serve(_scheduler(explore_every=50), 500, lambda w, i: 500 if w == "e1" else 50)
    assert 0 < chosen["e1"] <= 30


def test_exploring_can_be_switched_off():
    chosen = _serve(_scheduler(explore_every=0), 500, lambda w, i: 500 if w == "e1" else 50)
    assert chosen["e1"] <= 2


def test_exploring_never_moves_a_conversation():
    sched = _scheduler(explore_every=1)
    first, decision = sched.pick("p", tokens=700, affinity_key="chat")
    sched.feedback(first, 50, 700, decision=decision)
    for _ in range(5):
        worker, decision = sched.pick("p", tokens=700, affinity_key="chat")
        assert worker == first
        sched.feedback(worker, 50, 700, decision=decision)
