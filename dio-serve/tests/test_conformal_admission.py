"""Conformal admission: calibrated bound, long-run miss rate, probes, censoring."""
import math
import random

import pytest

from dio.scheduler import AdmissionError, ConformalCalibrator, Scheduler


def test_calibrator_miss_rate_converges_to_alpha_on_drifting_ratios():
    rng = random.Random(7)
    cal = ConformalCalibrator(alpha=0.1, gamma=0.2)
    n = 5000
    for t in range(n):
        score = 500.0
        # Ratio actual/score drifts 2x -> 8x and is heavy-tailed: the model is
        # badly miscalibrated and non-stationary on purpose.
        scale = 2.0 + 6.0 * t / n
        actual = score * scale * math.exp(rng.gauss(0.0, 0.5))
        cal.update(actual, cal.bound(score))
    assert abs(cal.misses / cal.updates - 0.1) < 0.01


def test_calibrator_identity_matches_telescoping_bound():
    rng = random.Random(1)
    cal = ConformalCalibrator(alpha=0.2, gamma=0.1, q0=1.0)
    for _ in range(400):
        cal.update(rng.uniform(100, 5000), cal.bound(300.0))
    # mean(miss) - alpha == (log q_T - log q_0) / (gamma * T), exactly.
    lhs = cal.misses / cal.updates - cal.alpha
    rhs = cal.log_q / (cal.gamma * cal.updates)
    assert lhs == pytest.approx(rhs, abs=1e-9)


def _mk(slo_ms, probe_every=0, alpha=0.1):
    s = Scheduler(
        strategy="nlms",
        admission_off=False,
        admission_mode="conformal",
        slo_ms=slo_ms,
        use_engine_metrics=False,
        cache_bonus_ms=0.0,
        conformal_alpha=alpha,
        conformal_probe_every=probe_every,
    )
    s.register("e0")
    s.register("e1")
    return s


def test_conformal_gate_bounds_slo_misses_among_admitted():
    """Model under-predicts ~5x at cold start; admitted SLO misses stay near alpha."""
    rng = random.Random(3)
    slo = 4000.0
    s = _mk(slo, probe_every=25)
    admitted = missed_slo = rejected = 0
    for i in range(3000):
        tokens = rng.choice([40, 80, 160, 320])
        try:
            wid, dec = s.pick(f"p{i}", tokens=tokens)
        except AdmissionError:
            rejected += 1
            continue
        speed = 12.0 if wid == "e0" else 30.0  # ms/token; e1 is 2.5x slower
        actual = (200.0 + speed * tokens) * math.exp(rng.gauss(0.0, 0.25))
        s.feedback(wid, actual, tokens, decision=dec)
        if not dec.probe:
            admitted += 1
            missed_slo += actual > slo
    assert admitted > 500 and rejected > 0
    # SLO miss among non-probe admissions is bounded by the conformal miss rate.
    assert missed_slo / admitted <= 0.1 + 0.03
    m = s.metrics()
    assert set(m["conformal"]) >= {"e0"}
    assert m["admission"]["conformal_updates"] > 0


def test_closed_gate_recovers_through_probes():
    s = _mk(1000.0, probe_every=5)
    # Backend is far too slow: the gate closes.
    for i in range(200):
        try:
            wid, dec = s.pick(f"a{i}", tokens=100)
        except AdmissionError:
            continue
        s.feedback(wid, 20000.0, 100, decision=dec)
    tail_rejects = 0
    for i in range(50):
        try:
            wid, dec = s.pick(f"b{i}", tokens=100)
            s.feedback(wid, 20000.0, 100, decision=dec)
        except AdmissionError:
            tail_rejects += 1
    assert tail_rejects >= 30  # closed, apart from probes
    # Backend recovers: probes observe it and the gate reopens.
    ok = 0
    for i in range(600):
        try:
            wid, dec = s.pick(f"c{i}", tokens=100)
        except AdmissionError:
            continue
        s.feedback(wid, 300.0, 100, decision=dec)
        ok += not dec.probe
    assert ok > 100
    assert s.admission.conformal_probes > 0


def test_without_probes_closed_gate_stays_closed():
    s = _mk(1000.0, probe_every=0)
    for i in range(200):
        try:
            wid, dec = s.pick(f"a{i}", tokens=100)
        except AdmissionError:
            continue
        s.feedback(wid, 20000.0, 100, decision=dec)
    before = s.admission.admitted
    for i in range(100):
        with pytest.raises(AdmissionError):
            s.pick(f"b{i}", tokens=100)
    assert s.admission.admitted == before


def test_fifo_fallback_when_decision_not_returned():
    s = _mk(1e9)
    wid, dec = s.pick("x", tokens=50)
    assert dec.admit_bound_ms is not None and not dec.probe
    s.feedback(wid, 10.0, 50)  # no decision passed: FIFO pairing
    assert s.admission.conformal_updates == 1
    assert not s.conformal[wid].pending


def test_other_modes_leave_conformal_state_untouched():
    s = Scheduler(strategy="nlms", admission_off=False, admission_mode="rank_only")
    s.register("e0")
    wid, dec = s.pick("x", tokens=50)
    s.feedback(wid, 100.0, 50)
    assert dec.admit_bound_ms is None
    assert s.conformal == {} and s.admission.conformal_updates == 0


def test_slo_target_holds_miss_rate_at_alpha_under_overload():
    """Base miss rate is far above alpha; the gate sheds down to the target."""
    rng = random.Random(11)
    cal = ConformalCalibrator(alpha=0.1, gamma=0.2, target="slo")
    slo = 1000.0
    adm = miss = 0
    for _ in range(20000):
        score = rng.uniform(100.0, 1500.0)
        # Truth is ~1.6x the score with heavy noise: most would miss if all admitted.
        actual = 1.6 * score * math.exp(rng.gauss(0.0, 0.4))
        if cal.bound(score) <= slo:
            adm += 1
            miss += actual > slo
            cal.update(actual, cal.bound(score), slo_ms=slo, score_ms=score)
    assert adm > 2000
    assert miss / adm <= 0.1 + 0.01


def test_slo_target_admits_everything_when_base_miss_rate_is_below_alpha():
    rng = random.Random(5)
    cal = ConformalCalibrator(alpha=0.1, gamma=0.2, target="slo")
    slo = 5000.0
    rejected = 0
    for _ in range(3000):
        score = rng.uniform(100.0, 1500.0)
        actual = 1.6 * score  # always well under the SLO
        if cal.bound(score) <= slo:
            cal.update(actual, cal.bound(score), slo_ms=slo, score_ms=score)
        else:
            rejected += 1
    assert rejected == 0
    # ...and the lower clamp keeps q from drifting to zero, so it can react.
    assert cal.q >= 0.25 * slo / 1500.0 - 1e-6


def test_bound_target_is_selectable():
    s = Scheduler(
        strategy="nlms", admission_off=False, admission_mode="conformal",
        slo_ms=1e9, conformal_target="bound",
    )
    s.register("e0")
    wid, dec = s.pick("x", tokens=50)
    s.feedback(wid, 1e6, 50, decision=dec)  # far above the admit-time bound
    assert s.metrics()["conformal"]["e0"]["target"] == "bound"
    assert s.admission.conformal_misses == 1
