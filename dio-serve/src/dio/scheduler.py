"""
Dual-timescale NLMS + joint cost router + Roofline-style admission.

Ported from the Go control plane (DIO/internal/scheduler) so the Python package
is self-contained — no Go binary required for research or production wrap mode.
"""

from __future__ import annotations

import hashlib
import math
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple


@dataclass
class AblationFlags:
    name: str = "full"
    disable_queue: bool = False
    disable_vram_soft: bool = False
    disable_vram_hard: bool = False
    disable_tier: bool = False
    disable_cache: bool = False
    single_timescale: bool = False


@dataclass
class RoutingDecision:
    worker_id: str
    exec_ms: float
    wait_ms: float
    tier_cost_ms: float
    vram_cost_ms: float
    cache_bonus_ms: float
    total_ms: float
    tokens: int
    strategy: str = "nlms"
    engine_kv_cost_ms: float = 0.0
    engine_queue_cost_ms: float = 0.0
    engine_prefix_bonus_ms: float = 0.0
    # Bonus that was requested by the affinity/prefix terms but could not be
    # applied because it exceeded the predicted service time (see _score).
    bonus_clamped_ms: float = 0.0
    affinity_hit: bool = False
    # Conformal admission (admission_mode == "conformal"): the calibrated upper
    # bound this request was admitted under, the multiplier that produced it,
    # and whether it was let through as a probe despite the bound exceeding
    # the SLO. None when the conformal gate is not active.
    admit_bound_ms: Optional[float] = None
    conformal_q: Optional[float] = None
    probe: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "exec_ms": self.exec_ms,
            "wait_ms": self.wait_ms,
            "tier_cost_ms": self.tier_cost_ms,
            "vram_cost_ms": self.vram_cost_ms,
            "cache_bonus_ms": self.cache_bonus_ms,
            "total_ms": self.total_ms,
            "tokens": self.tokens,
            "strategy": self.strategy,
            "engine_kv_cost_ms": self.engine_kv_cost_ms,
            "engine_queue_cost_ms": self.engine_queue_cost_ms,
            "engine_prefix_bonus_ms": self.engine_prefix_bonus_ms,
            "bonus_clamped_ms": self.bonus_clamped_ms,
            "affinity_hit": self.affinity_hit,
            "admit_bound_ms": self.admit_bound_ms,
            "conformal_q": self.conformal_q,
            "probe": self.probe,
        }


@dataclass
class AdmissionStats:
    admitted: int = 0
    rejected_slo: int = 0
    rejected_vram: int = 0
    rejected_no_worker: int = 0
    completed_under_slo: int = 0
    completed_over_slo: int = 0
    completed_total: int = 0
    # Engine-side failures (5xx / aborted streams). Kept out of the learner and
    # out of goodput's numerator so a broken run cannot report a perfect score.
    failed_total: int = 0
    sum_e2e_ms: float = 0.0
    # Diagnostics: how often absolute-ŷ admission would disagree with active mode
    would_reject_absolute: int = 0
    # The empirical tail can exceed the SLO while a clearly-better backend is still
    # available; that case is deliberately admitted, and used to be invisible.
    rejected_slo_suppressed: int = 0
    would_admit_absolute: int = 0
    absolute_vs_active_disagree: int = 0
    # Conformal gate: requests admitted as probes while the gate was closed,
    # and completions that exceeded the bound they were admitted under.
    conformal_probes: int = 0
    conformal_updates: int = 0
    conformal_misses: int = 0
    # Gateway-level resilience: retries on another backend, and hedged duplicates.
    failovers: int = 0
    hedges: int = 0
    hedge_wins: int = 0

    def snapshot(self, slo_ms: float, admission_enabled: bool, **extra: Any) -> Dict[str, Any]:
        total = self.completed_total
        attempts = total + self.failed_total
        goodput_frac = (self.completed_under_slo / attempts) if attempts else 0.0
        avg = (self.sum_e2e_ms / total) if total else 0.0
        cmp_n = self.would_reject_absolute + self.would_admit_absolute
        return {
            "admitted": self.admitted,
            "rejected_slo": self.rejected_slo,
            "rejected_vram": self.rejected_vram,
            "rejected_no_worker": self.rejected_no_worker,
            "rejected_slo_suppressed": self.rejected_slo_suppressed,
            "completed_under_slo": self.completed_under_slo,
            "completed_over_slo": self.completed_over_slo,
            "completed_total": total,
            "failed_total": self.failed_total,
            "attempts": attempts,
            "failure_rate": (self.failed_total / attempts) if attempts else 0.0,
            "goodput_fraction": goodput_frac,
            "avg_e2e_ms": avg,
            "slo_ms": slo_ms,
            "admission_enabled": admission_enabled,
            "would_reject_absolute": self.would_reject_absolute,
            "would_admit_absolute": self.would_admit_absolute,
            "absolute_vs_active_disagree": self.absolute_vs_active_disagree,
            "failovers": self.failovers,
            "hedges": self.hedges,
            "hedge_wins": self.hedge_wins,
            "conformal_probes": self.conformal_probes,
            "conformal_updates": self.conformal_updates,
            "conformal_misses": self.conformal_misses,
            "conformal_miss_rate": (
                (self.conformal_misses / self.conformal_updates)
                if self.conformal_updates
                else 0.0
            ),
            "absolute_disagree_frac": (
                (self.absolute_vs_active_disagree / cmp_n) if cmp_n else 0.0
            ),
            **extra,
        }


class ConformalCalibrator:
    """Online conformal multiplier that turns a ranking score into an admit rule.

    The ranking model is only trusted for *order*. A request with score ``S``
    is admitted on this backend iff ``q * S <= SLO``; ``q`` is one scalar per
    backend, adapted after every completed request by a quantile-tracking step
    in log space::

        log q <- log q + gamma * (err - alpha)

    Two targets define ``err``:

    ``slo`` (default)   ``err = 1[actual > SLO]``. Summing the update gives
        ``mean(err) - alpha <= (log q_T - log q_0) / (gamma * T)``, so the
        long-run SLO-miss rate among admitted requests is at most ``alpha``
        whenever ``log q`` stays bounded above -- which it does, because a
        large enough ``q`` admits nothing and so produces no further misses.
        This is online risk control: the gate sheds the highest-score requests
        first and only as many as the target requires.

    ``bound``   ``err = 1[actual > q * S]`` (the admit-time bound). ``q * S``
        is then a (1 - alpha) upper prediction bound on latency; the gate is
        more conservative because every admitted bound already fits the SLO.

    Neither statement assumes a latency distribution or stationarity. Both are
    over requests the gate observed: a rejected request never yields a latency.
    """

    __slots__ = (
        "alpha",
        "gamma",
        "log_q",
        "misses",
        "pending",
        "smax",
        "target",
        "updates",
    )

    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.2,
        q0: float = 1.0,
        target: str = "slo",
    ) -> None:
        self.alpha = min(0.999, max(0.001, float(alpha)))
        self.gamma = max(1e-6, float(gamma))
        self.target = "bound" if str(target).lower() == "bound" else "slo"
        self.log_q = math.log(max(1e-9, float(q0)))
        self.updates = 0
        self.misses = 0
        # Decisions of admitted, not-yet-completed requests. feedback()/release()
        # match by identity when the caller hands the decision back, and fall
        # back to arrival order (exact for sequential traffic) when it does not.
        self.pending: Deque["RoutingDecision"] = deque(maxlen=4096)
        # Slowly decaying max of scores seen, for the lower clamp (see update).
        self.smax = 1.0

    @property
    def q(self) -> float:
        return math.exp(self.log_q)

    def bound(self, score_ms: float) -> float:
        return self.q * max(1.0, float(score_ms))

    def take(self, decision: Optional["RoutingDecision"]) -> Optional["RoutingDecision"]:
        """Remove and return the pending record for ``decision`` (identity), or
        the oldest one when no decision is given."""
        if decision is not None:
            for i, d in enumerate(self.pending):
                if d is decision:
                    del self.pending[i]
                    return d
            return None
        return self.pending.popleft() if self.pending else None

    def note_score(self, score_ms: float) -> None:
        """Record a score seen at pick time, admitted or not (for the clamp)."""
        self.smax = max(self.smax, float(score_ms), 1.0)

    def update(
        self,
        actual_ms: float,
        bound_ms: float,
        *,
        slo_ms: Optional[float] = None,
        score_ms: Optional[float] = None,
        probe: bool = False,
    ) -> bool:
        """Apply one step; returns whether this request counted as a miss."""
        if self.target == "slo" and slo_ms is not None:
            miss = float(actual_ms) > float(slo_ms)
            if probe:
                # A probe was admitted *outside* the gate. Its failure says
                # nothing about the gate being too loose; its success is
                # evidence the gate is too tight.
                if not miss:
                    self.log_q -= self.gamma * self.alpha
                self._clamp(slo_ms, score_ms)
                return False
        else:
            miss = float(actual_ms) > float(bound_ms)
        self.updates += 1
        if miss:
            self.misses += 1
        self.log_q += self.gamma * ((1.0 if miss else 0.0) - self.alpha)
        self._clamp(slo_ms, score_ms)
        return miss

    def _clamp(self, slo_ms: Optional[float], score_ms: Optional[float]) -> None:
        self.smax = max(0.999 * self.smax, 1.0)
        if score_ms is not None:
            self.smax = max(self.smax, float(score_ms))
        lo = -30.0
        if self.target == "slo" and slo_ms is not None:
            # At SLO / smax the gate already admits every score it has seen.
            # Letting q drift far below that buys nothing and only delays the
            # reaction to the next overload, so stop at a quarter of it (about
            # eight misses away from biting at the default step). A lower clamp
            # can only make the gate tighter, so "<= alpha" is unaffected.
            lo = max(lo, math.log(max(1e-9, 0.25 * float(slo_ms) / self.smax)))
        self.log_q = max(lo, min(30.0, self.log_q))

    def snapshot(self) -> Dict[str, Any]:
        return {
            "q": self.q,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "target": self.target,
            "updates": self.updates,
            "misses": self.misses,
            "miss_rate": (self.misses / self.updates) if self.updates else 0.0,
        }


class DualTimescaleNLMS:
    """Per-backend latency model: y ≈ s * tokens + b."""

    def __init__(
        self,
        *,
        mu_fast: float = 0.1,
        mu_slow: float = 0.01,
        mu_bias: float = 0.005,
        blend: float = 0.8,
        # Cold-start priors: slightly higher than legacy 0.1/50 so early
        # estimates are less wildly low on real vLLM e2e (~hundreds of ms).
        # Absolute MAPE can still be large; routing uses *relative* costs.
        initial_slope: float = 2.0,
        initial_intercept: float = 150.0,
        dual: bool = True,
        frozen: bool = False,
        tier: str = "small",
        total_vram_mb: float = 24000.0,
        robust: bool = True,
        err_clip: float = 2.0,
        step_frac: float = 0.05,
        slope_max: float = 200.0,
        intercept_max: float = 1e6,
    ) -> None:
        # Robust-update knobs (see DIOConfig.learner_robust). Kept per-predictor so
        # the scheduler can be re-registered with different bounds without any
        # module-level state.
        self.robust = bool(robust)
        self.err_clip = float(err_clip)
        self.step_frac = float(step_frac)
        self.slope_max = float(slope_max)
        self.intercept_max = float(intercept_max)
        self.clipped_updates = 0
        # Consecutive clipped samples. Isolated outliers must be ignored, a
        # sustained one-sided error is a different thing entirely: the engine
        # really did get slower (throttling, a co-tenant, a cold KV cache) and
        # refusing to believe it would pin traffic to a backend that is now the
        # worst option. The tolerance below widens with the streak.
        self.clip_streak = 0
        self.contended_updates = 0
        # Recent raw e2e samples, used only to scale the clipping (see
        # _robust_scale). Queueing only ever *adds* latency, so the low
        # quartile of this window is the least queue-contaminated proxy for
        # the service time the model is supposed to be fitting.
        self.recent: Deque[float] = deque(maxlen=32)
        # In-flight count at the moment each admitted request was picked. Read
        # back FIFO by feedback: completion order is not guaranteed to match
        # admission order, but the value only has to answer "was this request
        # queued behind others", and a bounded deque keeps it from growing if a
        # client disappears and no feedback ever arrives.
        self.inflight_log: Deque[int] = deque(maxlen=1024)
        self.mu_fast = mu_fast
        self.mu_slow = mu_slow
        self.mu_bias = mu_bias
        self.blend = blend
        self.fast_slope = initial_slope
        self.slow_slope = initial_slope
        self.intercept = initial_intercept
        self.avg_latency = 0.0
        self.dual = dual and not frozen
        self.frozen = frozen
        self.tier = tier
        self.total_vram_mb = total_vram_mb
        self.update_count = 0
        self.sum_abs = 0.0
        self.sum_rel = 0.0
        self.sum_sq = 0.0
        self.pending = 0
        self.free_vram_mb = total_vram_mb
        self.healthy = True
        self._lock = threading.Lock()

    def effective_slope(self) -> float:
        if self.dual:
            return self.blend * self.fast_slope + (1.0 - self.blend) * self.slow_slope
        return self.fast_slope

    def mode(self) -> str:
        if self.frozen:
            return "STATIC"
        return "DUAL" if self.dual else "SINGLE"

    def estimate(self, tokens: int) -> Tuple[float, float]:
        with self._lock:
            base = self.effective_slope() * max(1, tokens) + self.intercept
            return base, self.avg_latency if self.avg_latency > 0 else base

    def _robust_scale(self, pred: float) -> float:
        """Reference magnitude for clipping one sample's influence.

        Cold start has nothing to compare against, so fall back to the
        model's own prediction. Once there is a window, use its low quartile:
        under concurrency the *fast* samples are the ones that reflect service
        time, and the tail is what the queue added.
        """
        if len(self.recent) >= 8:
            xs = sorted(self.recent)
            return max(xs[int(0.25 * (len(xs) - 1))], 1.0)
        return max(pred, 1.0)

    def update(
        self, actual_ms: float, tokens: int, inflight: int = 1
    ) -> Dict[str, float]:
        """Learn from one request.

        ``inflight`` is how many requests were outstanding on this backend at the
        moment the sample was *admitted*. That is what separates the two kinds of large
        error: a *contended* sample is inflated by the queue, which the cost
        function already models as a wait term -- fitting it into the service
        time would count the queue twice, so it is clipped. An *uncontended*
        sample is the engine being slow for real (a throttle, a co-tenant, a
        cold KV cache) and is taken at face value, so the router can leave a
        backend that has genuinely degraded.
        """
        tokens = max(1, tokens)
        with self._lock:
            pred = self.effective_slope() * tokens + self.intercept
            err = actual_ms - pred
            abs_err = abs(err)
            rel = abs_err / max(actual_ms, 1.0)
            self.sum_abs += abs_err
            self.sum_rel += rel
            self.sum_sq += err * err
            self.update_count += 1

            if not self.frozen:
                # mae/mape above keep the raw error on purpose: an outlier should
                # stay reported, not be fitted away. Only the *update* is clipped.
                # The scale is the model's own prediction (falling back to the
                # typical recent latency), never the sample itself -- scaling the
                # clip by actual_ms would let the largest outliers through, which
                # is exactly the sample that used to destroy the fit.
                update_err = err
                # Only a contended sample needs the guard. Cap the trust region and
                # widen it with the streak, so "one odd sample" cannot move the
                # model much while "this backend has been slow for several samples"
                # is believed within about seven samples either way.
                trusted = not self.robust or inflight <= 1
                widen = 1.0
                if not trusted:
                    self.contended_updates += 1
                    widen = float(2 ** min(self.clip_streak, 6))
                    base = self.err_clip * self._robust_scale(pred)
                    limit = base * widen
                    if update_err > limit:
                        update_err = limit
                    elif update_err < -limit:
                        update_err = -limit
                    if update_err != err:
                        self.clipped_updates += 1
                        self.clip_streak += 1
                    elif abs(err) <= base:
                        # Comfortably inside the tolerance: the model is not being
                        # contradicted, so the streak really is over.
                        self.clip_streak = 0
                else:
                    self.clip_streak = 0
                grad = update_err / float(tokens)
                step_cap = float("inf")
                if not trusted:
                    # Trust region on the *prediction*, not on the slope value: a
                    # contended sample may not move the estimate for this request
                    # size by more than step_frac of itself (times the widening).
                    # An uncontended sample is taken at full step, exactly as the
                    # unguarded learner would: this guard must not slow down the
                    # model noticing that a backend really got slower.
                    step_cap = max(
                        self.step_frac * widen * pred / float(tokens), 1e-9
                    )
                fast_step = self.mu_fast * grad
                fast_step = max(-step_cap, min(step_cap, fast_step))
                self.fast_slope += fast_step
                if self.dual:
                    slow_step = self.mu_slow * grad
                    slow_step = max(-step_cap, min(step_cap, slow_step))
                    self.slow_slope += slow_step
                else:
                    self.slow_slope = self.fast_slope
                self.intercept += self.mu_bias * update_err
                self.fast_slope = max(0.1, min(self.slope_max, self.fast_slope))
                self.slow_slope = max(0.1, min(self.slope_max, self.slow_slope))
                self.intercept = max(0.1, min(self.intercept_max, self.intercept))

            self.recent.append(actual_ms)
            if self.avg_latency <= 0:
                self.avg_latency = actual_ms
            else:
                self.avg_latency = 0.9 * self.avg_latency + 0.1 * actual_ms

            return {
                "predicted": pred,
                "actual": actual_ms,
                "abs_err": abs_err,
                "rel_err": rel,
                "fast_slope": self.fast_slope,
                "slow_slope": self.slow_slope,
            }

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            n = max(1, self.update_count)
            return {
                "fast_slope": self.fast_slope,
                "slow_slope": self.slow_slope,
                "intercept": self.intercept,
                "avg_latency_ms": self.avg_latency,
                "updates": self.update_count,
                # A non-zero clipped_updates means the fit is being fed samples it
                # cannot represent; trust it less. Silent before this existed.
                "clipped_updates": self.clipped_updates,
                "contended_updates": self.contended_updates,
                "robust": self.robust,
                "mode": self.mode(),
                "mae_ms": self.sum_abs / n if self.update_count else 0.0,
                "mape_pct": (self.sum_rel / n) * 100.0 if self.update_count else 0.0,
                "pending": self.pending,
                "free_vram_mb": self.free_vram_mb,
                "tier": self.tier,
                "healthy": self.healthy,
                "frozen": self.frozen,
            }


class SimpleRLS:
    """2×2 RLS baseline (paper comparison)."""

    def __init__(self, lam: float = 0.99, slope: float = 2.0, intercept: float = 150.0) -> None:
        self.lam = lam
        self.slope = slope
        self.intercept = intercept
        self.P = [[1000.0, 0.0], [0.0, 1000.0]]
        self.avg_latency = 0.0
        self.update_count = 0
        self._lock = threading.Lock()

    def estimate(self, tokens: int) -> Tuple[float, float]:
        with self._lock:
            base = self.slope * max(1, tokens) + self.intercept
            return base, self.avg_latency if self.avg_latency > 0 else base

    def update(self, actual_ms: float, tokens: int) -> None:
        tokens = max(1, tokens)
        with self._lock:
            x0, x1 = float(tokens), 1.0
            pred = self.slope * x0 + self.intercept
            err = actual_ms - pred
            px0 = self.P[0][0] * x0 + self.P[0][1] * x1
            px1 = self.P[1][0] * x0 + self.P[1][1] * x1
            denom = max(1e-9, self.lam + x0 * px0 + x1 * px1)
            k0, k1 = px0 / denom, px1 / denom
            self.slope += k0 * err
            self.intercept += k1 * err
            p00, p01, p10, p11 = self.P[0][0], self.P[0][1], self.P[1][0], self.P[1][1]
            self.P[0][0] = (p00 - k0 * (x0 * p00 + x1 * p10)) / self.lam
            self.P[0][1] = (p01 - k0 * (x0 * p01 + x1 * p11)) / self.lam
            self.P[1][0] = (p10 - k1 * (x0 * p00 + x1 * p10)) / self.lam
            self.P[1][1] = (p11 - k1 * (x0 * p01 + x1 * p11)) / self.lam
            self.slope = max(0.1, self.slope)
            self.intercept = max(0.1, self.intercept)
            self.update_count += 1
            if self.avg_latency <= 0:
                self.avg_latency = actual_ms
            else:
                self.avg_latency = 0.9 * self.avg_latency + 0.1 * actual_ms


class AdmissionError(Exception):
    def __init__(self, message: str, retry_after_sec: int = 1) -> None:
        super().__init__(message)
        self.retry_after_sec = max(1, retry_after_sec)


class Scheduler:
    """
    Joint cost router.

    score = wait + predicted_exec + tier + vram + engine_kv + engine_queue
            - cache_affinity - engine_prefix_bonus      (bonuses clamped, see _score)

    The bonuses are savings, so they can at most cancel the predicted service
    time: the clamped part is reported as ``bonus_clamped_ms`` and ``score`` is
    never negative.

    Hybrid mode (optional): scrapes vLLM /metrics for KV usage, waiting queue,
    prefix hit rate — still non-invasive (HTTP only).

    NLMS/RLS scores are used for *ranking*. Admission is separate:
      - absolute: reject if min score > SLO (legacy; depends on ŷ magnitude)
      - empirical: reject if rolling observed latency percentile > SLO
      - rank_only: hard VRAM/tier blocks only (no absolute ŷ gate)
      - conformal: reject if q_w * score > SLO, with q_w adapted online so
        that at most ~alpha of non-probe admissions miss the SLO in the long run
    """

    def __init__(
        self,
        *,
        strategy: str = "nlms",
        dual: bool = True,
        ablation: Optional[AblationFlags] = None,
        slo_ms: float = 5000.0,
        admission_off: bool = False,
        admission_mode: str = "empirical",
        admission_percentile: float = 95.0,
        recent_latency_window: int = 64,
        batch_size: float = 8.0,
        tier_mismatch_ms: float = 500.0,
        cache_bonus_ms: float = 200.0,
        affinity_ratio: float = 0.75,
        prefix_block_chars: int = 0,
        prefix_block_cache_size: int = 8192,
        explore_every: int = 50,
        vram_soft_mb: float = 4096.0,
        vram_hard_mb: float = 2400.0,
        kv_cache_cost_ms: float = 800.0,
        engine_queue_cost_ms: float = 50.0,
        engine_prefix_hit_bonus_ms: float = 150.0,
        use_engine_metrics: bool = True,
        mu_fast: float = 0.1,
        mu_slow: float = 0.01,
        mu_bias: float = 0.005,
        blend: float = 0.8,
        initial_slope: float = 2.0,
        initial_intercept: float = 150.0,
        static_slope: float = 1.0,
        static_intercept: float = 50.0,
        decision_log_size: int = 200,
        pred_history_size: int = 5000,
        affinity_cache_size: int = 2048,
        health_interval_s: float = 5.0,
        learner_robust: bool = True,
        learner_err_clip: float = 2.0,
        learner_step_frac: float = 0.05,
        learner_slope_max: float = 200.0,
        learner_intercept_max: float = 1e6,
        conformal_alpha: float = 0.1,
        conformal_gamma: float = 0.2,
        conformal_q0: float = 1.0,
        conformal_probe_every: int = 10,
        conformal_target: str = "slo",
    ) -> None:
        self.strategy = strategy.lower().replace("-", "_")
        self.dual = dual
        self.ablation = ablation or AblationFlags()
        if self.ablation.single_timescale:
            self.dual = False
        self.slo_ms = slo_ms
        self.admission_off = admission_off
        self.admission_mode = (admission_mode or "empirical").lower().replace("-", "_")
        self.admission_percentile = float(admission_percentile)
        # A queue term divides by this, so a zero (e.g. DIO_BATCH_SIZE=0, which is
        # env-overridable) would turn every NLMS pick into a ZeroDivisionError.
        self.batch_size = float(batch_size) if batch_size and float(batch_size) > 0 else 8.0
        self.tier_mismatch_ms = tier_mismatch_ms
        self.cache_bonus_ms = cache_bonus_ms
        self.affinity_ratio = max(0.0, float(affinity_ratio))
        # Block-level prefix index (0 = off): which prompt blocks each backend saw recently.
        self.prefix_block_chars = max(0, int(prefix_block_chars))
        self.prefix_block_cache_size = max(16, int(prefix_block_cache_size))
        self.block_index: Dict[str, "OrderedDict[int, None]"] = {}
        self.block_hits = 0
        self.explore_every = max(0, int(explore_every))
        # worker_id -> value of admission.admitted when it was last chosen
        self._last_picked: Dict[str, int] = {}
        self.vram_soft_mb = vram_soft_mb
        self.vram_hard_mb = vram_hard_mb
        self.kv_cache_cost_ms = kv_cache_cost_ms
        self.engine_queue_cost_ms = engine_queue_cost_ms
        self.engine_prefix_hit_bonus_ms = engine_prefix_hit_bonus_ms
        self.use_engine_metrics = use_engine_metrics
        self._mu = (mu_fast, mu_slow, mu_bias, blend, initial_slope, initial_intercept)
        self._learner = {
            "robust": bool(learner_robust),
            "err_clip": float(learner_err_clip),
            "step_frac": float(learner_step_frac),
            "slope_max": float(learner_slope_max),
            "intercept_max": float(learner_intercept_max),
        }
        self.static_slope = static_slope
        self.static_intercept = static_intercept

        self._lock = threading.Lock()
        self.predictors: Dict[str, DualTimescaleNLMS] = {}
        self.rls: Dict[str, SimpleRLS] = {}
        # EWMA of observed e2e latency per worker (strategy == "ewma"); no token feature.
        # ewma_samples[wid]==0 means unexplored: force visit before pure exploitation
        # (otherwise first-feedback lock-in pins all traffic to one peer).
        self.ewma_e2e: Dict[str, float] = {}
        self.ewma_samples: Dict[str, int] = {}
        self.ewma_alpha: float = 0.2
        self.ewma_prior_ms: float = 5000.0
        # Bounded LRU: prompts are arbitrary, so an unbounded dict here is an OOM
        # path on a long-lived gateway with many distinct prefixes.
        self.prefix_cache: "OrderedDict[int, str]" = OrderedDict()
        self.affinity_cache_size = max(16, int(affinity_cache_size))
        # A pool that is empty *because of a health eviction* only refills on the
        # next probe, so a Retry-After of 1 s tells the client to come back too
        # early and it just gets a second 503. Advertise the real horizon.
        self.recovery_hint_s = max(1, round(float(health_interval_s or 5.0)))
        self.engine_snap: Dict[str, Any] = {}  # worker_id -> EngineSnapshot-like dict
        self.rr_index = 0
        # affinity stats (for paper B)
        self.affinity_decisions = 0
        self.affinity_hits = 0
        # Evictions are the early-warning signal for a collapsing hit rate: a
        # rising count with a flat hit rate means the workload has more distinct
        # prefixes than the LRU holds, not that routing is failing.
        self.affinity_evictions = 0
        # worker_id -> consecutive engine failures (see note_failure)
        self._fail_streak: Dict[str, int] = {}
        # deques: O(1) append + auto-drop for tight control-plane loops
        self.decision_log: Deque[Dict[str, Any]] = deque(maxlen=decision_log_size)
        self.decision_log_size = decision_log_size
        self.pred_history: Deque[Dict[str, Any]] = deque(maxlen=pred_history_size)
        self.pred_history_size = pred_history_size
        self.recent_e2e: Deque[float] = deque(maxlen=max(8, recent_latency_window))
        self.admission = AdmissionStats()
        self.last_decision: Optional[RoutingDecision] = None
        # Conformal admission state (one calibrator per backend).
        self.conformal_alpha = float(conformal_alpha)
        self.conformal_gamma = float(conformal_gamma)
        self.conformal_q0 = float(conformal_q0)
        self.conformal_target = str(conformal_target or "slo").lower()
        # While the gate is closed, admit every k-th would-be reject as a probe:
        # a closed gate observes nothing, so without probes it could never
        # learn that the backend recovered. 0 disables probing.
        self.conformal_probe_every = max(0, int(conformal_probe_every))
        self._conformal_reject_streak = 0
        self.conformal: Dict[str, ConformalCalibrator] = {}

    def _is_conformal(self) -> bool:
        return (not self.admission_off) and self.admission_mode in (
            "conformal",
            "aci",
            "calibrated",
        )

    def _calibrator(self, worker_id: str) -> ConformalCalibrator:
        cal = self.conformal.get(worker_id)
        if cal is None:
            cal = ConformalCalibrator(
                self.conformal_alpha,
                self.conformal_gamma,
                self.conformal_q0,
                self.conformal_target,
            )
            self.conformal[worker_id] = cal
        return cal

    def _percentile(self, xs: List[float], p: float) -> float:
        if not xs:
            return 0.0
        ys = sorted(xs)
        if len(ys) == 1:
            return ys[0]
        k = (max(0.0, min(100.0, p)) / 100.0) * (len(ys) - 1)
        lo = math.floor(k)
        hi = math.ceil(k)
        if lo == hi:
            return ys[lo]
        t = k - lo
        return ys[lo] * (1.0 - t) + ys[hi] * t

    def _should_reject_slo(self, best_score: float, scores: List[float]) -> Tuple[bool, str]:
        """
        Return (reject, reason). Decouples ranking (always min score) from absolute ŷ.

        Empirical policy, stated exactly because the counters depend on it: the
        observed tail must exceed the SLO *and* the best candidate must not be
        meaningfully better than the alternatives (``best_score >= p75(scores)``,
        which in practice only holds when the field is uniformly saturated, or
        when a single backend is feasible). Otherwise a degraded tail is admitted
        as long as some backend is still the clear best option -- that is why
        ``rejected_slo`` can stay at 0 while ``empirical_p_ms > slo_ms``.
        ``rejected_slo_suppressed`` counts exactly those admissions.

        ``strict`` is the same percentile test with the relative-advantage
        clause removed: shed whenever the observed tail exceeds the SLO, even if
        one backend is still clearly the best option.
        """
        if self.admission_off or self.admission_mode in ("rank_only", "ranking", "none"):
            return False, "rank_only"

        if self.admission_mode in ("strict", "shed", "overflow"):
            # An admission contract rather than a ranking gate: over-budget tail
            # means shed, even when a clearly-better backend exists. Without this
            # a slow-but-unequal pool answers 200s that all miss the SLO and
            # rejected_slo stays at zero, which reads as "the gate works".
            if len(self.recent_e2e) < 8:
                return False, "strict_warmup"
            p = self._percentile(list(self.recent_e2e), self.admission_percentile)
            if p > self.slo_ms:
                return True, f"strict_p{self.admission_percentile:.0f}={p:.0f}>SLO"
            return False, "strict_ok"

        if self.admission_mode in ("empirical", "observed", "percentile"):
            # Prefer observed latency distribution; cold-start: do not reject on ŷ alone.
            if len(self.recent_e2e) < 8:
                return False, "empirical_warmup"
            p = self._percentile(list(self.recent_e2e), self.admission_percentile)
            # Also relative: if best worker cost sits in the worst quartile of
            # *currently available* scores AND empirical tail exceeds SLO.
            if len(scores) >= 2:
                thr = self._percentile(scores, 75.0)
                worst_quartile = best_score >= thr - 1e-9
            else:
                worst_quartile = True
            if p > self.slo_ms and worst_quartile:
                return True, f"empirical_p{self.admission_percentile:.0f}={p:.0f}>SLO"
            if p > self.slo_ms:
                # Tail is over budget but a clearly-better backend exists: admitting
                # is the intended behaviour, and this counter is what makes that
                # visible instead of looking like an inert SLO gate.
                self.admission.rejected_slo_suppressed += 1
                return False, "empirical_ok_better_backend_available"
            return False, "empirical_ok"

        # absolute (legacy): min ŷ-cost vs SLO
        if best_score > self.slo_ms:
            return True, f"absolute_score={best_score:.0f}>SLO"
        return False, "absolute_ok"

    def register(
        self,
        worker_id: str,
        *,
        tier: str = "small",
        total_vram_mb: float = 24000.0,
        free_vram_mb: Optional[float] = None,
    ) -> None:
        mu_fast, mu_slow, mu_bias, blend, init_s, init_b = self._mu
        frozen = self.strategy == "static"
        slope = self.static_slope if frozen else init_s
        intercept = self.static_intercept if frozen else init_b
        with self._lock:
            self.predictors[worker_id] = DualTimescaleNLMS(
                mu_fast=mu_fast,
                mu_slow=mu_slow,
                mu_bias=mu_bias,
                blend=blend,
                initial_slope=slope,
                initial_intercept=intercept,
                dual=self.dual and not frozen,
                frozen=frozen,
                tier=tier,
                total_vram_mb=total_vram_mb,
                robust=self._learner["robust"],
                err_clip=self._learner["err_clip"],
                step_frac=self._learner["step_frac"],
                slope_max=self._learner["slope_max"],
                intercept_max=self._learner["intercept_max"],
            )
            if free_vram_mb is not None:
                self.predictors[worker_id].free_vram_mb = free_vram_mb
            self.rls[worker_id] = SimpleRLS(slope=init_s, intercept=init_b)
            self.ewma_e2e[worker_id] = float(self.ewma_prior_ms)
            self.ewma_samples[worker_id] = 0

    def unregister(self, worker_id: str) -> None:
        with self._lock:
            self.predictors.pop(worker_id, None)
            self.rls.pop(worker_id, None)
            self.ewma_e2e.pop(worker_id, None)
            self.ewma_samples.pop(worker_id, None)
            self.block_index.pop(worker_id, None)

    def set_vram(self, worker_id: str, free_mb: float) -> None:
        with self._lock:
            if worker_id in self.predictors:
                self.predictors[worker_id].free_vram_mb = free_mb

    def set_engine_metrics(self, worker_id: str, snap: Any) -> None:
        """Update scraped engine snapshot (EngineSnapshot or dict)."""
        with self._lock:
            if hasattr(snap, "as_dict"):
                d = snap.as_dict()
            elif isinstance(snap, dict):
                d = snap
            else:
                return
            self.engine_snap[worker_id] = d
            # Map KV usage to free VRAM estimate when total is known
            if worker_id in self.predictors and d.get("ok"):
                kv = float(d.get("kv_cache_usage") or 0.0)
                tot = self.predictors[worker_id].total_vram_mb
                if tot > 0 and kv >= 0:
                    # rough: used fraction of KV → free headroom signal
                    self.predictors[worker_id].free_vram_mb = max(0.0, tot * (1.0 - kv))

    def set_healthy(self, worker_id: str, healthy: bool) -> None:
        with self._lock:
            if worker_id in self.predictors:
                self.predictors[worker_id].healthy = healthy
                if healthy:
                    self._fail_streak[worker_id] = 0

    def workers_health(self) -> Dict[str, bool]:
        """worker_id -> healthy, so /health can report real backend state."""
        with self._lock:
            return {wid: p.healthy for wid, p in self.predictors.items()}

    def note_failure(self, worker_id: str, threshold: int = 3) -> bool:
        """Record an engine-side failure; trip unhealthy only after N in a row.

        A single 5xx (context-length overflow, transient overload) must not evict an
        otherwise healthy engine: ``pick`` would then raise "no healthy backends"
        for every request until the next health probe (5 s by default), which takes
        the whole pool offline when the evicted engine is the only one.
        """
        with self._lock:
            streak = self._fail_streak.get(worker_id, 0) + 1
            self._fail_streak[worker_id] = streak
            tripped = streak >= threshold
            if tripped and worker_id in self.predictors:
                self.predictors[worker_id].healthy = False
            return tripped

    def note_success(self, worker_id: str) -> None:
        with self._lock:
            self._fail_streak[worker_id] = 0

    @staticmethod
    def _key_hash(key: str) -> int:
        return int.from_bytes(hashlib.blake2b(key.encode("utf-8", "replace"), digest_size=8).digest(), "big")

    def _prefix_hash(self, text: str) -> int:
        # Longer prefix for multi-turn session affinity (session-ish).
        # blake2b rather than the builtin hash(): str hashing is salted per
        # process (PYTHONHASHSEED), so affinity keys -- and therefore the whole
        # routing trace -- would not be reproducible across restarts or across
        # two gateways replaying the same request log.
        return int.from_bytes(
            hashlib.blake2b(text[:256].encode("utf-8", "replace"), digest_size=8).digest(),
            "big",
        )

    def _block_hashes(self, prompt: str) -> Optional[List[int]]:
        """Chained hashes of the prompt's fixed-size blocks, so equal prefixes share leading hashes."""
        size = self.prefix_block_chars
        if size <= 0 or len(prompt) < size:
            return None
        out: List[int] = []
        prev = b""
        for i in range(0, len(prompt) - size + 1, size):
            digest = hashlib.blake2b(prev + prompt[i:i + size].encode("utf-8", "replace"), digest_size=8).digest()
            out.append(int.from_bytes(digest, "big"))
            prev = digest
        return out

    def _block_match(self, worker_id: str, blocks: Optional[List[int]]) -> float:
        """Share of the prompt's leading blocks this backend has seen (approximate prefix-cache hit)."""
        if not blocks:
            return 0.0
        seen = self.block_index.get(worker_id)
        if not seen:
            return 0.0
        n = 0
        for h in blocks:
            if h not in seen:
                break
            n += 1
        return n / len(blocks)

    def _remember_blocks(self, worker_id: str, blocks: Optional[List[int]]) -> None:
        if not blocks:
            return
        seen = self.block_index.setdefault(worker_id, OrderedDict())
        for h in blocks:
            seen[h] = None
            seen.move_to_end(h)
        while len(seen) > self.prefix_block_cache_size:
            seen.popitem(last=False)

    def _measured(self, tokens: int, use_rls: bool) -> List[Tuple[float, float]]:
        """(predicted ms, average ms) of the healthy engines that have answered something."""
        return [
            (self.rls[w] if use_rls else p).estimate(tokens)
            for w, p in self.predictors.items()
            if p.healthy and p.update_count > 0
        ]

    def _adopt_peer_model(self, worker_id: str, e2e_ms: float, tokens: int) -> None:
        """Let a rarely used engine take over the model of the best engine.

        The learner moves only a little per sample, so an engine that started from the
        cold-start priors (or from a slow first request, such as a model loading) can
        look far slower than it is for a long time, and get no traffic to correct it.
        When it answers as fast as the best engine is expected to, believe that.
        """
        pred = self.predictors.get(worker_id)
        if pred is None or pred.frozen:
            return
        # Only from an engine with clearly more data: two new engines must not keep
        # copying each other's half-learned models.
        peers = [
            p
            for w, p in self.predictors.items()
            if w != worker_id and p.healthy and p.update_count >= 4 * pred.update_count + 5
        ]
        if not peers:
            return
        best = min(peers, key=lambda p: p.estimate(tokens)[0])
        expected = best.estimate(tokens)[0]
        if e2e_ms <= 1.25 * expected < 1.25 * pred.estimate(tokens)[0]:
            pred.fast_slope = best.fast_slope
            pred.slow_slope = best.slow_slope
            pred.intercept = best.intercept
            pred.avg_latency = best.avg_latency

    def _stale_candidate(
        self, candidates: List[Tuple[float, str, RoutingDecision]]
    ) -> Optional[Tuple[float, str, RoutingDecision]]:
        """An idle engine nobody has chosen for ``explore_every`` decisions, if any.

        An estimate is only corrected by traffic. Without this, one bad sample (a
        model loading, a brief stall) can shut an engine out for good.
        """
        if not self.explore_every:
            return None
        now = self.admission.admitted
        stale = [
            c
            for c in candidates
            if self.predictors[c[1]].pending == 0
            and now - self._last_picked.get(c[1], 0) >= self.explore_every
        ]
        return min(stale, key=lambda c: self._last_picked.get(c[1], 0), default=None)

    def _score(
        self,
        worker_id: str,
        pred: DualTimescaleNLMS,
        tokens: int,
        tier: str,
        prompt: str,
        use_rls: bool,
        pkey: Optional[int] = None,
        blocks: Optional[List[int]] = None,
    ) -> Tuple[Optional[float], Optional[RoutingDecision], bool]:
        """Returns (score, breakdown, blocked).

        ``pkey`` is the prompt-key computed once by ``pick``; without it the
        prefix is re-hashed inside every per-backend evaluation.
        """
        abl = self.ablation
        free = pred.free_vram_mb
        eng = self.engine_snap.get(worker_id) or {}

        if not abl.disable_vram_hard:
            if free > 0 and free < self.vram_hard_mb and tokens > 1000:
                return None, None, True
            # Engine-reported KV nearly full → hard block for long requests
            if self.use_engine_metrics and eng.get("ok") and float(eng.get("kv_cache_usage") or 0) > 0.95:
                if tokens > 500:
                    return None, None, True

        if not abl.disable_tier:
            if tier == "large" and pred.tier != "large":
                return None, None, True

        if use_rls:
            exec_ms, avg = self.rls[worker_id].estimate(tokens)
        else:
            exec_ms, avg = pred.estimate(tokens)
        if pred.update_count == 0:
            # Nothing is known about this engine yet. The cold-start prior can be far
            # slower than a real engine, which would then never be tried: assume it
            # is as good as the best one measured so far.
            measured = self._measured(tokens, use_rls)
            if measured:
                exec_ms, avg = min(measured)
        if exec_ms >= 1e300 or math.isinf(exec_ms):
            return None, None, True

        wait = 0.0
        if not abl.disable_queue:
            avg_t = avg if avg > 0 else exec_ms
            wait = (pred.pending / self.batch_size) * avg_t

        tier_cost = 0.0
        if not abl.disable_tier and tier == "small" and pred.tier == "large":
            tier_cost = self.tier_mismatch_ms

        vram_cost = 0.0
        if not abl.disable_vram_soft and pred.total_vram_mb > 0 and free < self.vram_soft_mb:
            vram_cost = (1.0 - free / pred.total_vram_mb) * 1000.0

        # --- Hybrid engine metrics (A) ---
        eng_kv = 0.0
        eng_q = 0.0
        eng_pref = 0.0
        if self.use_engine_metrics and eng.get("ok"):
            eng_kv = float(eng.get("kv_cache_usage") or 0.0) * self.kv_cache_cost_ms
            eng_q = float(eng.get("num_waiting") or 0.0) * self.engine_queue_cost_ms
            # Prefer workers the engine already caches well
            eng_pref = float(eng.get("prefix_hit_rate") or 0.0) * self.engine_prefix_hit_bonus_ms

        # --- Session / prefix affinity (B) ---
        cache_bonus = 0.0
        affinity_hit = False
        if not abl.disable_cache:
            h = self._prefix_hash(prompt) if pkey is None else pkey
            if self.prefix_cache.get(h) == worker_id:
                cache_bonus = self.cache_bonus_ms
                if cache_bonus > 0 and self.affinity_ratio > 0:
                    # A fixed bonus means nothing when requests take seconds. Scale it
                    # with the fastest engine's service time (not this engine's, or a
                    # slow engine would make itself stickier).
                    measured = self._measured(tokens, use_rls)
                    fastest = min(measured)[0] if measured else exec_ms
                    cache_bonus = max(cache_bonus, self.affinity_ratio * fastest)
                affinity_hit = True
            frac = self._block_match(worker_id, blocks)
            if frac > 0.0:
                measured = self._measured(tokens, use_rls)
                fastest = min(measured)[0] if measured else exec_ms
                block_bonus = frac * max(self.cache_bonus_ms, self.affinity_ratio * fastest)
                if block_bonus > cache_bonus:
                    cache_bonus = block_bonus
                affinity_hit = True

        # Affinity/prefix bonuses are savings, not free time: a cached prefix
        # can erase at most the predicted service time of this request. Without
        # the clamp a bonus larger than the prediction (the 200 ms default vs a
        # fast backend's ~50 ms estimate) drives the score negative, and a
        # negative score then wins every comparison by an unbounded margin --
        # the workload pins itself to one worker for a reason that is not real.
        # Both terms are scaled by the same factor so the reported breakdown
        # still adds up to the bonus actually applied.
        bonus_raw = cache_bonus + eng_pref
        bonus_allowed = max(0.0, wait + exec_ms)
        if bonus_raw <= 0.0 or bonus_raw <= bonus_allowed:
            bonus_scale = 1.0
        else:
            bonus_scale = bonus_allowed / bonus_raw
        cache_bonus_applied = cache_bonus * bonus_scale
        eng_pref_applied = eng_pref * bonus_scale
        total = (
            wait
            + exec_ms
            + tier_cost
            + vram_cost
            + eng_kv
            + eng_q
            - cache_bonus_applied
            - eng_pref_applied
        )
        # Every term above is individually non-negative now; the floor keeps a
        # float artefact from ever presenting a negative score to admission.
        total = max(0.0, total)
        dec = RoutingDecision(
            worker_id=worker_id,
            exec_ms=exec_ms,
            wait_ms=wait,
            tier_cost_ms=tier_cost,
            vram_cost_ms=vram_cost,
            cache_bonus_ms=cache_bonus_applied + eng_pref_applied,
            total_ms=total,
            tokens=tokens,
            strategy=self.strategy,
            engine_kv_cost_ms=eng_kv,
            engine_queue_cost_ms=eng_q,
            engine_prefix_bonus_ms=eng_pref_applied,
            bonus_clamped_ms=bonus_raw - (cache_bonus_applied + eng_pref_applied),
            affinity_hit=affinity_hit,
        )
        return total, dec, False

    def pick(
        self,
        prompt: str,
        *,
        tier: str = "small",
        tokens: Optional[int] = None,
        allowed_backends: Optional[List[str]] = None,
        affinity_key: Optional[str] = None,
    ) -> Tuple[str, RoutingDecision]:
        """
        Select backend. Raises AdmissionError if no safe worker.
        Formal rule: reject if no feasible worker or min_w S_w > SLO.

        Args:
            allowed_backends: If set, only consider these backend IDs (multi-model routing).
        """
        tokens = tokens if tokens is not None else max(1, len(prompt) // 4)
        with self._lock:
            ids = [wid for wid, p in self.predictors.items() if p.healthy]
            # Multi-model routing: restrict to backends serving the requested model
            if allowed_backends is not None:
                ids = [wid for wid in ids if wid in allowed_backends]
            if not ids:
                self.admission.rejected_no_worker += 1
                raise AdmissionError(
                    "no healthy backends registered",
                    retry_after_sec=self.recovery_hint_s,
                )

            if self.strategy in ("round_robin", "roundrobin"):
                self.rr_index = (self.rr_index + 1) % len(ids)
                wid = ids[self.rr_index]
                pred = self.predictors[wid]
                self._mark_admitted(pred)
                dec = RoutingDecision(wid, 0, 0, 0, 0, 0, 0, tokens, self.strategy)
                self.admission.admitted += 1
                self._log_decision(dec)
                return wid, dec

            if self.strategy in ("least_loaded", "leastloaded", "least_load"):
                wid = min(ids, key=lambda i: self.predictors[i].pending)
                self._mark_admitted(self.predictors[wid])
                dec = RoutingDecision(wid, 0, 0, 0, 0, 0, 0, tokens, self.strategy)
                self.admission.admitted += 1
                self._log_decision(dec)
                return wid, dec

            # EWMA of recent e2e only (no token feature): score = ewma + wait heuristic.
            # Cold-start: visit every worker at least once before exploiting EMA
            # (avoids 100% lock-in to whichever peer got the first sample).
            if self.strategy in ("ewma", "ema", "recent_latency"):
                unexplored = [
                    wid for wid in ids if int(self.ewma_samples.get(wid, 0)) <= 0
                ]
                if unexplored:
                    wid = min(unexplored, key=lambda i: self.predictors[i].pending)
                    pred = self.predictors[wid]
                    ewma = float(self.ewma_e2e.get(wid, self.ewma_prior_ms))
                    wait = (pred.pending / max(1.0, self.batch_size)) * ewma
                    score = ewma + wait
                    best_dec = RoutingDecision(
                        wid, ewma, wait, 0.0, 0.0, 0.0, score, tokens, self.strategy
                    )
                    self._mark_admitted(pred)
                    self.admission.admitted += 1
                    self._log_decision(best_dec)
                    self.last_decision = best_dec
                    return wid, best_dec

                best_id = None
                best_score = float("inf")
                best_dec = None
                for wid in ids:
                    pred = self.predictors[wid]
                    ewma = float(self.ewma_e2e.get(wid, self.ewma_prior_ms))
                    wait = (pred.pending / max(1.0, self.batch_size)) * ewma
                    score = ewma + wait
                    if score < best_score:
                        best_score = score
                        best_id = wid
                        best_dec = RoutingDecision(
                            wid, ewma, wait, 0.0, 0.0, 0.0, score, tokens, self.strategy
                        )
                if best_id is None or best_dec is None:
                    self.admission.rejected_no_worker += 1
                    raise AdmissionError(
                        "no feasible backend", retry_after_sec=self.recovery_hint_s
                    )
                self._mark_admitted(self.predictors[best_id])
                self.admission.admitted += 1
                self._log_decision(best_dec)
                self.last_decision = best_dec
                return best_id, best_dec

            use_rls = self.strategy == "rls"
            best_id: Optional[str] = None
            best_score = float("inf")
            best_dec: Optional[RoutingDecision] = None
            any_candidate = False
            all_scores: List[float] = []
            candidates: List[Tuple[float, str, RoutingDecision]] = []
            # One hash for the whole request (see _score).
            # A conversation key (dio.affinity) is hashed whole; a bare prompt by its prefix.
            pkey = self._prefix_hash(prompt) if affinity_key is None else self._key_hash(affinity_key)
            blocks = None if self.ablation.disable_cache else self._block_hashes(prompt)

            # Single pass: _score is pure, so the ranking pass and the
            # admission pass share one evaluation per backend instead of two.
            for wid in ids:
                score, dec, blocked = self._score(
                    wid, self.predictors[wid], tokens, tier, prompt, use_rls, pkey, blocks
                )
                if blocked or score is None or dec is None:
                    continue
                any_candidate = True
                all_scores.append(float(score))
                candidates.append((float(score), wid, dec))
                # On an exact tie prefer the engine we know least about.
                if score < best_score or (
                    score == best_score
                    and best_id is not None
                    and self.predictors[wid].update_count < self.predictors[best_id].update_count
                ):
                    best_score = score
                    best_id = wid
                    best_dec = dec

            if best_id is None or best_dec is None:
                if any_candidate:
                    self.admission.rejected_vram += 1
                    raise AdmissionError(
                        "all backends VRAM/tier blocked",
                        retry_after_sec=2,
                    )
                self.admission.rejected_no_worker += 1
                raise AdmissionError(
                    "no feasible backend", retry_after_sec=self.recovery_hint_s
                )

            # all_scores was collected in the ranking pass above.

            # Diagnostic: absolute-ŷ gate vs active mode (paper honesty)
            absolute_would_reject = best_score > self.slo_ms
            if absolute_would_reject:
                self.admission.would_reject_absolute += 1
            else:
                self.admission.would_admit_absolute += 1

            if self._is_conformal():
                # Ranking stays on the raw score; admission uses the calibrated
                # bound. Take the best-ranked backend whose bound fits the SLO.
                reject, reason = True, "conformal_bound>SLO"
                for sc, wid, dec in sorted(candidates, key=lambda c: c[0]):
                    cal = self._calibrator(wid)
                    cal.note_score(sc)
                    b = cal.bound(sc)
                    if b <= self.slo_ms:
                        best_id, best_dec, best_score = wid, dec, sc
                        best_dec.admit_bound_ms = b
                        best_dec.conformal_q = cal.q
                        reject, reason = False, "conformal_ok"
                        break
                if reject:
                    self._conformal_reject_streak += 1
                    k = self.conformal_probe_every
                    if k > 0 and self._conformal_reject_streak >= k:
                        # Probe on the best-ranked backend. It is admitted with a
                        # bound above the SLO, so it is excluded from the SLO
                        # guarantee but still calibrates q.
                        cal = self._calibrator(best_id)
                        best_dec.admit_bound_ms = cal.bound(best_score)
                        best_dec.conformal_q = cal.q
                        best_dec.probe = True
                        self.admission.conformal_probes += 1
                        self._conformal_reject_streak = 0
                        reject, reason = False, "conformal_probe"
                else:
                    self._conformal_reject_streak = 0
                if not reject:
                    self._calibrator(best_id).pending.append(best_dec)
            else:
                reject, reason = self._should_reject_slo(best_score, all_scores)
            if absolute_would_reject != reject:
                self.admission.absolute_vs_active_disagree += 1

            if reject:
                self.admission.rejected_slo += 1
                retry = max(1, int(best_score / 1000.0))
                raise AdmissionError(
                    f"admission rejected ({self.admission_mode}: {reason})",
                    retry_after_sec=retry,
                )

            # Refresh a neglected estimate, without moving a conversation for it.
            if not best_dec.affinity_hit and not self._is_conformal():
                stale = self._stale_candidate(candidates)
                if stale:
                    _, best_id, best_dec = stale

            self._mark_admitted(self.predictors[best_id])
            self._last_picked[best_id] = self.admission.admitted
            if blocks:
                if self._block_match(best_id, blocks) > 0.0:
                    self.block_hits += 1
                self._remember_blocks(best_id, blocks)
            self.prefix_cache[pkey] = best_id
            self.prefix_cache.move_to_end(pkey)
            while len(self.prefix_cache) > self.affinity_cache_size:
                self.prefix_cache.popitem(last=False)
                self.affinity_evictions += 1
            self.admission.admitted += 1
            # Affinity stats (session/prefix stickiness)
            self.affinity_decisions += 1
            if best_dec.affinity_hit:
                self.affinity_hits += 1
            self._log_decision(best_dec)
            self.last_decision = best_dec
            return best_id, best_dec

    def _log_decision(self, dec: RoutingDecision) -> None:
        self.decision_log.append(dec.as_dict())

    def _mark_admitted(self, pred: DualTimescaleNLMS) -> None:
        """Account for one admitted request: in flight, and when it arrived."""
        pred.pending += 1
        pred.inflight_log.append(pred.pending)

    def release(
        self, worker_id: str, decision: Optional[RoutingDecision] = None
    ) -> None:
        with self._lock:
            if worker_id in self.predictors and self.predictors[worker_id].pending > 0:
                self.predictors[worker_id].pending -= 1
            cal = self.conformal.get(worker_id)
            if cal is not None:
                # The request left without a latency sample: forget its record so
                # later completions are not matched against it.
                cal.take(decision)

    def feedback(
        self,
        worker_id: str,
        e2e_ms: float,
        tokens: int,
        *,
        predicted_ms: Optional[float] = None,
        success: bool = True,
        decision: Optional[RoutingDecision] = None,
    ) -> None:
        """Record the outcome of one request.

        ``success=False`` marks an engine-side failure: the latency is NOT fed to
        the learner (an error path is not a latency sample) and it is counted in
        ``failed_total`` so ``goodput_fraction`` cannot report a perfect score for
        a run where requests failed.
        """
        with self._lock:
            inflight = 1
            if worker_id in self.predictors:
                # In-flight depth when this request was *admitted*: the one signal
                # that tells queueing apart from a slow engine. Popped on failure
                # too, so a dead request cannot desynchronise the log.
                log = self.predictors[worker_id].inflight_log
                if log:
                    inflight = log.popleft()
            # Conformal: the bound this request was admitted under. Prefer the
            # decision handed back by the caller (exact pairing); otherwise fall
            # back to FIFO order, which is exact for sequential traffic.
            cal = self.conformal.get(worker_id)
            c_rec: Optional[RoutingDecision] = None
            if cal is not None:
                c_rec = cal.take(decision)
            if success and cal is not None and c_rec is not None:
                c_bound = float(c_rec.admit_bound_ms or 0.0)
                c_score = float(c_rec.total_ms)
                c_probe = bool(c_rec.probe)
                if not c_probe:
                    self.admission.conformal_updates += 1
                if cal.update(
                    e2e_ms,
                    c_bound,
                    slo_ms=self.slo_ms,
                    score_ms=c_score,
                    probe=c_probe,
                ):
                    self.admission.conformal_misses += 1
            if success:
                if worker_id in self.predictors:
                    self._adopt_peer_model(worker_id, e2e_ms, tokens)
                    info = self.predictors[worker_id].update(e2e_ms, tokens, inflight)
                    if worker_id in self.rls:
                        self.rls[worker_id].update(e2e_ms, tokens)
                    if worker_id in self.ewma_e2e:
                        n = int(self.ewma_samples.get(worker_id, 0))
                        if n <= 0:
                            # first sample: set level, do not blend with prior
                            self.ewma_e2e[worker_id] = float(e2e_ms)
                        else:
                            prev = self.ewma_e2e[worker_id]
                            a = self.ewma_alpha
                            self.ewma_e2e[worker_id] = a * float(e2e_ms) + (1.0 - a) * prev
                        self.ewma_samples[worker_id] = n + 1
                    sample = {
                        "unix_ms": int(time.time() * 1000),
                        "worker_id": worker_id,
                        "tokens": tokens,
                        **info,
                        "mode": self.predictors[worker_id].mode(),
                    }
                    self.pred_history.append(sample)
                self.admission.completed_total += 1
                self.admission.sum_e2e_ms += e2e_ms
                self.recent_e2e.append(float(e2e_ms))
                if e2e_ms <= self.slo_ms:
                    self.admission.completed_under_slo += 1
                else:
                    self.admission.completed_over_slo += 1
                self._fail_streak[worker_id] = 0
            else:
                self.admission.failed_total += 1
            if worker_id in self.predictors and self.predictors[worker_id].pending > 0:
                self.predictors[worker_id].pending -= 1

    def metrics(self) -> Dict[str, Any]:
        with self._lock:
            workers = {wid: p.snapshot() for wid, p in self.predictors.items()}
            n = len(self.pred_history)
            mae = sum(s["abs_err"] for s in self.pred_history) / n if n else 0.0
            mape = (sum(s["rel_err"] for s in self.pred_history) / n * 100.0) if n else 0.0
            tail = list(self.pred_history)[-200:] if n else []
            emp_p = (
                self._percentile(list(self.recent_e2e), self.admission_percentile)
                if self.recent_e2e
                else None
            )
            aff_n = max(1, self.affinity_decisions)
            return {
                "strategy": self.strategy,
                "nlms_mode": "dual" if self.dual else "single",
                "ablation": self.ablation.name,
                "workers": workers,
                "engine_metrics": dict(self.engine_snap),
                "use_engine_metrics": self.use_engine_metrics,
                "affinity": {
                    "decisions": self.affinity_decisions,
                    "hits": self.affinity_hits,
                    "hit_rate": self.affinity_hits / aff_n if self.affinity_decisions else 0.0,
                    "evictions": self.affinity_evictions,
                    "cache_size": len(self.prefix_cache),
                    "block_hits": self.block_hits,
                    "blocks_indexed": sum(len(v) for v in self.block_index.values()),
                    "capacity": self.affinity_cache_size,
                },
                "admission": self.admission.snapshot(
                    self.slo_ms,
                    not self.admission_off,
                    admission_mode=self.admission_mode,
                    empirical_p_ms=emp_p,
                    recent_e2e_n=len(self.recent_e2e),
                ),
                "conformal": {
                    wid: cal.snapshot() for wid, cal in self.conformal.items()
                },
                "last_decision": self.last_decision.as_dict() if self.last_decision else None,
                "decisions": list(self.decision_log),
                "prediction": {
                    "count": n,
                    "mae_ms": mae,
                    "mape_pct": mape,
                    "samples": tail,
                },
            }

    def note_hedge(self, won: bool = False) -> None:
        with self._lock:
            if won:
                self.admission.hedge_wins += 1
            else:
                self.admission.hedges += 1

    def note_failover(self) -> None:
        with self._lock:
            self.admission.failovers += 1

    def reset_stats(self) -> None:
        with self._lock:
            self.admission = AdmissionStats()
            self.pred_history.clear()
            self.decision_log.clear()
            self.affinity_decisions = 0
            self.affinity_hits = 0
            self.affinity_evictions = 0
            self.prefix_cache.clear()
            self.block_index.clear()
            self.block_hits = 0
            self._last_picked.clear()
            self._fail_streak.clear()
