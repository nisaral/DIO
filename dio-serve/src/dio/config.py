"""Runtime configuration (env + CLI)."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:  # pragma: no cover - typing only
    from dio.scheduler import AblationFlags


class DIOConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DIO_", extra="ignore")

    # Routing
    strategy: Literal[
        "nlms", "rls", "ewma", "static", "round_robin", "least_loaded"
    ] = "nlms"
    nlms_mode: Literal["dual", "single"] = "dual"
    ablation: Literal[
        "full", "no_queue", "no_vram", "no_vram_hard", "no_tier", "no_cache", "no_dual"
    ] = "full"

    # Admission: see admission_mode. slo_ms is the absolute/empirical budget.
    slo_ms: float = 5000.0
    admission_off: bool = False
    # absolute = reject if min ŷ-cost > slo (legacy; ŷ MAPE-sensitive)
    # empirical = reject using rolling observed latency percentile (preferred)
    # rank_only = VRAM/tier hard blocks only; NLMS used purely for ranking
    # strict = reject whenever the observed tail exceeds slo_ms, even when a
    #          clearly-better backend exists. "empirical" is a ranking gate
    #          first (it only sheds when the whole pool looks saturated), so a
    #          pool that is slow but unequal keeps answering 200s; use "strict"
    #          when the SLO is a real admission contract.
    # conformal = reject if the online-calibrated upper bound on latency
    #          exceeds slo_ms; long-run SLO-miss rate among (non-probe)
    #          admissions is at most conformal_alpha, with no assumption on the
    #          latency distribution.
    admission_mode: Literal[
        "absolute", "empirical", "strict", "rank_only", "conformal"
    ] = "empirical"
    admission_percentile: float = 95.0  # for empirical / strict modes
    conformal_alpha: float = 0.1  # target miss rate of the calibrated bound
    conformal_gamma: float = 0.2  # log-space step of the multiplier
    conformal_probe_every: int = 10  # admit every k-th reject as a probe; 0 = off
    # "slo": track the SLO-miss rate among admitted requests (risk control).
    # "bound": track coverage of the admit-time latency bound (more conservative).
    conformal_target: Literal["slo", "bound"] = "slo"
    recent_latency_window: int = 64

    # Cost coefficients (paper defaults)
    tier_mismatch_ms: float = 500.0
    cache_bonus_ms: float = 200.0  # session/prefix affinity bonus (headline for multi-turn)
    # The bonus is at least this share of the fastest engine's predicted service time,
    # so stickiness survives when requests take seconds. 0 keeps the fixed bonus only.
    affinity_ratio: float = 0.75
    # Send one request to an idle engine that has not been chosen for this many
    # decisions, so that an out-of-date estimate gets corrected. 0 never does.
    explore_every: int = 50
    # Bound on the prefix->worker LRU that implements session affinity. Too small
    # and a busy gateway evicts prefixes before their next turn arrives (affinity
    # hit rate collapses); the default holds ~2048 concurrent sessions.
    affinity_cache_size: int = 2048
    # Block-level prefix index: remember which backend saw each N-character prompt block and
    # prefer the one holding the longest shared prefix (approximates an engine's prefix cache,
    # also across different sessions that share a system prompt). 0 disables.
    prefix_block_chars: int = 0
    vram_soft_limit_mb: float = 4096.0
    vram_hard_limit_mb: float = 2400.0
    batch_size: float = 8.0

    # Hybrid engine metrics (vLLM /metrics scrape — still non-invasive)
    engine_metrics: bool = True
    metrics_interval_s: float = 1.0
    # Extra cost terms when metrics available (ms-scale, same units as other costs)
    kv_cache_cost_ms: float = 800.0  # * kv_cache_usage (0..1)
    engine_queue_cost_ms: float = 50.0  # * num_requests_waiting
    # Affinity: bonus scaled up when engine reports high prefix hit rate
    engine_prefix_hit_bonus_ms: float = 150.0

    # NLMS
    mu_fast: float = 0.1
    mu_slow: float = 0.01
    mu_bias: float = 0.005
    fast_slow_blend: float = 0.8
    # Mildly pessimistic cold-start for real engines (still online-adapted).
    initial_slope: float = 2.0
    initial_intercept: float = 150.0
    static_slope: float = 1.0
    static_intercept: float = 50.0
    # Robust NLMS update. A latency sample dominated by queueing rather than
    # service time is a fair mae/mape sample and a bad gradient: one 72-way
    # burst used to drag an intercept toward zero and inflate a slope until the
    # fit was worse than the mean it replaced. With this on, the error fed to
    # the *update* is clipped to +/-learner_err_clip*prediction, the per-sample
    # slope step is capped at learner_step_frac of the current slope, and
    # slope/intercept are bounded. mae/mape keep using the raw error, so the
    # outlier stays reported instead of being hidden by the clipping.
    learner_robust: bool = True
    learner_err_clip: float = 2.0
    learner_step_frac: float = 0.05
    learner_slope_max: float = 200.0
    learner_intercept_max: float = 1e6

    # Token feature for NLMS (prefer HF tokenizer when available)
    tokenizer_name: Optional[str] = None  # e.g. Qwen/Qwen2.5-3B-Instruct
    use_tokenizer: bool = True

    # Proxy
    # This machine only by default. Set 0.0.0.0 to serve other machines (and set api_key).
    host: str = "127.0.0.1"
    port: int = 8085
    request_timeout_s: float = 300.0
    # Extra attempts on a *different* backend when one fails before sending a response
    # (connection error, 502/503/504, 429). Streams are retried only before the first byte.
    max_retries: int = 1
    # Hedged requests (non-streaming only): if a backend has not answered after this many ms,
    # send a duplicate to another one and keep the first good answer. 0 = off. Capped at about
    # 10% extra traffic.
    hedge_after_ms: float = 0.0
    # Route on the completion length engines actually report, not the max_tokens cap.
    learn_output_length: bool = False
    # Interval (seconds) between SSE comment keep-alive frames (`: keep-alive\n\n`)
    # emitted while waiting for the first upstream byte on text/event-stream routes.
    # Keeps clients with short read timeouts alive during queue waits. 0 disables.
    sse_keepalive_s: float = 15.0
    health_interval_s: float = 5.0
    # Reject ``max_tokens`` above this instead of forwarding it: an unbounded
    # value pins an engine for as long as the engine will generate. 0 disables
    # the check (default), because the engine's own max_model_len is authoritative.
    max_tokens_cap: int = 0
    # Ceiling for the *routing feature* (prompt tokens + completion budget), not
    # for what is forwarded to the engine. A client may still ask an engine for
    # 10**9 tokens (the engine's max_model_len is authoritative), but one such
    # sample used to make the NLMS prediction ~10**9 ms and leave a permanent
    # crater in the mae/mape observability aggregates. 0 disables the clamp.
    token_feature_cap: int = 32768
    # Hard ceiling on a raw data-plane request body, enforced from Content-Length
    # before the JSON is parsed. 8 MiB is far above any real prompt and far below
    # what it takes to OOM the gateway; 0 disables.
    body_size_cap_bytes: int = 8 * 1024 * 1024
    # Ceiling on the extracted prompt (messages plus prompt text) in characters.
    # The tokenizer/feature path is the first thing to feel a multi-megabyte
    # prompt, and an engine bills GPU-seconds for the tokens that follow. 0 disables.
    prompt_chars_cap: int = 1_000_000

    # Security
    # When set, the admin surface (/debug/*) requires this key. DIO is a control
    # plane, not an auth layer: keep it behind an authenticating proxy and never
    # expose /debug/* on a public interface. Leaving this None keeps the historic
    # open-debug behavior (a loud warning is logged when binding non-loopback).
    api_key: Optional[str] = None
    # Per-client keys, priorities and limits (see dio.quotas). Empty = off.
    clients: list = []
    # Gateway-wide in-flight cap used to shed low-priority clients first. 0 = off.
    max_inflight: int = 0
    protect_debug: bool = True
    # When True (and api_key is set) the data plane -- /v1/* and /api/* -- also
    # requires the key. Off by default and deliberately so: DIO is a control
    # plane, not an auth layer, and most deployments terminate auth in front of
    # it. Turn it on when DIO is the only thing listening on the port.
    data_plane_auth: bool = False
    # Web pages allowed to call DIO from a browser, besides pages on this machine.
    # Exact origins such as "https://chat.example.com"; "*" allows every site.
    cors_origins: List[str] = []

    # Observability
    log_decisions: bool = True
    decision_log_size: int = 200
    pred_history_size: int = 5000


def ablation_from_name(name: str) -> "AblationFlags":
    from dio.scheduler import AblationFlags

    n = (name or "full").lower()
    f = AblationFlags(name=n)
    if n in ("no_queue", "-queue"):
        f.disable_queue = True
    elif n in ("no_vram", "-vram"):
        f.disable_vram_soft = True
        f.disable_vram_hard = True
    elif n == "no_vram_hard":
        f.disable_vram_hard = True
    elif n in ("no_tier", "-tier", "-tiers"):
        f.disable_tier = True
    elif n in ("no_cache", "-cache"):
        f.disable_cache = True
    elif n in ("no_dual", "single", "single_mu"):
        f.single_timescale = True
    return f
