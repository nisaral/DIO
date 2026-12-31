"""Learn how long completions really are, so routing sees expected work and not the ``max_tokens`` cap.

Most clients set a generous ``max_tokens`` and stop far earlier. Feeding the cap to the latency
model overstates the work and makes short requests look expensive. This keeps, per model name, an
exponentially weighted mean and mean absolute deviation of the completion tokens engines report,
and predicts ``mean + deviation`` (slightly pessimistic) bounded by the request's own cap.

It is opt-in (``learn_output_length``) because it changes the routing feature, and it returns
nothing until it has seen ``min_samples`` completions for that model.
"""
from __future__ import annotations

import threading
from typing import Dict, Optional


class OutputLengthModel:
    def __init__(self, alpha: float = 0.1, min_samples: int = 5, max_models: int = 64) -> None:
        self.alpha = alpha
        self.min_samples = min_samples
        self.max_models = max_models
        self._stats: Dict[str, Dict[str, float]] = {}
        self._lock = threading.Lock()

    def update(self, key: str, completion_tokens: int) -> None:
        if completion_tokens <= 0:
            return
        x = float(completion_tokens)
        with self._lock:
            s = self._stats.get(key)
            if s is None:
                if len(self._stats) >= self.max_models:
                    self._stats.pop(next(iter(self._stats)))
                self._stats[key] = {"mean": x, "dev": 0.0, "n": 1.0}
                return
            n = s["n"]
            a = max(self.alpha, 1.0 / (n + 1))  # plain average at first, then exponential
            s["dev"] += a * (abs(x - s["mean"]) - s["dev"])
            s["mean"] += a * (x - s["mean"])
            s["n"] = n + 1

    def predict(self, key: str, cap: int) -> Optional[int]:
        """Expected completion tokens, or None while there is too little data."""
        with self._lock:
            s = self._stats.get(key)
            if not s or s["n"] < self.min_samples:
                return None
            return max(1, min(int(cap), round(s["mean"] + s["dev"])))

    def snapshot(self) -> Dict[str, Dict[str, float]]:
        with self._lock:
            return {k: {"mean": round(v["mean"], 1), "dev": round(v["dev"], 1), "samples": int(v["n"])}
                    for k, v in self._stats.items()}
