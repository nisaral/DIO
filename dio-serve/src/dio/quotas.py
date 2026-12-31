"""Per-client keys, rate limits and priority classes for a gateway several people share.

Each client has its own key, a priority (``high``, ``normal`` or ``low``), and optional limits:
``max_concurrent`` requests in flight and ``requests_per_minute``. With a global
``max_inflight`` set, lower priorities are turned away earlier as the gateway fills up
(low at 50% of it, normal at 80%, high at 100%), so a batch job cannot starve an interactive one.

Nothing here is enforced unless ``clients`` are configured, so existing setups are unchanged.
Keys are compared in constant time and never appear in metrics or logs.
"""
from __future__ import annotations

import hmac
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

SHARE = {"high": 1.0, "normal": 0.8, "low": 0.5}


@dataclass
class Client:
    name: str
    key: str
    priority: str = "normal"
    max_concurrent: int = 0
    requests_per_minute: int = 0
    in_flight: int = 0
    served: int = 0
    limited: int = 0
    shed: int = 0
    stamps: Deque[float] = field(default_factory=deque)


def parse_clients(raw: Any) -> List[Client]:
    out: List[Client] = []
    names = set()
    for item in raw or []:
        if not isinstance(item, dict) or not str(item.get("key") or "").strip():
            raise ValueError("each client needs a 'key'")
        name = str(item.get("name") or f"client-{len(out) + 1}")
        priority = str(item.get("priority") or "normal").lower()
        if priority not in SHARE:
            raise ValueError(f"client '{name}': priority must be high, normal or low")
        if name in names:
            raise ValueError(f"duplicate client name '{name}'")
        names.add(name)
        out.append(Client(name=name, key=str(item["key"]).strip(), priority=priority,
                          max_concurrent=max(0, int(item.get("max_concurrent") or 0)),
                          requests_per_minute=max(0, int(item.get("requests_per_minute") or 0))))
    return out


class QuotaManager:
    def __init__(self, clients: List[Client], max_inflight: int = 0) -> None:
        self.clients = clients
        self.max_inflight = max(0, int(max_inflight))
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.clients)

    def identify(self, key: Optional[str]) -> Optional[Client]:
        if not key:
            return None
        found = None
        for c in self.clients:  # no early exit: constant work per key
            if hmac.compare_digest(key, c.key):
                found = c
        return found

    def total_in_flight(self) -> int:
        return sum(c.in_flight for c in self.clients)

    def acquire(self, c: Client, now: Optional[float] = None) -> Tuple[bool, int, str, int]:
        """(allowed, status, message, retry_after_seconds)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            if self.max_inflight:
                limit = max(1, int(self.max_inflight * SHARE[c.priority]))
                if self.total_in_flight() >= limit:
                    c.shed += 1
                    return False, 503, f"gateway is busy; {c.priority}-priority requests are shed first", 2
            if c.max_concurrent and c.in_flight >= c.max_concurrent:
                c.limited += 1
                return False, 429, f"too many concurrent requests (limit {c.max_concurrent})", 1
            if c.requests_per_minute:
                while c.stamps and now - c.stamps[0] >= 60.0:
                    c.stamps.popleft()
                if len(c.stamps) >= c.requests_per_minute:
                    c.limited += 1
                    wait = max(1, int(60.0 - (now - c.stamps[0])) + 1)
                    return False, 429, f"rate limit of {c.requests_per_minute} requests per minute reached", wait
                c.stamps.append(now)
            c.in_flight += 1
            c.served += 1
            return True, 200, "", 0

    def release(self, c: Client) -> None:
        with self._lock:
            c.in_flight = max(0, c.in_flight - 1)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {"max_inflight": self.max_inflight, "in_flight": self.total_in_flight(),
                    "clients": [{"name": c.name, "priority": c.priority, "in_flight": c.in_flight,
                                 "served": c.served, "rate_limited": c.limited, "shed": c.shed,
                                 "max_concurrent": c.max_concurrent,
                                 "requests_per_minute": c.requests_per_minute} for c in self.clients]}
