"""Render gateway statistics in the Prometheus text format (no client library needed)."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def _label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def render(stats: Dict[str, Any]) -> str:
    """``stats`` is the dict returned by ``Scheduler.metrics()``."""
    admission, affinity, workers = stats["admission"], stats["affinity"], stats["workers"]
    lines: List[str] = []

    def metric(name: str, kind: str, help_text: str, samples: Iterable[Tuple[str, Any]]) -> None:
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {kind}")
        lines.extend(f"{name}{labels} {value}" for labels, value in samples)

    metric(
        "dio_requests_completed_total",
        "counter",
        "Requests an engine answered.",
        [("", admission["completed_total"])],
    )
    metric(
        "dio_requests_failed_total",
        "counter",
        "Requests that failed on the engine side.",
        [("", admission["failed_total"])],
    )
    metric(
        "dio_requests_under_slo_total",
        "counter",
        "Requests answered within the SLO budget (the numerator of goodput).",
        [("", admission["completed_under_slo"])],
    )
    metric(
        "dio_goodput_ratio",
        "gauge",
        "Share of attempts answered within the SLO budget. Failures count against it.",
        [("", round(admission["goodput_fraction"], 6))],
    )
    metric(
        "dio_failovers_total",
        "counter",
        "Requests retried on another backend after the first one failed.",
        [("", admission.get("failovers", 0))],
    )
    metric(
        "dio_hedges_total",
        "counter",
        "Duplicate requests sent to a second backend because the first was slow.",
        [("", admission.get("hedges", 0))],
    )
    metric(
        "dio_hedge_wins_total",
        "counter",
        "Hedged duplicates that answered before the original.",
        [("", admission.get("hedge_wins", 0))],
    )
    metric(
        "dio_requests_rejected_total",
        "counter",
        "Requests DIO refused to send to an engine.",
        [
            ('{reason="slo"}', admission["rejected_slo"]),
            ('{reason="vram"}', admission["rejected_vram"]),
            ('{reason="no_backend"}', admission["rejected_no_worker"]),
        ],
    )
    metric(
        "dio_affinity_decisions_total",
        "counter",
        "Routing decisions that considered affinity.",
        [("", affinity["decisions"])],
    )
    metric(
        "dio_affinity_hits_total",
        "counter",
        "Requests sent back to their conversation's engine.",
        [("", affinity["hits"])],
    )

    per_backend = [(f'{{backend="{_label(wid)}"}}', snap) for wid, snap in workers.items()]
    metric(
        "dio_backend_healthy",
        "gauge",
        "1 when the backend passes health checks.",
        [(labels, int(snap["healthy"])) for labels, snap in per_backend],
    )
    metric(
        "dio_backend_in_flight",
        "gauge",
        "Requests currently on the backend.",
        [(labels, snap["pending"]) for labels, snap in per_backend],
    )
    metric(
        "dio_backend_avg_latency_seconds",
        "gauge",
        "Smoothed end-to-end latency.",
        [(labels, round(snap["avg_latency_ms"] / 1000.0, 6)) for labels, snap in per_backend],
    )
    return "\n".join(lines) + "\n"
