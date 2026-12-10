"""``dio demo``: three mock engines, one of which slows down mid-run.

The same multi-turn agent workload is replayed through round-robin, sticky
round-robin (``ip_hash`` style) and DIO, and the three are printed side by side.
Everything is in-process mock engines: it demonstrates routing behaviour and is
not a hardware benchmark.
"""

from __future__ import annotations

import asyncio
import statistics
import time
from typing import Callable, Dict, List, Optional, Tuple

from rich.console import Console
from rich.table import Table

# (name, latency multiplier, simulated decode ms per token)
ENGINES = (
    ("gpu-a", 1.0, 1.5),  # fast
    ("gpu-b", 2.2, 3.5),  # older
    ("gpu-c", 3.6, 5.0),  # small / contended
)
SLOW_ENGINE = "gpu-a"
SLOW_FACTOR = 8.0  # the fast engine becomes the slowest one
ROUTERS = ("round-robin", "sticky (ip_hash)", "DIO")


async def _run_router(
    router: str,
    client,
    urls: Dict[str, str],
    gateway_url: str,
    slow_down: Callable[[], None],
    agents: int,
    turns: int,
) -> Dict[str, float]:
    names = list(urls)
    slow_after = agents * turns // 3
    state = {"done": 0, "sent": 0, "slowed_at": None}
    after: List[Tuple[str, float]] = []  # requests sent after the slowdown
    per_session: List[List[str]] = []
    failed = 0

    async def session(agent: int) -> None:
        nonlocal failed
        used: List[str] = []
        per_session.append(used)
        system = (
            f"You are agent-{agent}, a coding assistant working in a monorepo. Be concise, "
            "prefer small diffs and explain the risk of each change. "
            f"This is session {agent}."
        )
        history = [{"role": "system", "content": system}]
        for turn in range(turns):
            history.append({"role": "user", "content": f"Turn {turn}: refactor module_{turn}."})
            body = {"model": "demo", "messages": [history[0], *history[-5:]], "max_tokens": 32}
            if router == "round-robin":
                engine: Optional[str] = names[state["sent"] % len(names)]
                url = urls[engine]
            elif router == "DIO":
                engine, url = None, gateway_url
            else:
                engine = names[agent % len(names)]
                url = urls[engine]
            state["sent"] += 1
            sent_after_slowdown = state["slowed_at"] is not None
            t0 = time.perf_counter()
            resp = await client.post(f"{url}/v1/chat/completions", json=body)
            ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 200:
                failed += 1
                continue
            engine = resp.headers.get("X-DIO-Backend") or engine or "?"
            used.append(engine)
            if sent_after_slowdown:
                after.append((engine, ms))
            state["done"] += 1
            if state["slowed_at"] is None and state["done"] >= slow_after:
                state["slowed_at"] = time.perf_counter()
                slow_down()
            history.append({"role": "assistant", "content": "ok"})

    await asyncio.gather(*(session(i) for i in range(agents)))

    switches = [sum(a != b for a, b in zip(s, s[1:])) for s in per_session if len(s) > 1]
    return {
        "mean_ms": statistics.fmean(ms for _, ms in after) if after else 0.0,
        "slow_share": sum(e == SLOW_ENGINE for e, _ in after) / len(after) if after else 0.0,
        "switches": statistics.fmean(switches) if switches else 0.0,
        "failed": failed,
    }


async def run_demo(
    console: Console, *, port: int = 8085, agents: int = 6, turns: int = 12
) -> Dict[str, Dict[str, float]]:
    """Run the three routers and print the comparison. Returns the raw numbers."""
    import httpx
    import uvicorn

    from dio.backends import Backend, MockBackendServer
    from dio.gateway import DIOGateway

    servers = {
        name: MockBackendServer(
            port=19001 + i, latency_mult=mult, decode_ms_per_token=decode, name=name
        )
        for i, (name, mult, decode) in enumerate(ENGINES)
    }
    for srv in servers.values():
        await srv.start()

    gateway = DIOGateway(
        backends=[Backend(id=n, base_url=s.base_url) for n, s in servers.items()],
        admission_off=True,
        host="127.0.0.1",
        port=port,
        cache_bonus_ms=300.0,
        engine_metrics=False,  # the mocks expose no Prometheus endpoint
        initial_slope=1.0,
        initial_intercept=120.0,
    )
    server = uvicorn.Server(
        uvicorn.Config(gateway.app, host="127.0.0.1", port=port, log_level="error")
    )
    serving = asyncio.create_task(server.serve())

    def slow_down() -> None:
        servers[SLOW_ENGINE].latency_mult = SLOW_FACTOR

    results: Dict[str, Dict[str, float]] = {}
    try:
        gateway_url = f"http://127.0.0.1:{port}"
        async with httpx.AsyncClient(timeout=60.0) as client:
            for _ in range(100):
                if server.started:
                    break
                await asyncio.sleep(0.05)
            if not server.started:
                raise RuntimeError(f"could not start the demo gateway on port {port}")
            console.print(
                f"3 mock engines, {agents} agent sessions x {turns} turns. A third of the way "
                f"in, [bold]{SLOW_ENGINE}[/bold] (the fastest) slows down {SLOW_FACTOR:g}x.\n"
            )
            urls = {n: s.base_url for n, s in servers.items()}
            for router in ROUTERS:
                console.print(f"  running {router} ...")
                servers[SLOW_ENGINE].latency_mult = ENGINES[0][1]
                gateway.scheduler.reset_stats()
                results[router] = await _run_router(
                    router, client, urls, gateway_url, slow_down, agents, turns
                )
    finally:
        server.should_exit = True
        await asyncio.gather(serving, return_exceptions=True)
        for srv in servers.values():
            await srv.stop()

    table = Table(title="After the slowdown")
    table.add_column("router")
    table.add_column("mean latency", justify="right")
    table.add_column(f"still sent to {SLOW_ENGINE}", justify="right")
    table.add_column("engine switches / session", justify="right")
    for router in ROUTERS:
        r = results[router]
        style = "bold green" if router == "DIO" else None
        table.add_row(
            router,
            f"{r['mean_ms']:.0f} ms",
            f"{r['slow_share']:.0%}",
            f"{r['switches']:.1f}",
            style=style,
        )
    console.print()
    console.print(table)
    console.print(
        "Fewer switches means the engine's prompt cache stays warm. "
        "Mock engines: this shows behaviour, not hardware performance."
    )
    console.print(
        "\nPoint it at your own engines:  [cyan]dio serve -b 11434[/cyan]   "
        "or just  [cyan]dio serve[/cyan]  to auto-detect."
    )
    return results
