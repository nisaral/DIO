"""CLI: dio serve | dio demo | dio bench-smoke | dio check-config"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from typing import List, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

app = typer.Typer(
    name="dio",
    help="DIO - a load balancer for vLLM / Ollama / SGLang that learns which server is fast.",
    add_completion=False,
    no_args_is_help=True,
)
console = Console()


def _setup_logging(level: int = logging.INFO) -> None:
    """Configure DIO's own logger, leaving the host application's logging alone.

    stdout stays reserved for command output; logs go to stderr. httpx/httpcore are
    pinned to WARNING because their INFO level logs one line per upstream request.
    """
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(name)s] %(levelname)s %(message)s")
    )
    dio_log = logging.getLogger("dio")
    if not dio_log.handlers:
        dio_log.addHandler(handler)
    dio_log.setLevel(level)
    # Avoid duplicate records when the embedding application also configures root.
    dio_log.propagate = False
    for noisy in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _version_callback(value: bool) -> None:
    if value:
        from dio import __version__

        console.print(f"dio-serve {__version__}")
        raise typer.Exit()


@app.callback()
def _bootstrap(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the DIO version and exit.",
    ),
) -> None:
    """Set up CLI logging before any command body runs."""
    _setup_logging()


def _normalize_url(url: str) -> str:
    """Accept ``8000``, ``host:8000`` or a full URL."""
    url = url.strip()
    if url.isdigit():
        return f"http://127.0.0.1:{url}"
    if "://" not in url:
        return f"http://{url}"
    return url


def _parse_backends(values: List[str], tiers: List[str], vrams: List[float]) -> list:
    from dio.backends import Backend

    backends = []
    for i, raw in enumerate(values):
        # formats: PORT | host:port | URL, optionally prefixed id= and suffixed ;tier=large
        bid = f"b{i}"
        url = raw
        tier = tiers[i] if i < len(tiers) else "small"
        vram = vrams[i] if i < len(vrams) else 24000.0
        if "=" in raw and "://" not in raw.split("=", 1)[0]:
            # id=url
            bid, url = raw.split("=", 1)
        if ";tier=" in url:
            url, tier = url.split(";tier=", 1)
        backends.append(
            Backend(
                id=bid.strip(),
                base_url=_normalize_url(url),
                tier=tier.strip(),
                total_vram_mb=vram,
                free_vram_mb=vram,
            )
        )
    return backends


def _detect_backends() -> tuple:
    """Backends and model map for engines listening on the usual local ports."""
    import os
    import tempfile

    from dio.config_file import detect_local_backends, generate_detected_config, load_config_file

    found = asyncio.run(detect_local_backends())
    if not found:
        return [], {}
    fd, path = tempfile.mkstemp(suffix=".yaml")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(generate_detected_config(found))
        backends, _cfg, model_map = load_config_file(path)
    finally:
        os.unlink(path)
    return backends, model_map


@app.command("serve")
def serve(
    ctx: typer.Context,
    backend: List[str] = typer.Option(
        [],
        "--backend",
        "-b",
        help="Engine to route to (repeatable): PORT | host:port | URL | id=URL. "
        "Omit to use dio.yaml, or auto-detect local engines.",
    ),
    config_file: Optional[str] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to dio.yaml config file (auto-discovered if omitted)",
    ),
    host: str = typer.Option(
        "127.0.0.1", "--host", help="Address to listen on; 0.0.0.0 serves other machines"
    ),
    port: int = typer.Option(8085, "--port", "-p"),
    strategy: str = typer.Option(
        "nlms",
        "--strategy",
        help="nlms|rls|ewma|static|round_robin|least_loaded",
    ),
    nlms_mode: str = typer.Option("dual", "--nlms-mode", help="dual|single"),
    slo_ms: float = typer.Option(
        5000.0, "--slo-ms", help="Latency budget (ms). Setting it turns on load shedding."
    ),
    admission_off: bool = typer.Option(False, "--admission-off", help="Disable SLO admission rejects"),
    admission_mode: str = typer.Option(
        "empirical",
        "--admission-mode",
        help="absolute|empirical|strict|rank_only|conformal (conformal = online-calibrated bound vs SLO)",
    ),
    tokenizer: str = typer.Option(
        "",
        "--tokenizer",
        help="HF tokenizer name for token feature (default: heuristic len/4)",
    ),
    engine_metrics: bool = typer.Option(
        True,
        "--engine-metrics/--no-engine-metrics",
        help="Scrape backend /metrics (vLLM Prometheus) into hybrid cost",
    ),
    cache_bonus_ms: float = typer.Option(
        200.0,
        "--cache-bonus-ms",
        help="Session/prefix affinity bonus (ms) in joint cost",
    ),
    ablation: str = typer.Option("full", "--ablation"),
    tier: List[str] = typer.Option([], "--tier", help="Tier per backend (same order as --backend)"),
    vram: List[float] = typer.Option([], "--vram", help="Total VRAM MB per backend"),
) -> None:
    """
    Start DIO gateway in front of existing OpenAI-compatible engines.

    With no arguments it reads dio.yaml, or finds Ollama / vLLM / SGLang on this machine.

    Short form: ``dio serve -b 8000 -b 8001``

    Example (two vLLM servers)::

        # GPU0
        python -m vllm.entrypoints.openai.api_server --model meta-llama/Llama-3.2-3B-Instruct --port 8000
        # GPU1
        CUDA_VISIBLE_DEVICES=1 python -m vllm.entrypoints.openai.api_server --model ... --port 8001

        dio serve -b http://127.0.0.1:8000 -b http://127.0.0.1:8001 --port 8085

        # Client
        curl http://127.0.0.1:8085/v1/chat/completions -H 'Content-Type: application/json' \\
          -d '{"model":"default","messages":[{"role":"user","content":"hi"}]}'
    """
    import os

    from pydantic import ValidationError

    from dio import DIOConfig, DIOGateway
    from dio.config_file import ConfigError, discover_config, load_config_file

    flags = {
        "host": host,
        "port": port,
        "strategy": strategy,
        "nlms_mode": nlms_mode,
        "slo_ms": slo_ms,
        "admission_off": admission_off,
        "admission_mode": admission_mode,
        "tokenizer": tokenizer,
        "engine_metrics": engine_metrics,
        "cache_bonus_ms": cache_bonus_ms,
        "ablation": ablation,
    }

    def typed(name: str) -> bool:
        source = ctx.get_parameter_source(name)
        return source is not None and source.name == "COMMANDLINE"

    def with_tokenizer(values: dict) -> dict:
        if "tokenizer" in values:
            name = values.pop("tokenizer")
            values.update(tokenizer_name=name or None, use_tokenizer=bool(name))
        return values

    model_map = {}
    path = config_file or (None if backend else discover_config())
    try:
        if path:
            file_backends, file_cfg, model_map = load_config_file(str(path))
            console.print(f"[green]Loaded config from[/green] {path}")
            # Flags typed on the command line win over the file.
            overrides = with_tokenizer({k: v for k, v in flags.items() if typed(k)})
            cfg = DIOConfig(**{**file_cfg.model_dump(), **overrides})
            backends = _parse_backends(backend, tier, vram) if backend else file_backends
        else:
            # Pass only what was typed, so DIO_* environment variables still apply.
            values = {k: v for k, v in flags.items() if typed(k)}
            asked_for_admission = any(
                typed(k) for k in ("slo_ms", "admission_mode")
            ) or any(k in os.environ for k in ("DIO_SLO_MS", "DIO_ADMISSION_MODE"))
            if not asked_for_admission:
                # A single slow local model must not start answering 503 on its
                # own: shedding starts once you give a budget (--slo-ms) or a mode.
                values["admission_mode"] = "rank_only"
            cfg = DIOConfig(**with_tokenizer(values))
            if backend:
                backends = _parse_backends(backend, tier, vram)
            else:
                console.print("[dim]No --backend or dio.yaml: looking for local engines...[/dim]")
                backends, model_map = _detect_backends()
    except (ConfigError, ValidationError, ValueError) as e:
        console.print(f"[red]Invalid config:[/red] {e}")
        raise typer.Exit(2) from None
    except FileNotFoundError:
        console.print(f"[red]Config file not found:[/red] {path}")
        raise typer.Exit(1) from None

    if not backends:
        console.print("[red]No engines found.[/red] Start Ollama or vLLM, or point at one:")
        console.print("  dio serve -b 11434")
        console.print("  dio serve -b http://gpu-host:8000 -b http://other-host:8000")
        console.print("Just looking? Run [cyan]dio demo[/cyan] (no GPU needed).")
        raise typer.Exit(1)

    table = Table(title="DIO backends")
    table.add_column("id")
    table.add_column("url")
    table.add_column("tier")
    table.add_column("models", overflow="fold")
    for b in backends:
        models = b.labels.get("models", b.model or "-")
        table.add_row(b.id, b.base_url, b.tier, models)
    console.print(table)

    if model_map:
        mt = Table(title="Model -> Backend routing")
        mt.add_column("model")
        mt.add_column("backends")
        for m, bids in model_map.items():
            mt.add_row(m, ", ".join(bids))
        console.print(mt)

    # 0.0.0.0 is a bind address, not a destination: hand the user a URL that works.
    client_host = "127.0.0.1" if cfg.host in ("0.0.0.0", "::", "") else cfg.host
    console.print(
        Panel.fit(
            f"[bold]strategy[/bold]={cfg.strategy}  [bold]nlms[/bold]={cfg.nlms_mode}  "
            f"[bold]slo[/bold]={cfg.slo_ms}ms  [bold]listen[/bold]={cfg.host}:{cfg.port}\n"
            f"OpenAI base_url -> [cyan]http://{client_host}:{cfg.port}/v1[/cyan]\n"
            f"Ollama base_url -> [cyan]http://{client_host}:{cfg.port}/api[/cyan]",
            title="DIO Serve",
        )
    )
    if cfg.host in ("127.0.0.1", "localhost", "::1"):
        console.print("[dim]Listening on this machine only. Use --host 0.0.0.0 (and DIO_API_KEY) to serve others.[/dim]")
    gw = DIOGateway(backends=backends, config=cfg, model_map=model_map)
    gw.run()


@app.command("demo")
def demo(
    port: int = typer.Option(8085, "--port", "-p"),
    agents: int = typer.Option(6, "--agents", help="Concurrent agent sessions"),
    turns: int = typer.Option(12, "--turns", help="Turns per session"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show gateway logs"),
) -> None:
    """
    Zero-GPU demo: one engine slows down mid-run; compare round-robin, sticky and DIO.
    """
    from dio.demo import run_demo

    if not verbose:
        logging.getLogger("dio").setLevel(logging.ERROR)
    results = asyncio.run(run_demo(console, port=port, agents=agents, turns=turns))
    if any(r["failed"] for r in results.values()):
        raise typer.Exit(1)


@app.command("bench-smoke")
def bench_smoke(
    requests: int = typer.Option(40, "--requests", "-n"),
    concurrency: int = typer.Option(4, "--concurrency", "-c"),
) -> None:
    """Compare NLMS vs round_robin on mock backends (quick paper smoke)."""
    from dio import DIOGateway
    from dio.backends import Backend, MockBackendServer

    async def one_strategy(strategy: str) -> dict:
        fast = MockBackendServer(port=19101, latency_mult=1.0, decode_ms_per_token=6.0, name="f")
        slow = MockBackendServer(port=19102, latency_mult=3.0, decode_ms_per_token=20.0, name="s")
        await fast.start()
        await slow.start()
        gw = DIOGateway(
            backends=[
                Backend(id="f", base_url=fast.base_url),
                Backend(id="s", base_url=slow.base_url),
            ],
            strategy=strategy,  # type: ignore
            admission_off=True,
            slo_ms=60000,
            host="127.0.0.1",
            port=18085,
        )
        import uvicorn

        config = uvicorn.Config(gw.app, host="127.0.0.1", port=18085, log_level="error")
        server = uvicorn.Server(config)
        task = asyncio.create_task(server.serve())
        await asyncio.sleep(0.6)

        import httpx

        lats = []
        async with httpx.AsyncClient(timeout=60.0) as client:
            sem = asyncio.Semaphore(concurrency)

            async def hit(i: int):
                async with sem:
                    t0 = time.perf_counter()
                    r = await client.post(
                        "http://127.0.0.1:18085/v1/chat/completions",
                        json={
                            "model": "m",
                            "messages": [{"role": "user", "content": f"q{i} " + ("word " * (10 + i % 30))}],
                            "max_tokens": 24,
                        },
                    )
                    lats.append((time.perf_counter() - t0) * 1000)
                    return r.status_code

            codes = await asyncio.gather(*[hit(i) for i in range(requests)])
        server.should_exit = True
        await task
        await fast.stop()
        await slow.stop()
        lats.sort()
        p99 = lats[int(0.99 * (len(lats) - 1))] if lats else None
        return {
            "strategy": strategy,
            "ok": sum(1 for c in codes if c == 200),
            "p50_ms": lats[len(lats) // 2] if lats else None,
            "p99_ms": p99,
            "mape": gw.scheduler.metrics()["prediction"]["mape_pct"],
        }

    async def _run():
        rows = []
        for s in ("round_robin", "nlms"):
            console.print(f"Running {s}...")
            rows.append(await one_strategy(s))
        table = Table(title="bench-smoke")
        for col in ("strategy", "ok", "p50_ms", "p99_ms", "mape"):
            table.add_column(col)
        for r in rows:
            table.add_row(
                r["strategy"],
                str(r["ok"]),
                f"{r['p50_ms']:.0f}" if r["p50_ms"] else "-",
                f"{r['p99_ms']:.0f}" if r["p99_ms"] else "-",
                f"{r['mape']:.1f}",
            )
        console.print(table)

    asyncio.run(_run())


@app.command("init")
def init(
    output: str = typer.Option(
        "dio.yaml",
        "--output",
        "-o",
        help="Output file path",
    ),
    detect: bool = typer.Option(
        True,
        "--detect/--no-detect",
        "-d/-n",
        help="Auto-detect running local engines (Ollama on 11434, vLLM on 8000/8001, SGLang on 30000)",
    ),
    force: bool = typer.Option(False, "--force", "-f", help="Overwrite existing file"),
) -> None:
    """
    Generate a starter dio.yaml config file with optional auto-discovery of local engines.
    """
    import asyncio
    import os

    from dio.config_file import (
        detect_local_backends,
        generate_detected_config,
        generate_example_config,
    )

    if os.path.exists(output) and not force:
        console.print(f"[yellow]{output} already exists.[/yellow] Use --force to overwrite.")
        raise typer.Exit(1)

    discovered = []
    if detect:
        console.print("[dim]Scanning localhost for running inference engines...[/dim]")
        try:
            discovered = asyncio.run(detect_local_backends())
        except Exception:
            discovered = []

    if discovered:
        console.print(f"[green]Discovered {len(discovered)} active inference engine(s):[/green]")
        for b in discovered:
            models_str = ", ".join(b.get("models", []))
            console.print(
                f"  [cyan]*[/cyan] {b['id']} ({b['engine']}) at {b['url']} [dim]models: {models_str}[/dim]"
            )
        content = generate_detected_config(discovered)
    else:
        if detect:
            console.print("[dim]No active local engines found; generating template config.[/dim]")
        content = generate_example_config()

    with open(output, "w", encoding="utf-8") as f:
        f.write(content)

    console.print(f"[green][OK] Created {output}[/green]")
    console.print("")
    console.print("Next steps:")
    console.print(f"  1. Review [cyan]{output}[/cyan]")
    console.print("  2. Run [cyan]dio serve[/cyan] (auto-loads dio.yaml)")


@app.command("config")
def config_show(
    config_file: Optional[str] = typer.Option(
        None, "--config", "-c", help="Config file path",
    ),
) -> None:
    """Show resolved configuration from dio.yaml (or specify a path)."""
    from dio.config_file import ConfigError, discover_config, load_config_file

    try:
        backends, cfg, model_map = load_config_file(config_file)
    except ConfigError as e:
        console.print(f"[red]Invalid config:[/red] {e}")
        raise typer.Exit(2) from None
    except FileNotFoundError:
        console.print("[yellow]No dio.yaml found.[/yellow] Run [cyan]dio init[/cyan] to create one.")
        raise typer.Exit(1) from None

    found = config_file or discover_config()
    console.print(f"Config: [cyan]{found}[/cyan]\n")

    table = Table(title="Backends")
    table.add_column("id")
    table.add_column("url")
    table.add_column("tier")
    table.add_column("engine")
    table.add_column("models", overflow="fold")
    for b in backends:
        table.add_row(
            b.id, b.base_url, b.tier,
            b.labels.get("engine", "openai"),
            b.labels.get("models", b.model or "-"),
        )
    console.print(table)

    if model_map:
        console.print("")
        mt = Table(title="Model Routing")
        mt.add_column("model")
        mt.add_column("backends")
        for m, bids in model_map.items():
            mt.add_row(m, ", ".join(bids))
        console.print(mt)

    console.print("")
    console.print(Panel.fit(
        f"strategy={cfg.strategy}  nlms_mode={cfg.nlms_mode}\n"
        f"slo_ms={cfg.slo_ms}  admission={cfg.admission_mode}\n"
        f"engine_metrics={cfg.engine_metrics}  port={cfg.port}",
        title="Scheduler",
    ))


@app.command("mcp")
def mcp(
    gateway_url: str = typer.Option(
        "http://127.0.0.1:8085",
        "--gateway-url",
        "-g",
        help="DIO Gateway base URL to connect to",
    ),
) -> None:
    """Run DIO as a Model Context Protocol (MCP) server over stdio for AI-IDE integration."""
    from dio.mcp import DIOMCPServer

    server = DIOMCPServer(gateway_url=gateway_url)
    try:
        asyncio.run(server.run_stdio())
    except (KeyboardInterrupt, SystemExit):
        pass


@app.command("version")
def version() -> None:
    from dio import __version__

    console.print(f"dio-serve {__version__}")


@app.command("check-config")
def check_config(
    file: str = typer.Argument(
        ...,
        help="Path to the dio.yaml / dio.json config file to validate",
    ),
) -> None:
    """
    Validate a DIO config file without starting the gateway.

    Exits 0 when the config loads cleanly, 1 when the file cannot be read,
    and 2 when the file parses but is not a usable DIO configuration.
    """
    import yaml

    from dio.config_file import ConfigError, load_config_file

    try:
        backends, cfg, _model_map = load_config_file(file)
    except FileNotFoundError:
        console.print(f"[red]Config file not found:[/red] {file}")
        raise typer.Exit(1) from None
    except OSError as e:
        console.print(f"[red]Could not read config file:[/red] {file} ({e})")
        raise typer.Exit(1) from None
    except ConfigError as e:
        console.print(f"[red]Invalid config:[/red] {e}")
        raise typer.Exit(2) from None
    except (yaml.YAMLError, json.JSONDecodeError) as e:
        console.print(f"[red]Could not parse config:[/red] {e}")
        raise typer.Exit(2) from None

    console.print(
        f"[green]Config OK:[/green] {file} "
        f"({len(backends)} backend(s), strategy={cfg.strategy}, port={cfg.port})"
    )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
