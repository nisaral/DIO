<p align="center">
  <img src="dio-serve/docs/assets/logo.jpg" alt="DIO" width="120"/>
</p>

<h1 align="center">DIO</h1>

<p align="center">
  <strong>A load balancer for your vLLM and Ollama servers that learns which one is fast.</strong>
</p>

<p align="center">
  <a href="https://github.com/nisaral/DIO/actions/workflows/ci.yml"><img src="https://github.com/nisaral/DIO/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/python-3.9+-brightgreen.svg" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="Apache 2.0" />
  <a href="https://glama.ai/mcp/servers/nisaral/DIO"><img src="https://glama.ai/mcp/servers/nisaral/DIO/badges/score.svg" alt="Glama score" /></a>
</p>

Running the same model on two or more servers behind Nginx? Round-robin sends the
same share to the slow one. DIO times every response, learns each server's speed,
and routes to the one that will answer first, while keeping a conversation on the
same server so its prompt cache stays warm. No engine patches, no Kubernetes.

## Try it (no GPU needed)

```bash
pip install "git+https://github.com/nisaral/DIO.git#subdirectory=dio-serve"
```

```bash
dio demo
```

The demo runs three mock engines and slows the fastest one down mid-run:

```text
                              After the slowdown
| router           | mean latency | still sent to gpu-a | engine switches / session |
|------------------|--------------|---------------------|---------------------------|
| round-robin      |       801 ms |                 33% |                       7.5 |
| sticky (ip_hash) |       764 ms |                 14% |                       0.0 |
| DIO              |       676 ms |                 19% |                       3.0 |
```

These are mock engines: the table shows behaviour, not hardware performance.
Numbers vary a little from run to run.

## Use it

```bash
dio serve                          # finds Ollama, vLLM, SGLang, LM Studio, llama.cpp
```

```bash
dio serve -b 8000 -b gpu-box:8000  # or name your servers
```

Then point your client at DIO instead of at an engine:

| Client | Setting |
|---|---|
| OpenAI SDK, LangChain, curl | `base_url = http://localhost:8085/v1` |
| Ollama CLI, Open WebUI | `OLLAMA_HOST=http://localhost:8085` |
| Claude Desktop, Cursor, VS Code (MCP) | `dio mcp` |

Every response carries `X-DIO-Backend`, so you can see which server answered.

## When it helps, and when it does not

- **Servers that differ** (different GPUs, a shared or throttled box): this is the
  case DIO is for. On a real T4 + A30 pair running vLLM it cut mean latency by 42%
  and p95 by 61% against round-robin (5 seeds, one request at a time, 3B model).
- **Identical, idle servers:** expect no gain. Use round-robin.
- **Against sticky routing and least-busy routing**, on simulated engines
  (mean latency, DIO compared with the better of the two in each case):

  | Engines        | Light load | Heavy load |
  |----------------|------------|------------|
  | all equal      |        -2% |        +2% |
  | 1x / 2x / 3x   |       -24% |       -14% |
  | one slows 6x   |       -17% |       -27% |

  Negative is better for DIO. The default affinity setting was tuned on this
  simulator, so read these as best-case. Run it with
  `python benchmarks/sim_routing.py` in `dio-serve/`.

## What else it does

- **Load shedding** with a latency budget: `--slo-ms 5000`. The `conformal` mode
  keeps the share of admitted requests that miss the budget near a target you choose.
- **Multi-model routing** from a single `dio.yaml` (`dio init` writes one).
- **Embeddings** (`/v1/embeddings`) and **Prometheus metrics** (`/metrics`).
- **vLLM `/metrics`** (queue depth, KV cache) used when available.

## Docs

- [Package guide and configuration](dio-serve/README.md)
- [Architecture](dio-serve/docs/ARCHITECTURE.md) · [Production](dio-serve/docs/PRODUCTION.md) · [HTTP API](dio-serve/docs/API.md)
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Good first issues](https://github.com/nisaral/DIO/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)

DIO listens on this machine only unless you pass `--host 0.0.0.0`. It has no
built-in TLS and asks for no key by default, so set `DIO_API_KEY` and put it behind
an authenticating reverse proxy before exposing it.

## Research

The routing and admission design is written up with its replay and simulation
scripts in [`dio-serve/scripts/`](dio-serve/scripts/) and
[`dio-serve/results_conformal/`](dio-serve/results_conformal/). An earlier
"48% lower p99" result from this project was caused by a flaw in the load
generator and has been withdrawn.

## License

[Apache-2.0](LICENSE)
