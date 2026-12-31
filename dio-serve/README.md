# dio-serve

**A load balancer for your vLLM, Ollama, SGLang and TGI servers that learns which one is fast.**

[![Glama score](https://glama.ai/mcp/servers/nisaral/DIO/badges/score.svg)](https://glama.ai/mcp/servers/nisaral/DIO)

DIO speaks the OpenAI and Ollama HTTP APIs, times every response, and routes each
request to the server expected to answer first. Engines run unmodified.

## Quick start

```bash
pip install "git+https://github.com/nisaral/DIO.git#subdirectory=dio-serve"
dio demo                           # no GPU: watch it route around a slow engine
dio serve                          # auto-detect local engines and serve on :8085
dio serve -b 8000 -b gpu-box:8000  # or name them: PORT, host:port or URL
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8085/v1", api_key="unused")
reply = client.chat.completions.create(
    model="default", messages=[{"role": "user", "content": "Hello"}]
)
print(reply.choices[0].message.content)
```

For Ollama clients: `export OLLAMA_HOST=http://127.0.0.1:8085`.

Docker (Ollama, a model and DIO): `docker compose up` in `dio-serve/`.

## Configuration

`dio init` writes a `dio.yaml` from the engines it finds. `dio serve` loads it, and
flags typed on the command line override it.

```yaml
backends:
  - id: gpu-primary
    url: http://localhost:8000
    engine: vllm
    models: [meta-llama/Llama-3.2-3B-Instruct]
  - id: ollama-local
    url: http://localhost:11434
    engine: ollama
    models: [llama3]

scheduler:
  strategy: nlms          # nlms | rls | ewma | static | round_robin | least_loaded
  cache_bonus_ms: 200     # keep a conversation on the server that has its prefix
  affinity_ratio: 0.75    # ...or this share of service time, if larger
  engine_metrics: true    # read vLLM /metrics when available

admission:
  mode: rank_only         # rank_only | empirical | strict | conformal | absolute
  slo_ms: 30000

server:
  host: 127.0.0.1         # 0.0.0.0 to serve other machines; set DIO_API_KEY then
  port: 8085
```

Environment variables with a `DIO_` prefix work too (`DIO_SLO_MS=8000`).

DIO also serves `/v1/embeddings` (sent to the least busy engine) and Prometheus
metrics at `/metrics`. Requests with the same `X-Session-ID` header stay together.

### Load shedding

| Mode | Rejects (HTTP 503) when |
|---|---|
| `rank_only` | never; DIO only chooses the server |
| `empirical` | recent p95 is over budget and no server is clearly better |
| `strict` | recent p95 is over budget |
| `conformal` | the calibrated estimate for this request is over budget |
| `absolute` | the raw prediction is over budget (diagnostic) |

Without a config file, nothing is rejected unless you pass `--slo-ms` or
`--admission-mode`. In `conformal` mode, `DIO_CONFORMAL_ALPHA` (default `0.1`) is
the target share of admitted requests that may miss the budget over the long run.

### Retries, hedging and sharing

All of these are off or harmless unless you set them.

```yaml
server:
  max_retries: 1          # retry on another backend after a connection error or 429/502/503/504
  max_inflight: 64        # with `clients:`, shed low-priority clients first as this fills

scheduler:
  hedge_after_ms: 0       # >0: race a duplicate on a second backend if the first is slow (non-streaming)
  learn_output_length: false  # route on the completion length engines really report, not max_tokens
  prefix_block_chars: 0   # >0: prefer the backend that already saw the longest shared prompt prefix

clients:                  # per-client keys; clients send them as `Authorization: Bearer <key>`
  - {name: ui,    key: change-me-1, priority: high}
  - {name: batch, key: change-me-2, priority: low, max_concurrent: 2, requests_per_minute: 60}
```

- **Retries** only happen before any response bytes are sent, never for DIO's own rejections or client errors, and a stream that has started is not retried.
- **Hedging** costs extra engine work (the loser is cancelled, but an engine may keep generating), so it is capped at about 10% extra requests. Use it when tail latency matters and you have spare capacity.
- **`prefix_block_chars`** helps when several different long prompts are shared across conversations and each engine can only cache a few (see `benchmarks/sim_routing.py --shared-prefix`). With one shared prompt that every engine caches, it only concentrates traffic, so leave it off.
- **Clients** are rate limited per key (`429` with `Retry-After`); `/debug/clients` shows usage and never shows keys.
- New metrics: `dio_goodput_ratio`, `dio_requests_under_slo_total`, `dio_failovers_total`, `dio_hedges_total`, `dio_hedge_wins_total`.

### Multi-model routing

List `models` per backend. A request goes only to backends serving that model;
an unknown model gets `404 model_not_found`. With no model lists, all backends are
candidates.

## Commands

| Command | Does |
|---|---|
| `dio serve` | start the gateway |
| `dio demo` | zero-GPU comparison of round-robin, sticky and DIO |
| `dio init` | write `dio.yaml` from running engines |
| `dio config` / `dio check-config FILE` | show or validate configuration |
| `dio mcp` | MCP server over stdio for AI IDEs |

## MCP

```json
{
  "mcpServers": {
    "dio": { "command": "dio", "args": ["mcp", "--gateway-url", "http://127.0.0.1:8085"] }
  }
}
```

Tools: `dio_get_models`, `dio_predict_latency`, `dio_route_prompt`, `dio_cluster_status`.

## Observability and security

| Endpoint | Shows |
|---|---|
| `/health` | liveness, backend counts, goodput |
| `/debug/metrics` | learned speeds, prediction error, decision counters |
| `/debug/admission` | rejections and SLO tracking |
| `/debug/workers`, `/debug/engine`, `/debug/affinity` | backend health, scraped metrics, stickiness |

Without a key, the read-only views above and inference are open, while calls that
change DIO (such as adding a backend) are accepted only from the same machine and
not from other websites. Set `DIO_API_KEY` to protect all of `/debug/*`, add
`security.data_plane_auth: true` to protect `/v1/*` and `/api/*`, and put DIO
behind a TLS-terminating proxy before exposing it.

DIO listens on this machine only (`127.0.0.1`) unless you pass `--host 0.0.0.0`.
Browsers may call it from pages served on this machine; list any other origins
under `security.cors_origins`.

A conversation stays on one server using, in order: an `X-Session-ID` header, the
OpenAI `prompt_cache_key` field, or the messages up to the first user message.

## Limits

- Identical, idle servers gain nothing over round-robin.
- Latency predictions rank servers well but can be far off in absolute terms.
- Routing state is per process and is relearned after a restart.
- CI tests against mock engines, not a live GPU deployment.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check src tests
```

[Architecture](https://github.com/nisaral/DIO/blob/main/dio-serve/docs/ARCHITECTURE.md) ·
[Production](https://github.com/nisaral/DIO/blob/main/dio-serve/docs/PRODUCTION.md) ·
[HTTP API](https://github.com/nisaral/DIO/blob/main/dio-serve/docs/API.md) ·
[Changelog](https://github.com/nisaral/DIO/blob/main/CHANGELOG.md) ·
Apache-2.0
