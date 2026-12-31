# Production load balancing with DIO

## Operational contract

DIO is a CPU control plane, not an engine replacement. It is designed for stock
vLLM, SGLang, TGI, Ollama, and other OpenAI-compatible servers. The recommended
production posture is `admission_mode=empirical`: latency estimates can rank
workers usefully while remaining too poorly calibrated to gate traffic directly.

### Restart and replication

Learned slopes, recent latency samples, pending counts, and affinity mappings are
process-local. Restarting DIO does not restart engines, but it triggers a short
cold-start exploration period. Use one async process per model pool when possible;
run multiple replicas behind an L4/NLB when availability matters. Independent
learners are safe, although early decisions can differ during warm-up.

### Failure handling

- `/metrics` scraping is best-effort. Parse failures disable only optional telemetry
  terms; latency routing continues.
- Health/model probes mark failed workers unhealthy and re-admit them after recovery.
- Backend 5xx responses trigger health handling and are not treated as successful
  latency feedback.
- Admission 503 responses include `Retry-After`; monitor them separately from
  backend failures.
- A connection error or a 429/502/503/504 before any response bytes is retried once on another backend (`max_retries`); see the README.
- Keep `/debug/*` private. For several users, configure `clients:` (per-key rate limits and priorities); DIO is still not an identity provider.

### Model isolation

Use one DIO pool per model family and SLO class, or explicitly assign backend tiers.
Do not mix long-context and short-response models in one learner without validating
the resulting latency distribution.

## Is this mock code?

**No.** Production path:

1. You run **real** engines (vLLM, SGLang, TGI, Ollama, …) on GPUs.  
2. You register their HTTP URLs as `Backend(...)`.  
3. DIO **only** does: pick worker → HTTP forward → measure latency → NLMS update → admit/reject.

`MockBackendServer` exists **only** for CI and `dio demo`. Do not use mocks in production.

```python
# PRODUCTION
from dio import DIOGateway, Backend

gw = DIOGateway(
    backends=[
        Backend(id="gpu0", base_url="http://10.0.0.1:8000", tier="small"),
        Backend(id="gpu1", base_url="http://10.0.0.2:8000", tier="large"),
    ],
    strategy="nlms",
    nlms_mode="dual",
    slo_ms=30_000,
    admission_off=False,  # shed overload
)
gw.run(host="0.0.0.0", port=8085)
```

```bash
# PRODUCTION CLI
dio serve \
  -b gpu0=http://10.0.0.1:8000 \
  -b gpu1=http://10.0.0.2:8000 \
  --strategy nlms --slo-ms 30000 --port 8085
```

### Production features already in the library

| Feature | Behavior |
|---------|----------|
| Dual-timescale NLMS | Learns real e2e latency per backend under live traffic |
| Joint cost | Latency + queue + tier + VRAM |
| Admission | HTTP 503 + Retry-After when predicted cost > SLO |
| Health loop | Probes `/health` or `/v1/models`; marks dead backends unhealthy |
| 5xx handling | Marks backend unhealthy after server errors |
| Connection pool | httpx keepalive (200 max connections) |
| Hot register | `POST /debug/backends` or `gw.add_backend(...)` |
| Streaming | Proxies SSE when `stream: true` |
| Multi-engine styles | `api_style=openai` (default), `tgi_generate`, or `anthropic` |

---

## Why “OpenAI API” — not only “OpenAI models”

**OpenAI-compatible HTTP is the industry wire format for self-hosted LLMs**, not a lock-in to GPT models.

| Engine | Typical models | Wire API DIO uses |
|--------|----------------|-------------------|
| vLLM | Llama, Mistral, Qwen, Phi, Gemma, … | `/v1/chat/completions` |
| SGLang | same | OpenAI-compatible |
| TGI | HF models | OpenAI mode or `/generate` (`api_style="tgi_generate"`) |
| Anthropic | Claude Messages API | `/v1/messages` (`api_style="anthropic"`, non-streaming) |
| Ollama | local models | `/v1/chat/completions` |
| LocalAI / LiteLLM | many | OpenAI-compatible |

**Clients** (LangChain, OpenAI Python SDK, Cursor, custom apps) already speak this API.

**Models** are chosen by the engine:

```json
{ "model": "meta-llama/Llama-3.1-8B-Instruct", "messages": [...] }
```

DIO is **model-agnostic**. Llama vs Mistral is a backend config issue, not a DIO limitation.

### What about Anthropic / Gemini / Azure OpenAI cloud APIs?

Those are **different public HTTP schemas**. Options:

1. Put **LiteLLM** or a small adapter in front of them so they look OpenAI-compatible, then point DIO at that adapter.  
2. Extend `Backend.api_style` with more adapters (PRs welcome).  

Self-hosted research and most on-prem production fleets already use OpenAI-compatible engines — that is DIO’s primary market.

### TGI native example

```python
Backend(
    id="tgi0",
    base_url="http://10.0.0.3:8080",
    api_style="tgi_generate",  # maps OpenAI chat → /generate
)
```

Clients still call DIO with OpenAI chat format; DIO translates.

### Anthropic Messages API example

```python
Backend(
    id="claude0",
    base_url="https://api.anthropic.com",
    api_style="anthropic",  # maps OpenAI chat -> /v1/messages
    api_key="sk-ant-...",   # sent as x-api-key + anthropic-version header
    model="claude-3-5-sonnet-20241022",
)
```

Clients still call DIO with OpenAI `/v1/chat/completions` (`stream: false`); DIO
translates the request, headers, response, and token `usage` -> `reported_tokens`.
Streaming requests (`stream: true`) currently return HTTP 400 explicitly with
`unsupported_stream_adapter`.

---

## End-to-end production deployment (two vLLM backends + TLS)

This section builds on the existing `dio-serve/docker-compose.yml` to run DIO
behind a TLS-terminating reverse proxy in front of two real vLLM servers.

### 1. Copyable `dio.yaml`

```yaml
backends:
  - id: vllm-a
    url: http://10.0.1.10:8000
    tier: large
    engine: vllm
    api_key: replace-with-vllm-token-a
    timeout_s: 120
    models:
      - meta-llama/Llama-3.2-3B-Instruct

  - id: vllm-b
    url: http://10.0.1.11:8000
    tier: large
    engine: vllm
    api_key: replace-with-vllm-token-b
    timeout_s: 120
    models:
      - meta-llama/Llama-3.2-3B-Instruct

scheduler:
  strategy: nlms
  nlms_mode: dual
  engine_metrics: true
  cache_bonus_ms: 200

admission:
  mode: empirical
  slo_ms: 30000
  percentile: 95

server:
  host: 127.0.0.1
  port: 8085
  timeout: 300
  sse_keepalive_s: 15

security:
  protect_debug: true
  data_plane_auth: false
```

Validate it before starting:

```bash
dio check-config /etc/dio/dio.yaml
```

### 2. Protect `/debug/*` with `DIO_API_KEY`

Generate a random secret and pass it through the environment (never commit it):

```bash
export DIO_API_KEY="$(openssl rand -hex 32)"
```

All `/debug/*` routes then require `Authorization: Bearer $DIO_API_KEY` or
`X-DIO-API-Key: $DIO_API_KEY`.

### 3. Running as a `systemd` service

```ini
[Unit]
Description=DIO LLM Gateway
After=network.target

[Service]
Type=simple
User=dio
EnvironmentFile=/etc/dio/dio.env
ExecStart=/opt/dio/.venv/bin/dio serve -c /etc/dio/dio.yaml
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Put `DIO_API_KEY=...` inside `/etc/dio/dio.env` with `chmod 600`. If you prefer
Docker Compose, start from `dio-serve/docker-compose.yml`, mount your production
`dio.yaml` at `/app/dio.yaml:ro`, bind port `127.0.0.1:8085:8085`, and pass
`DIO_API_KEY` via your `.env` file or secret manager.

### 4. Reverse proxy with TLS (Caddy)

```caddyfile
llm.example.com {
    @debug path /debug /debug/*
    respond @debug 403

    reverse_proxy 127.0.0.1:8085 {
        flush_interval -1
    }
}
```

`flush_interval -1` ensures SSE streaming chunks and `: keep-alive` frames are
forwarded immediately without proxy buffering.

### 5. Logs and telemetry wiring

- Liveness/readiness: scrape `GET /healthz` (returns `"status": "degraded"` when any backend is unhealthy).
- Metrics & routing diagnostics: scrape `GET /debug/metrics` and `GET /debug/admission` from an internal host using `Authorization: Bearer $DIO_API_KEY`.
- Service logs: `journalctl -u dio -f` (or `docker compose logs -f dio`). DIO logs to stderr and leaves stdout clean.

### What DIO does *not* do

DIO is a lightweight scheduling and routing control plane, not a full API gateway.
It does **not** perform TLS termination, user/tenant authentication for `/v1/*`
or `/api/*` by default (beyond optional single-shared-key `data_plane_auth`),
per-tenant rate limiting, or billing/quota enforcement. Always place DIO behind
an authenticating reverse proxy or API gateway on any shared or public network.

---

## Production checklist

- [ ] Real engines listening; smoke `curl http://engine:8000/v1/models`  
- [ ] `dio serve -b ...` with **no** mocks  
- [ ] `admission_off=False` and realistic `slo_ms`  
- [ ] Put DIO behind your auth gateway (DIO does not replace IAM)  
- [ ] Restrict `/debug/*` to private network  
- [ ] Multiple DIO replicas OK (independent learners) or one DIO per model pool  
- [ ] Optional: NVML sidecar to update free VRAM via `POST /debug/chaos/vram` or custom telemetry  

---

## Load path (production)

```text
App QPS
  → DIO (CPU, µs–ms)
  → chosen engine (GPU, 10ms–10s)
  → feedback into NLMS
```

Bottleneck remains **GPU decode**, not DIO.
