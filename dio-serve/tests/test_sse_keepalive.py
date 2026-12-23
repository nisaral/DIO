"""Tests for SSE keep-alive frames during slow time-to-first-token (issue #24)."""

import asyncio
import json

import httpx
import pytest
import uvicorn
from fastapi import Body, FastAPI
from fastapi.responses import StreamingResponse

from dio.backends import Backend
from dio.gateway import DIOGateway


class _SlowStreamServer:
    """Minimal SSE server that delays before the first byte, then sends exact chunks."""

    def __init__(self, port: int, ttft_s: float = 0.28, inter_chunk_s: float = 0.12) -> None:
        self.host = "127.0.0.1"
        self.port = port
        self.ttft_s = ttft_s
        self.inter_chunk_s = inter_chunk_s
        self._server = None
        self._task = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _app(self) -> FastAPI:
        app = FastAPI()

        @app.get("/health")
        async def health():
            return {"status": "ok"}

        @app.post("/v1/chat/completions")
        async def chat(body: dict = Body(...)):
            async def gen():
                await asyncio.sleep(self.ttft_s)
                c1 = {
                    "id": "chatcmpl-slow-1",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "slow-model",
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(c1)}\n\n"
                await asyncio.sleep(self.inter_chunk_s)
                c2 = {
                    "id": "chatcmpl-slow-1",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "slow-model",
                    "choices": [{"index": 0, "delta": {"content": " there"}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(c2)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(gen(), media_type="text/event-stream")

        return app

    async def start(self) -> None:
        cfg = uvicorn.Config(self._app(), host=self.host, port=self.port, log_level="warning")
        self._server = uvicorn.Server(cfg)
        self._task = asyncio.create_task(self._server.serve())
        for _ in range(50):
            try:
                async with httpx.AsyncClient() as c:
                    r = await c.get(f"{self.base_url}/health", timeout=0.5)
                    if r.status_code == 200:
                        return
            except Exception:
                await asyncio.sleep(0.05)

    async def stop(self) -> None:
        if self._server:
            self._server.should_exit = True
        if self._task:
            try:
                await asyncio.wait_for(self._task, timeout=5.0)
            except Exception:
                pass


@pytest.mark.asyncio
async def test_sse_keepalive_before_first_token_only():
    srv = _SlowStreamServer(port=19881, ttft_s=0.28, inter_chunk_s=0.14)
    await srv.start()
    try:
        gw = DIOGateway(
            backends=[Backend(id="slow0", base_url=srv.base_url, tier="small")],
            admission_off=True,
            sse_keepalive_s=0.06,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gw.app), base_url="http://test", timeout=10.0
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slow-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
            )
            assert resp.status_code == 200
            raw = resp.text
            first_data_idx = raw.index("data:")
            prefix = raw[:first_data_idx]
            suffix = raw[first_data_idx:]
            assert prefix.count(": keep-alive\n\n") >= 2
            assert ": keep-alive" not in suffix
            assert suffix.endswith("data: [DONE]\n\n")
            assert '"content": "hi"' in suffix
            assert '"content": " there"' in suffix
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_sse_keepalive_disabled_when_zero():
    srv = _SlowStreamServer(port=19882, ttft_s=0.18, inter_chunk_s=0.02)
    await srv.start()
    try:
        gw = DIOGateway(
            backends=[Backend(id="slow0", base_url=srv.base_url, tier="small")],
            admission_off=True,
            sse_keepalive_s=0.0,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gw.app), base_url="http://test", timeout=10.0
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slow-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
            )
            assert resp.status_code == 200
            assert ": keep-alive" not in resp.text
            assert resp.text.startswith("data:")
            assert "data: [DONE]\n\n" in resp.text
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_ollama_ndjson_stream_emits_no_sse_keepalive():
    srv = _SlowStreamServer(port=19883, ttft_s=0.18, inter_chunk_s=0.02)
    await srv.start()
    try:
        gw = DIOGateway(
            backends=[Backend(id="slow0", base_url=srv.base_url, tier="small")],
            admission_off=True,
            sse_keepalive_s=0.05,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gw.app), base_url="http://test", timeout=10.0
        ) as client:
            resp = await client.post(
                "/api/chat",
                json={
                    "model": "slow-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
            )
            assert resp.status_code == 200
            assert ": keep-alive" not in resp.text
            lines = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
            assert lines and lines[-1]["done"] is True
    finally:
        await srv.stop()
