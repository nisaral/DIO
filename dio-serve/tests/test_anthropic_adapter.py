"""Tests for Anthropic Messages API adapter (issue #15)."""

import asyncio

import httpx
import pytest
import uvicorn
from fastapi import Body, FastAPI, Request

from dio.backends import (
    Backend,
    anthropic_to_openai_chat,
    openai_chat_to_anthropic,
)
from dio.gateway import DIOGateway


def test_openai_chat_to_anthropic_translation():
    payload = openai_chat_to_anthropic(
        {
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "user", "content": "Bye"},
            ],
            "max_tokens": 128,
            "temperature": 0.2,
            "top_p": 0.9,
            "stop": "DONE",
        }
    )
    assert payload["system"] == "Be concise."
    assert payload["messages"] == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Bye"},
    ]
    assert payload["max_tokens"] == 128
    assert payload["temperature"] == 0.2
    assert payload["top_p"] == 0.9
    assert payload["stop_sequences"] == ["DONE"]


def test_anthropic_to_openai_chat_translation():
    raw = {
        "id": "msg_123",
        "model": "claude-3-5-sonnet-20241022",
        "content": [
            {"type": "text", "text": "Hello "},
            {"type": "text", "text": "world."},
        ],
        "stop_reason": "max_tokens",
        "usage": {"input_tokens": 12, "output_tokens": 5},
    }
    resp = anthropic_to_openai_chat(raw, model="fallback-model")
    assert resp["id"] == "msg_123"
    assert resp["object"] == "chat.completion"
    assert resp["model"] == "claude-3-5-sonnet-20241022"
    assert resp["choices"][0]["message"] == {"role": "assistant", "content": "Hello world."}
    assert resp["choices"][0]["finish_reason"] == "length"
    assert resp["usage"] == {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}


def test_backend_anthropic_url_and_auth_headers():
    b = Backend(
        id="claude0",
        base_url="https://api.anthropic.com",
        api_style="anthropic",
        api_key="test-key",
    )
    assert b.chat_url() == "https://api.anthropic.com/v1/messages"
    assert b.auth_headers() == {
        "anthropic-version": "2023-06-01",
        "x-api-key": "test-key",
    }


class _FakeAnthropicServer:
    def __init__(self, port: int) -> None:
        self.host = "127.0.0.1"
        self.port = port
        self.seen_headers = {}
        self.seen_body = {}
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

        @app.post("/v1/messages")
        async def messages(request: Request, body: dict = Body(...)):
            self.seen_headers = dict(request.headers)
            self.seen_body = body
            return {
                "id": "msg_fake_1",
                "type": "message",
                "role": "assistant",
                "model": body.get("model", "claude-3-5-sonnet-20241022"),
                "content": [{"type": "text", "text": "Reply from Anthropic"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 14, "output_tokens": 7},
            }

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
async def test_gateway_anthropic_chat_and_stream_rejection():
    srv = _FakeAnthropicServer(port=19884)
    await srv.start()
    try:
        gw = DIOGateway(
            backends=[
                Backend(
                    id="claude0",
                    base_url=srv.base_url,
                    api_style="anthropic",
                    api_key="sk-test-anthropic",
                    model="claude-3-5-sonnet-20241022",
                )
            ],
            admission_off=True,
            engine_metrics=False,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gw.app), base_url="http://test", timeout=10.0
        ) as client:
            # Non-streaming chat succeeds and normalizes usage -> reported_tokens
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "claude-3-5-sonnet-20241022",
                    "messages": [
                        {"role": "system", "content": "System note"},
                        {"role": "user", "content": "Hello"},
                    ],
                    "max_tokens": 64,
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["choices"][0]["message"]["content"] == "Reply from Anthropic"
            assert data["usage"]["total_tokens"] == 21
            assert data["dio"]["reported_tokens"] == 21
            assert srv.seen_headers.get("x-api-key") == "sk-test-anthropic"
            assert srv.seen_headers.get("anthropic-version") == "2023-06-01"
            assert srv.seen_body.get("system") == "System note"

            # Streaming is explicitly rejected with 400 and releases pending slot
            s_resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "claude-3-5-sonnet-20241022",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "stream": True,
                },
            )
            assert s_resp.status_code == 400
            assert s_resp.json()["error"]["code"] == "unsupported_stream_adapter"
            assert gw.scheduler.metrics()["workers"]["claude0"]["pending"] == 0
    finally:
        await srv.stop()
