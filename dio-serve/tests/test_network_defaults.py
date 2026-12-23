"""What DIO exposes when nobody configures anything."""

from __future__ import annotations

import httpx
import pytest

from dio.backends import Backend
from dio.config import DIOConfig
from dio.gateway import DIOGateway


def test_listens_on_this_machine_only_by_default(monkeypatch):
    monkeypatch.delenv("DIO_HOST", raising=False)
    assert DIOConfig().host == "127.0.0.1"
    monkeypatch.setenv("DIO_HOST", "0.0.0.0")
    assert DIOConfig().host == "0.0.0.0"


async def _allowed_origin(origin: str, **options):
    gw = DIOGateway(backends=[Backend(id="b0", base_url="http://127.0.0.1:19011")], **options)
    transport = httpx.ASGITransport(app=gw.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.options(
            "/v1/chat/completions",
            headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
        )
    return r.headers.get("access-control-allow-origin")


@pytest.mark.asyncio
async def test_other_websites_cannot_call_dio_from_a_browser():
    assert await _allowed_origin("https://evil.example") is None
    assert await _allowed_origin("http://localhost.evil.example") is None


@pytest.mark.asyncio
async def test_local_pages_and_listed_origins_can():
    for origin in ("http://localhost:3000", "http://127.0.0.1:8085", "http://[::1]:5173"):
        assert await _allowed_origin(origin) == origin
    listed = "https://chat.example.com"
    assert await _allowed_origin(listed, cors_origins=[listed]) == listed
