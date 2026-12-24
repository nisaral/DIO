"""Finding local engines, and reporting when one goes away."""

from __future__ import annotations

import logging

import httpx
import pytest

from dio.backends import Backend
from dio.config_file import detect_local_backends
from dio.gateway import DIOGateway


@pytest.mark.asyncio
async def test_detects_lm_studio_and_ignores_unrelated_web_servers(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 1234:
            return httpx.Response(200, json={"data": [{"id": "qwen"}]})
        if request.url.port == 8000:  # some other app answering on a popular port
            return httpx.Response(200, json={"hello": "world"})
        if request.url.port == 8080:
            return httpx.Response(200, text="<html></html>")
        raise httpx.ConnectError("refused", request=request)

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    found = await detect_local_backends()
    assert [(f["id"], f["models"]) for f in found] == [("lmstudio-local", ["qwen"])]


@pytest.mark.asyncio
async def test_health_is_logged_on_change_only(caplog, monkeypatch):
    gw = DIOGateway(backends=[Backend(id="b0", base_url="http://127.0.0.1:19012")])
    answers = iter([False, False, False, True, True])

    async def probe(client, backend_id):
        return next(answers)

    monkeypatch.setattr(gw.pool, "probe_health", probe)
    # Listen on the gateway's own logger instead of caplog on the root logger. The CLI tests
    # configure the "dio" logger (handlers, propagate=False), which changes what reaches root.
    messages: list[str] = []

    class Collect(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    collector = Collect()
    gateway_log = logging.getLogger("dio.gateway")
    gateway_log.addHandler(collector)
    try:
        with caplog.at_level(logging.INFO, logger="dio.gateway"):
            for _ in range(5):
                await gw._probe_backends(None)
    finally:
        gateway_log.removeHandler(collector)
    assert [m.split(":")[0] for m in messages] == ["Backend unhealthy", "Backend healthy again"]
    assert gw.scheduler.workers_health() == {"b0": True}
