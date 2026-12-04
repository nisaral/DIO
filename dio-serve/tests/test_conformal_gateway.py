"""Conformal admission through the real gateway (JSON, SSE, early client exit)."""

import asyncio

import httpx
import pytest

from dio.backends import Backend, MockBackendServer
from dio.gateway import DIOGateway
from tests.test_gateway_contract import _ScriptedEngine

PORT_JSON = 19961
PORT_REJECT = 19962
PORT_SSE = 19963


def _client(gw: DIOGateway) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=gw.app), base_url="http://test")


def _body(stream: bool = False) -> dict:
    return {
        "model": "mock-model",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": stream,
    }


@pytest.mark.asyncio
async def test_json_completions_update_the_gate_exactly_once_each():
    srv = MockBackendServer(port=PORT_JSON, latency_mult=0.01, decode_ms_per_token=0.01, name="g")
    await srv.start()
    try:
        gw = DIOGateway(
            backends=[Backend(id="b0", base_url=srv.base_url, tier="small", model="mock-model")],
            admission_mode="conformal",
            slo_ms=60000.0,
        )
        async with _client(gw) as client:
            for _ in range(6):
                r = await client.post("/v1/chat/completions", json=_body())
                assert r.status_code == 200
    finally:
        await srv.stop()
    m = gw.scheduler.metrics()
    assert m["admission"]["conformal_updates"] == 6
    assert m["conformal"]["b0"]["updates"] == 6
    assert not gw.scheduler.conformal["b0"].pending  # every record matched and removed


@pytest.mark.asyncio
async def test_closed_gate_returns_503_with_retry_after_and_probes_through():
    srv = MockBackendServer(port=PORT_REJECT, latency_mult=0.01, decode_ms_per_token=0.01, name="g")
    await srv.start()
    try:
        gw = DIOGateway(
            backends=[Backend(id="b0", base_url=srv.base_url, tier="small", model="mock-model")],
            admission_mode="conformal",
            slo_ms=1.0,  # far below any prediction: the gate is closed from the start
            conformal_probe_every=4,
        )
        statuses = []
        async with _client(gw) as client:
            for _ in range(9):
                r = await client.post("/v1/chat/completions", json=_body())
                statuses.append(r.status_code)
                if r.status_code == 503:
                    assert "retry-after" in {k.lower() for k in r.headers}
    finally:
        await srv.stop()
    assert statuses.count(503) >= 5
    assert statuses.count(200) == gw.scheduler.admission.conformal_probes >= 2
    # Probes calibrate but are not counted as guarantee-bearing updates.
    assert gw.scheduler.admission.conformal_updates == 0


@pytest.mark.asyncio
async def test_streaming_completion_and_client_hangup_both_clear_the_record():
    eng = _ScriptedEngine(PORT_SSE)
    await eng.start()
    try:
        gw = DIOGateway(
            backends=[Backend(id="b0", base_url=eng.base_url, tier="small", model="mock-model")],
            admission_mode="conformal",
            slo_ms=60000.0,
        )
        async with _client(gw) as client:
            async with client.stream("POST", "/v1/chat/completions", json=_body(True)) as resp:
                assert resp.status_code == 200
                async for _ in resp.aiter_lines():
                    pass
            await asyncio.sleep(0.05)
        assert gw.scheduler.admission.conformal_updates == 1
        assert not gw.scheduler.conformal["b0"].pending

        # A release (client gone / backend error) drops the record without an update.
        wid, dec = gw.scheduler.pick("x", tokens=10)
        assert len(gw.scheduler.conformal[wid].pending) == 1
        gw.scheduler.release(wid, dec)
        assert not gw.scheduler.conformal[wid].pending
        assert gw.scheduler.admission.conformal_updates == 1
    finally:
        await eng.stop()
