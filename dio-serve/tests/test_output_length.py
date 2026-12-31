"""Routing on the completion length engines report, not on the max_tokens cap."""
import httpx
import pytest

from dio.backends import Backend
from dio.gateway import DIOGateway
from dio.lengths import OutputLengthModel


def test_predicts_nothing_until_enough_samples_then_tracks_the_mean():
    m = OutputLengthModel(min_samples=5)
    for _ in range(4):
        m.update("m", 100)
    assert m.predict("m", 1000) is None
    m.update("m", 100)
    assert m.predict("m", 1000) == 100
    assert m.predict("m", 40) == 40           # never above the request's own cap
    assert m.predict("other", 1000) is None


def test_deviation_makes_the_prediction_a_little_pessimistic_and_adapts():
    m = OutputLengthModel(min_samples=3)
    for x in (50, 150, 50, 150, 50, 150):
        m.update("m", x)
    assert 100 < m.predict("m", 1000) < 200
    for _ in range(60):
        m.update("m", 400)
    assert m.predict("m", 1000) >= 380


def test_ignores_bad_samples_and_bounds_memory():
    m = OutputLengthModel(max_models=3)
    m.update("a", 0)
    m.update("a", -5)
    assert m.snapshot() == {}
    for i in range(6):
        m.update(f"m{i}", 10)
    assert len(m.snapshot()) == 3


def _gateway(learn):
    body = {"id": "x", "object": "chat.completion", "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 20, "total_tokens": 24}}
    gw = DIOGateway(backends=[Backend(id="a", base_url="http://a.test", tier="small")], admission_off=True,
                    learn_output_length=learn)
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body)))
    return gw, httpx.AsyncClient(transport=httpx.ASGITransport(app=gw.app), base_url="http://t", timeout=10)


@pytest.mark.asyncio
async def test_feature_uses_learned_length_only_when_enabled():
    req = {"model": "m", "max_tokens": 2000, "messages": [{"role": "user", "content": "hello there"}]}
    for learn in (True, False):
        gw, client = _gateway(learn)
        for _ in range(6):
            assert (await client.post("/v1/chat/completions", json=req)).status_code == 200
        feature = gw._feature_tokens("hello there", req)
        if learn:
            assert feature < 100                      # about 3 prompt tokens + 20 expected
            lengths = (await client.get("/debug/lengths")).json()
            assert lengths["enabled"] and lengths["models"]["m"]["samples"] == 6
        else:
            assert feature >= 2000                    # the cap, as before
