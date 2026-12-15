import asyncio

import httpx
import pytest

from server.api import create_app
from server.config import Config
from server.engine import MockEngine

pytestmark = pytest.mark.anyio

MESSAGES = [
    {"role": "system", "content": "You are terse."},
    {"role": "user", "content": "Say something short please."},
]
PROMPT_TOKENS = (1 + 3) + (1 + 4)  # MockEngine: 1 per message + 1 per word


@pytest.fixture
def anyio_backend():
    return "asyncio"


def make_client(**engine_kwargs) -> httpx.AsyncClient:
    engine = MockEngine(**engine_kwargs)
    app = create_app(Config(engine="mock"), engine)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.fixture
async def client():
    async with make_client(reply_tokens=8) as c:
        yield c


async def chat(client, **body):
    return await client.post("/v1/chat/completions", json={"model": "mock", "messages": MESSAGES, **body})


def assert_error(resp, param=None, code=None):
    assert resp.status_code == 400
    error = resp.json()["error"]
    assert set(error) == {"message", "type", "param", "code"}
    assert error["type"] == "invalid_request_error"
    assert error["message"]
    assert error["param"] == param
    assert error["code"] == code


async def test_response_shape(client):
    resp = await chat(client)
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"id", "object", "created", "model", "choices", "usage"}
    assert body["id"].startswith("chatcmpl-")
    assert body["object"] == "chat.completion"
    assert isinstance(body["created"], int)
    assert body["model"] == "mock"
    assert body["choices"] == [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "w0 w1 w2 w3 w4 w5 w6 w7"},
            "logprobs": None,
            "finish_reason": "stop",
        }
    ]


async def test_usage_math(client):
    usage = (await chat(client)).json()["usage"]
    assert usage == {
        "prompt_tokens": PROMPT_TOKENS,
        "completion_tokens": 8,
        "total_tokens": PROMPT_TOKENS + 8,
    }


async def test_content_parts_are_flattened(client):
    messages = [{"role": "user", "content": [{"type": "text", "text": "one two"}, {"type": "text", "text": " three"}]}]
    resp = await client.post("/v1/chat/completions", json={"messages": messages})
    assert resp.json()["usage"]["prompt_tokens"] == 1 + 3


@pytest.mark.parametrize(
    "stop, expected, tokens_sampled",
    [
        (" w5", "w0 w1 w2 w3 w4", 6),
        (["w3"], "w0 w1 w2 ", 4),
        (["zzz", "w6", " w2"], "w0 w1", 3),
        ("w2 w3", "w0 w1 ", 4),  # spans a token boundary
        ("never", "w0 w1 w2 w3 w4 w5 w6 w7", 8),
        (" w7x", "w0 w1 w2 w3 w4 w5 w6 w7", 8),  # held-back partial match is flushed
    ],
)
async def test_stop_sequences(client, stop, expected, tokens_sampled):
    body = (await chat(client, stop=stop)).json()
    assert body["choices"][0]["message"]["content"] == expected
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"]["completion_tokens"] == tokens_sampled


async def test_finish_reason_length(client):
    body = (await chat(client, max_tokens=5)).json()
    assert body["choices"][0]["message"]["content"] == "w0 w1 w2 w3 w4"
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["usage"]["completion_tokens"] == 5


async def test_max_completion_tokens_alias(client):
    body = (await chat(client, max_completion_tokens=2)).json()
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["usage"]["completion_tokens"] == 2


async def test_context_overflow_is_400():
    async with make_client(n_ctx=32) as client:
        assert (await chat(client, max_tokens=32 - PROMPT_TOKENS)).status_code == 200

        resp = await chat(client, max_tokens=32 - PROMPT_TOKENS + 1)
        assert_error(resp, param="messages", code="context_length_exceeded")
        assert "maximum context length is 32 tokens" in resp.json()["error"]["message"]

        long_prompt = [{"role": "user", "content": "word " * 40}]
        resp = await client.post("/v1/chat/completions", json={"messages": long_prompt})
        assert_error(resp, param="messages", code="context_length_exceeded")


@pytest.mark.parametrize(
    "body, param",
    [
        ({}, "messages"),
        ({"messages": []}, "messages"),
        ({"messages": [{"role": "robot", "content": "hi"}]}, "messages.0.role"),
        ({"messages": MESSAGES, "temperature": 3}, "temperature"),
        ({"messages": MESSAGES, "top_p": -0.1}, "top_p"),
        ({"messages": MESSAGES, "max_tokens": 0}, "max_tokens"),
        ({"messages": MESSAGES, "n": 2}, "n"),
        ({"messages": MESSAGES, "stop": ["a", "b", "c", "d", "e"]}, "stop"),
        ({"messages": MESSAGES, "stream": True}, "stream"),
    ],
)
async def test_validation_errors_are_400(client, body, param):
    assert_error(await client.post("/v1/chat/completions", json=body), param=param)


async def test_malformed_json_is_400(client):
    resp = await client.post(
        "/v1/chat/completions", content=b'{"messages": [', headers={"content-type": "application/json"}
    )
    assert_error(resp)


async def test_models_and_healthz(client):
    assert (await client.get("/healthz")).json() == {"status": "ok"}
    models = (await client.get("/v1/models")).json()
    assert models["object"] == "list"
    assert [(m["id"], m["object"]) for m in models["data"]] == [("mock", "model")]


async def test_metrics_after_requests(client):
    await chat(client)
    await chat(client, max_tokens=3)
    metrics = (await client.get("/metrics")).json()
    assert set(metrics) == {
        "uptime_s",
        "engine",
        "model",
        "requests_total",
        "requests_active",
        "requests_cancelled",
        "queue_depth",
        "tokens_generated_total",
        "tok_s_10s",
        "ttft_ms_last",
    }
    assert metrics["engine"] == "mock"
    assert metrics["model"] == "mock"
    assert metrics["requests_total"] == 2
    assert metrics["requests_active"] == 0
    assert metrics["queue_depth"] == 0
    assert metrics["tokens_generated_total"] == 8 + 3
    assert metrics["tok_s_10s"] == pytest.approx(1.1)
    assert metrics["ttft_ms_last"] >= 0


async def test_engine_is_serialized_and_waiters_are_queue_depth():
    async with make_client(reply_tokens=10, token_delay_s=0.02) as client:
        requests = [asyncio.create_task(chat(client)) for _ in range(3)]
        await asyncio.sleep(0.1)
        metrics = (await client.get("/metrics")).json()
        assert metrics["requests_active"] == 3
        assert metrics["queue_depth"] == 2
        responses = await asyncio.gather(*requests)
        assert all(r.status_code == 200 for r in responses)
        metrics = (await client.get("/metrics")).json()
        assert metrics["requests_active"] == 0
        assert metrics["queue_depth"] == 0
