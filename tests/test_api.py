import asyncio
import dataclasses
import json
import time

import httpx
import jinja2
import pytest

from server import api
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


def make_app(**engine_kwargs):
    return create_app(Config(engine="mock"), MockEngine(**engine_kwargs))


def client_for(app, raise_app_exceptions: bool = True) -> httpx.AsyncClient:
    """With raise_app_exceptions off, an unhandled error is the 500 response a real server sends."""
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


def make_client(**engine_kwargs) -> httpx.AsyncClient:
    return client_for(make_app(**engine_kwargs))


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
        ({"messages": MESSAGES, "stream_options": {"include_usage": True}}, "stream_options"),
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
        "running",
        "max_seqs",
        "batch_occupancy",
        "waiting",
        "rejected",
        "kv",
        "kv_usage",
        "cache_hit_rate",
        "server",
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


def parse_sse(resp) -> list[dict]:
    """Chunks of a complete SSE body, checking framing and the [DONE] terminator."""
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = resp.text.split("\n\n")
    assert events[-1] == ""
    assert all(e.startswith("data: ") for e in events[:-1])
    assert events[-2] == "data: [DONE]"
    return [json.loads(e[len("data: "):]) for e in events[:-2]]


def streamed_text(chunks) -> str:
    return "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])


async def test_stream_chunk_sequence(client):
    chunks = parse_sse(await chat(client, stream=True))
    assert len({c["id"] for c in chunks}) == 1
    assert chunks[0]["id"].startswith("chatcmpl-")
    for c in chunks:
        assert set(c) == {"id", "object", "created", "model", "choices"}
        assert c["object"] == "chat.completion.chunk"
        assert c["model"] == "mock"
        assert len(c["choices"]) == 1 and c["choices"][0]["index"] == 0

    first, *content, last = [c["choices"][0] for c in chunks]
    assert first == {"index": 0, "delta": {"role": "assistant", "content": ""}, "logprobs": None, "finish_reason": None}
    assert [c["delta"] for c in content] == [{"content": "w0"}] + [{"content": f" w{i}"} for i in range(1, 8)]
    assert all(c["finish_reason"] is None for c in content)
    assert last == {"index": 0, "delta": {}, "logprobs": None, "finish_reason": "stop"}


async def test_stream_include_usage(client):
    chunks = parse_sse(await chat(client, stream=True, stream_options={"include_usage": True}))
    assert all("usage" in c for c in chunks)
    assert all(c["usage"] is None for c in chunks[:-1])
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"] == {
        "prompt_tokens": PROMPT_TOKENS,
        "completion_tokens": 8,
        "total_tokens": PROMPT_TOKENS + 8,
    }
    assert streamed_text(chunks) == "w0 w1 w2 w3 w4 w5 w6 w7"


async def test_stream_without_include_usage_has_no_usage_chunk(client):
    chunks = parse_sse(await chat(client, stream=True, stream_options={"include_usage": False}))
    assert all("usage" not in c and c["choices"] for c in chunks)


async def test_stream_stop_sequence_never_leaks(client):
    chunks = parse_sse(await chat(client, stream=True, stop="w2 w3"))
    assert streamed_text(chunks) == "w0 w1 "
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


async def test_stream_finish_reason_length(client):
    chunks = parse_sse(await chat(client, stream=True, max_tokens=3))
    assert streamed_text(chunks) == "w0 w1 w2"
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"


async def test_stream_context_overflow_is_plain_400():
    async with make_client(n_ctx=32) as client:
        resp = await chat(client, stream=True, max_tokens=64)
        assert_error(resp, param="messages", code="context_length_exceeded")


async def stream_until_disconnect(
    app, body: dict, disconnect_after_chunks: int | None = None, disconnect_after_s: float | None = None
) -> bytes:
    """Drive the app the way an ASGI server would for a client that goes away
    after receiving N body chunks, or after a delay. Returns what the client got."""
    payload = json.dumps(body).encode()
    request_delivered = False
    disconnected = asyncio.Event()
    received = []

    async def receive():
        nonlocal request_delivered
        if not request_delivered:
            request_delivered = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if disconnected.is_set():
            return
        if message["type"] == "http.response.body" and message.get("body"):
            received.append(message["body"])
            if len(received) == disconnect_after_chunks:
                disconnected.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(payload)).encode())],
        "client": ("127.0.0.1", 50000),
        "server": ("test", 80),
    }
    if disconnect_after_s is not None:
        asyncio.get_running_loop().call_later(disconnect_after_s, disconnected.set)
    await app(scope, receive, send)
    return b"".join(received)


async def test_disconnect_mid_stream_cancels_generation_and_frees_engine():
    app = make_app(reply_tokens=300, token_delay_s=0.01)  # 3 s if it ran to completion
    started = time.monotonic()
    got = await stream_until_disconnect(app, {"messages": MESSAGES, "stream": True}, disconnect_after_chunks=4)
    assert b"[DONE]" not in got

    async with client_for(app) as client:
        resp = await chat(client, max_tokens=2)  # needs the engine
        assert resp.json()["choices"][0]["message"]["content"] == "w0 w1"
        metrics = (await client.get("/metrics")).json()
    assert time.monotonic() - started < 1.0
    assert metrics["requests_cancelled"] == 1
    assert metrics["requests_active"] == 0
    assert metrics["queue_depth"] == 0
    assert metrics["tokens_generated_total"] < 30


async def test_disconnect_while_queued_never_reaches_engine():
    app = make_app(reply_tokens=30, token_delay_s=0.01)
    async with client_for(app) as client:
        running = asyncio.create_task(chat(client))
        await asyncio.sleep(0.05)
        # The role chunk is sent while still queued; the client leaves right after it.
        got = await stream_until_disconnect(app, {"messages": MESSAGES, "stream": True}, disconnect_after_chunks=1)
        assert got.count(b"data: ") == 1

        metrics = (await client.get("/metrics")).json()
        assert metrics["requests_cancelled"] == 1
        assert metrics["requests_active"] == 1
        assert metrics["queue_depth"] == 0

        body = (await running).json()
        assert body["usage"]["completion_tokens"] == 30
        metrics = (await client.get("/metrics")).json()
        assert metrics["tokens_generated_total"] == 30
        assert metrics["requests_active"] == 0


async def test_disconnect_mid_generation_cancels_non_streaming_and_frees_engine():
    app = make_app(reply_tokens=300, token_delay_s=0.01)  # 3 s if it ran to completion
    started = time.monotonic()
    got = await stream_until_disconnect(app, {"messages": MESSAGES}, disconnect_after_s=0.1)
    assert got == b""

    async with client_for(app) as client:
        resp = await chat(client, max_tokens=2)  # needs the engine
        assert resp.json()["choices"][0]["message"]["content"] == "w0 w1"
        metrics = (await client.get("/metrics")).json()
    assert time.monotonic() - started < 1.0
    assert metrics["requests_cancelled"] == 1
    assert metrics["requests_active"] == 0
    assert metrics["queue_depth"] == 0
    assert 2 < metrics["tokens_generated_total"] < 30  # it was generating when cancelled


async def test_disconnect_while_queued_non_streaming_never_reaches_engine():
    app = make_app(reply_tokens=30, token_delay_s=0.01)
    async with client_for(app) as client:
        running = asyncio.create_task(chat(client))
        await asyncio.sleep(0.05)
        got = await stream_until_disconnect(app, {"messages": MESSAGES}, disconnect_after_s=0.05)
        assert got == b""

        metrics = (await client.get("/metrics")).json()
        assert metrics["requests_cancelled"] == 1
        assert metrics["requests_active"] == 1
        assert metrics["queue_depth"] == 0

        body = (await running).json()
        assert body["usage"]["completion_tokens"] == 30
        metrics = (await client.get("/metrics")).json()
        assert metrics["tokens_generated_total"] == 30
        assert metrics["requests_active"] == 0


@pytest.mark.parametrize("stream", [False, True])
async def test_engine_lock_is_released_when_generation_cannot_start(monkeypatch, stream):
    """Generation() raising after the lock is taken (the executor refusing work
    at shutdown) must not leave the lock held for every later request."""
    real = api.Generation
    calls = 0

    def refuses_once(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("cannot schedule new futures after shutdown")
        return real(*args, **kwargs)

    monkeypatch.setattr(api, "Generation", refuses_once)
    async with client_for(make_app(reply_tokens=3), raise_app_exceptions=False) as client:
        first = await chat(client, stream=stream)
        assert first.status_code == (200 if stream else 500)
        assert "Internal server error" in first.text

        second = await asyncio.wait_for(chat(client, stream=stream), timeout=2)
        if stream:
            assert streamed_text(parse_sse(second)) == "w0 w1 w2"
        else:
            assert second.json()["choices"][0]["message"]["content"] == "w0 w1 w2"
        metrics = (await client.get("/metrics")).json()
        assert (metrics["requests_active"], metrics["queue_depth"]) == (0, 0)


class RejectingEngine(MockEngine):
    """An engine whose chat template refuses the messages."""

    def __init__(self, exc: Exception) -> None:
        super().__init__()
        self._exc = exc

    def count_tokens(self, messages):
        raise self._exc


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "exc",
    [
        ValueError("Conversation roles must alternate user/assistant/user/assistant/..."),
        jinja2.TemplateError("template failed"),
        jinja2.UndefinedError("'tools' is undefined"),
    ],
    ids=["raise_exception", "TemplateError", "UndefinedError"],
)
async def test_chat_template_rejection_is_400(exc, stream):
    app = create_app(Config(engine="mock"), RejectingEngine(exc))
    async with client_for(app, raise_app_exceptions=False) as client:
        resp = await chat(client, stream=stream)
    assert_error(resp, param="messages")
    assert str(exc) in resp.json()["error"]["message"]


async def test_real_chat_template_rejection_is_400():
    """The exception llama-cpp-python's formatter raises for a template's raise_exception()."""
    chat_format = pytest.importorskip("llama_cpp.llama_chat_format")
    formatter = chat_format.Jinja2ChatFormatter(
        template="{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}x",
        eos_token="",
        bos_token="",
    )

    class TemplateEngine(MockEngine):
        def count_tokens(self, messages):
            formatter(messages=messages)
            return super().count_tokens(messages)

    async with client_for(create_app(Config(engine="mock"), TemplateEngine())) as client:
        resp = await chat(client)  # MESSAGES opens with a system message
        assert_error(resp, param="messages")
        assert "System role not supported" in resp.json()["error"]["message"]

        ok = await client.post("/v1/chat/completions", json={"messages": MESSAGES[1:]})
        assert ok.status_code == 200


async def test_other_engine_errors_in_count_tokens_stay_500():
    app = create_app(Config(engine="mock"), RejectingEngine(RuntimeError("model is gone")))
    async with client_for(app, raise_app_exceptions=False) as client:
        resp = await chat(client)
    assert resp.status_code == 500
    assert resp.json()["error"]["type"] == "server_error"


class FailingEngine(MockEngine):
    """Raises after `fail_after` tokens in each of its first `failures` generations."""

    def __init__(self, fail_after: int = 3, failures: int = 1, **kwargs) -> None:
        super().__init__(**kwargs)
        self.fail_after = fail_after
        self.failures = failures
        self.started = 0

    def _pieces(self):
        failing = self.started < self.failures
        self.started += 1
        for i, piece in enumerate(super()._pieces()):
            if failing and i == self.fail_after:
                raise RuntimeError("Metal command buffer failed")
            yield piece


async def assert_engine_serves_again(client, expected_text="w0 w1 w2 w3 w4 w5 w6 w7"):
    """The engine lock was released: a request that needs the engine completes."""
    resp = await asyncio.wait_for(chat(client), timeout=2)
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == expected_text
    metrics = (await client.get("/metrics")).json()
    assert (metrics["requests_active"], metrics["queue_depth"], metrics["requests_cancelled"]) == (0, 0, 0)


async def test_engine_failing_mid_generation_is_500_and_releases_the_lock():
    app = create_app(Config(engine="mock"), FailingEngine(reply_tokens=8))
    async with client_for(app, raise_app_exceptions=False) as client:
        resp = await chat(client)
        assert resp.status_code == 500
        assert resp.json() == {
            "error": {"message": "Internal server error.", "type": "server_error", "param": None, "code": None}
        }
        await assert_engine_serves_again(client)


async def test_engine_failing_mid_stream_ends_with_an_error_chunk_and_releases_the_lock():
    app = create_app(Config(engine="mock"), FailingEngine(reply_tokens=8))
    async with client_for(app, raise_app_exceptions=False) as client:
        resp = await chat(client, stream=True)
        assert resp.status_code == 200  # the status line was sent before the engine failed
        events = resp.text.split("\n\n")
        assert events[-1] == "" and all(e.startswith("data: ") for e in events[:-1])
        chunks = [json.loads(e[len("data: "):]) for e in events[:-1]]

        assert chunks[-1] == {
            "error": {"message": "Internal server error.", "type": "server_error", "param": None, "code": None}
        }
        assert streamed_text(chunks[:-1]) == "w0 w1 w2"
        assert all(c["choices"][0]["finish_reason"] is None for c in chunks[:-1])
        await assert_engine_serves_again(client)


async def test_engine_failing_every_time_does_not_wedge_the_queue():
    app = create_app(Config(engine="mock"), FailingEngine(reply_tokens=8, failures=3))
    async with client_for(app, raise_app_exceptions=False) as client:
        responses = await asyncio.wait_for(
            asyncio.gather(chat(client), chat(client, stream=True), chat(client)), timeout=5
        )
        assert [r.status_code for r in responses] == [500, 200, 500]
        await assert_engine_serves_again(client)


async def test_metrics_say_which_code_and_config_are_serving():
    config = Config(engine="mock", n_ctx=1234, max_seqs=3, scheduler="continuous")
    async with client_for(create_app(config, MockEngine())) as client:
        server = (await client.get("/metrics")).json()["server"]
    assert set(server) == {"commit", "dirty", "config"}
    assert isinstance(server["commit"], str) and server["commit"]
    assert isinstance(server["dirty"], bool)
    assert server["config"] == dataclasses.asdict(config)
    assert (server["config"]["n_ctx"], server["config"]["max_seqs"]) == (1234, 3)
    assert (server["config"]["scheduler"], server["config"]["flash_attn"]) == ("continuous", True)


async def test_metrics_config_follows_new_config_fields():
    @dataclasses.dataclass(frozen=True)
    class LaterConfig(Config):
        prefix_cache_mb: int = 512

    async with client_for(create_app(LaterConfig(engine="mock"), MockEngine())) as client:
        server = (await client.get("/metrics")).json()["server"]
    assert server["config"]["prefix_cache_mb"] == 512


TOOL = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}


@pytest.mark.parametrize(
    "extra, param",
    [
        ({"tools": [TOOL]}, "tools"),
        ({"response_format": {"type": "json_object"}}, "response_format"),
        ({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {}}}}, "response_format"),
        ({"logit_bias": {"50256": -100}}, "logit_bias"),
        ({"frequency_penalty": 0.5}, "frequency_penalty"),
        ({"frequency_penalty": -0.5}, "frequency_penalty"),
        ({"presence_penalty": 1}, "presence_penalty"),
        ({"presence_penalty": -2}, "presence_penalty"),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
async def test_parameters_that_would_change_the_output_are_rejected(client, extra, param, stream):
    resp = await chat(client, stream=stream, **extra)
    assert_error(resp, param=param, code="unsupported_parameter")
    assert param in resp.json()["error"]["message"]

    metrics = (await client.get("/metrics")).json()
    assert (metrics["requests_total"], metrics["tokens_generated_total"]) == (0, 0)


@pytest.mark.parametrize(
    "extra",
    [
        {"tools": None},
        {"tools": []},
        {"response_format": None},
        {"response_format": {"type": "text"}},
        {"logit_bias": None},
        {"logit_bias": {}},
        {"frequency_penalty": None},
        {"frequency_penalty": 0},
        {"frequency_penalty": 0.0},
        {"presence_penalty": None},
        {"presence_penalty": 0},
        {"presence_penalty": 0.0},
        {"tools": None, "response_format": {"type": "text"}, "logit_bias": {}, "frequency_penalty": 0, "presence_penalty": 0},
    ],
)
async def test_those_parameters_at_their_defaults_are_accepted(client, extra):
    resp = await chat(client, **extra)
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "w0 w1 w2 w3 w4 w5 w6 w7"


@pytest.mark.parametrize(
    "extra, param",
    [
        ({"frequency_penalty": "lots"}, "frequency_penalty"),
        ({"tools": "lookup"}, "tools"),
        ({"logit_bias": [1, 2]}, "logit_bias"),
    ],
)
async def test_unsupported_parameters_of_the_wrong_type_are_still_400(client, extra, param):
    resp = await chat(client, **extra)
    assert resp.status_code == 400
    assert resp.json()["error"]["param"] == param
