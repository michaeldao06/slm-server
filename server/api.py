"""HTTP layer: OpenAI-compatible chat completions on top of one engine.

With a sequential engine (the Phase 1 baseline, kept on purpose) a single
asyncio.Lock serializes the engine, so requests are served strictly one at a
time in arrival order. With a batched engine every request is handed to the
engine at once and waits in its scheduler's queue for a slot. Either way,
/metrics reports the requests still waiting as queue_depth.

Requests, streaming or not, are cancelled when the client disconnects,
whether they are still queued or already generating.
"""

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from jinja2 import TemplateError

from .config import Config
from .engine import BatchedEngine, EngineBase, Event, Generation, GenParams, GenResult, Message, build_engine
from .json_schema import SchemaError
from .metrics import Metrics, engine_snapshot, server_info
from .scheduler import QueueFull
from .schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    ModelCard,
    ModelList,
    PromptTokensDetails,
    ResponseMessage,
    Usage,
    chunk_body,
    error_body,
)
from .tools import PHI, ReplyPlan, ToolsNotSupported, format_of_model, plan

log = logging.getLogger("slm.api")

DASHBOARD = Path(__file__).resolve().parent.parent / "dashboard" / "index.html"

# What a client refused for a full queue is told to wait, in seconds: about a decode step or two under load.
RETRY_AFTER_S = 1


def sse(body: dict) -> str:
    return f"data: {json.dumps(body, separators=(',', ':'), ensure_ascii=False)}\n\n"


def usage_of(result: GenResult) -> Usage:
    return Usage(
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        total_tokens=result.prompt_tokens + result.completion_tokens,
        prompt_tokens_details=None
        if result.cached_tokens is None
        else PromptTokensDetails(cached_tokens=result.cached_tokens),
    )


async def read_reply(events: AsyncIterator[Event], asked: ReplyPlan) -> AsyncIterator[Event]:
    """The engine's events with the tool calls taken out of the text: ("delta", str), ("call", dict) for each call
    as the response has it, and at the end ("done", (GenResult, finish_reason))."""
    parser = asked.parser()

    def parsed(found) -> Iterator[Event]:
        for kind, payload in found:
            if kind == "text":
                yield "delta", payload
            else:
                name, arguments = payload
                call = {"name": name, "arguments": arguments}
                yield "call", {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function", "function": call}

    async for kind, payload in events:
        if kind != "done":
            for event in parsed(parser.feed(payload)) if parser else [(kind, payload)]:
                yield event
            continue
        reason = payload.finish_reason
        if parser:
            for event in parsed(parser.finish()):
                yield event
            if parser.calls and reason == "stop":
                reason = "tool_calls"
        yield "done", (payload, reason)


async def cancel_on_disconnect(request: Request, task: asyncio.Task) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass
    task.cancel()


class APIError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        type: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
    ) -> None:
        self.status = status
        self.body = error_body(message, type, param, code)


def create_app(config: Config, engine: EngineBase | BatchedEngine | None = None) -> FastAPI:
    engine = engine or build_engine(config)
    batched = isinstance(engine, BatchedEngine)
    metrics = Metrics(engine.name, engine.model_id)
    info = server_info(config)
    engine_lock = asyncio.Lock()
    started = int(time.time())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log.info("loading engine=%s model=%s", engine.name, engine.model_id)
        await asyncio.to_thread(engine.load)
        log.info("engine ready n_ctx=%d", engine.n_ctx)
        try:
            yield
        finally:
            await asyncio.to_thread(engine.close)

    app = FastAPI(title="slm-server", lifespan=lifespan)

    @app.exception_handler(APIError)
    async def api_error(request, exc: APIError):
        return JSONResponse(exc.body, status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc: RequestValidationError):
        err = exc.errors()[0]
        if err["type"] == "json_invalid":
            return JSONResponse(error_body("Request body is not valid JSON."), status_code=400)
        param = ".".join(str(p) for p in err["loc"] if p != "body") or None
        problem = err["msg"].removeprefix("Value error, ")
        message = f"{param}: {problem}" if param else problem
        return JSONResponse(error_body(message, param=param), status_code=400)

    @app.exception_handler(QueueFull)
    async def queue_full(request, exc: QueueFull):
        # The engine's queue is at SLM_MAX_WAITING: shed the request instead of letting the queue grow.
        return JSONResponse(
            error_body(
                "The server is overloaded: too many requests are waiting. Try again shortly.",
                type="server_error",
                code="server_overloaded",
            ),
            status_code=503,
            headers={"Retry-After": str(RETRY_AFTER_S)},
        )

    @app.exception_handler(Exception)
    async def server_error(request, exc: Exception):
        return JSONResponse(error_body("Internal server error.", type="server_error"), status_code=500)

    def tool_format():
        return PHI if config.engine == "mock" else format_of_model(config.model_path)

    def gen_params(req: ChatCompletionRequest, prompt_tokens: int, asked: ReplyPlan) -> GenParams:
        room = engine.n_ctx - prompt_tokens
        requested = req.max_tokens or req.max_completion_tokens
        if room < 1 or (requested or 0) > room:
            asked = (
                f"you requested {prompt_tokens + requested} tokens ({prompt_tokens} in the "
                f"messages, {requested} in the completion)"
                if requested
                else f"your messages resulted in {prompt_tokens} tokens"
            )
            raise APIError(
                400,
                f"This model's maximum context length is {engine.n_ctx} tokens. However, "
                f"{asked}. Please reduce the length of the messages or completion.",
                param="messages",
                code="context_length_exceeded",
            )
        return GenParams(
            max_tokens=requested or room,
            temperature=1.0 if req.temperature is None else req.temperature,
            top_p=1.0 if req.top_p is None else req.top_p,
            stop=tuple(req.stop),
            seed=req.seed,
            constraint=asked.constraint,
        )

    async def serve(
        request_id: str, messages: list[Message], params: GenParams, received: float, generation=None
    ) -> AsyncIterator[Event]:
        """Wait for the engine, then yield its events, keeping metrics current.
        `generation` is the request as a batched engine has taken it already.

        Sequential engine: the lock is released when the worker thread exits,
        not when this coroutine does, so a cancelled request can never hand
        the engine to the next one while llama.cpp is still busy with it.

        Batched engine: there is no lock. The wait is for the scheduler to
        admit the request, and `finished` is its slot being free again.
        """
        metrics.requests_active += 1
        acquired = None
        cancelled_at = None
        completed = False
        deltas = 0
        try:
            metrics.queue_depth += 1
            try:
                if batched:
                    await generation.admitted
                else:
                    await engine_lock.acquire()
            finally:
                metrics.queue_depth -= 1

            def release(_) -> None:
                if not batched:
                    engine_lock.release()
                if cancelled_at is not None:
                    log.info(
                        "%s engine released %.0f ms after cancel",
                        request_id,
                        (time.monotonic() - cancelled_at) * 1000,
                    )

            if not batched:
                try:
                    generation = Generation(engine, messages, params)
                except BaseException:
                    engine_lock.release()  # `release` is only attached once a worker exists
                    raise
            generation.finished.add_done_callback(release)
            acquired = time.monotonic()
            first_delta = None
            async for kind, payload in generation.events():
                if kind == "delta":
                    deltas += 1
                    if first_delta is None:
                        first_delta = time.monotonic()
                        metrics.ttft_ms_last = round((first_delta - received) * 1000, 1)
                    metrics.record_delta()
                else:
                    completed = True
                    metrics.tokens_generated_total += payload.completion_tokens
                    log.info(
                        "%s done finish=%s prompt_tokens=%d completion_tokens=%d "
                        "queued_ms=%.0f ttft_ms=%.0f total_ms=%.0f",
                        request_id,
                        payload.finish_reason,
                        payload.prompt_tokens,
                        payload.completion_tokens,
                        (acquired - received) * 1000,
                        ((first_delta or time.monotonic()) - received) * 1000,
                        (time.monotonic() - received) * 1000,
                    )
                yield kind, payload
        except (asyncio.CancelledError, GeneratorExit):
            if not completed:
                cancelled_at = time.monotonic()
                metrics.requests_cancelled += 1
                metrics.tokens_generated_total += deltas
                log.info(
                    "%s cancelled while %s after %d deltas",
                    request_id,
                    "generating" if acquired is not None else "queued",
                    deltas,
                )
            raise
        finally:
            metrics.requests_active -= 1
            if generation is not None:
                generation.cancel()

    def stream_response(
        request: Request,
        request_id: str,
        asked: ReplyPlan,
        params: GenParams,
        received: float,
        include_usage: bool,
        generation=None,
    ) -> StreamingResponse:
        """SSE response. Generation runs in its own task so that a client
        disconnect can cancel it at any point, including while queued."""
        created = int(time.time())
        out: asyncio.Queue[str | None] = asyncio.Queue()

        def emit(**chunk) -> None:
            body = chunk_body(request_id, created, engine.model_id, include_usage=include_usage, **chunk)
            out.put_nowait(sse(body))

        async def produce() -> None:
            try:
                emit(delta={"role": "assistant", "content": None if asked.only_calls else ""})
                calls = 0
                async with aclosing(serve(request_id, asked.messages, params, received, generation)) as events:
                    async for kind, payload in read_reply(events, asked):
                        if kind == "delta":
                            emit(delta={"content": payload})
                        elif kind == "call":
                            emit(delta={"tool_calls": [{"index": calls, **payload}]})
                            calls += 1
                        else:
                            result, reason = payload
                            emit(delta={}, finish_reason=reason)
                            if include_usage:
                                emit(usage=usage_of(result))
                out.put_nowait("data: [DONE]\n\n")
            except Exception:
                log.exception("%s failed mid-stream", request_id)
                out.put_nowait(sse(error_body("Internal server error.", type="server_error")))
            finally:
                out.put_nowait(None)

        async def body() -> AsyncIterator[str]:
            try:
                while (data := await out.get()) is not None:
                    yield data
            finally:
                watcher.cancel()
                producer.cancel()
                if generation is not None:
                    generation.cancel()  # also if serve() never ran; nothing to a request that has ended

        producer = asyncio.create_task(produce())
        watcher = asyncio.create_task(cancel_on_disconnect(request, producer))
        return StreamingResponse(
            body(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
    async def chat_completions(req: ChatCompletionRequest, request: Request):
        if req.stream_options is not None and not req.stream:
            raise APIError(
                400,
                "The 'stream_options' parameter is only allowed when 'stream' is enabled.",
                param="stream_options",
            )
        if (unsupported := req.unsupported_parameter()) is not None:
            raise APIError(
                400,
                f"Unsupported parameter: '{unsupported}' is not supported by this server. "
                "Remove it or leave it at its default.",
                param=unsupported,
                code="unsupported_parameter",
            )
        if req.tool_choice is not None and not req.tools and req.tool_choice not in ("none", "auto"):
            raise APIError(400, "'tool_choice' is only allowed when 'tools' are specified.", param="tool_choice")
        if (name := req.chosen_function) and name not in [tool.function.name for tool in req.tools]:
            raise APIError(400, f"'tool_choice' names {name!r}, which is not in 'tools'.", param="tool_choice")
        received = time.monotonic()
        try:
            asked = await asyncio.to_thread(plan, req, tool_format)
        except SchemaError as exc:
            param = str(exc).partition(":")[0]
            raise APIError(400, f"Invalid schema for {exc}", param=param, code="invalid_schema") from exc
        except ToolsNotSupported as exc:
            raise APIError(400, str(exc), param="tools" if req.tools else "messages") from exc
        if req.stop and asked.whole:
            raise APIError(
                400,
                "'stop' cannot be combined with a JSON response_format or a forced tool call: a reply cut at a stop "
                "sequence would not be valid.",
                param="stop",
            )
        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        metrics.requests_total += 1
        try:
            prompt_tokens = await asyncio.to_thread(engine.count_tokens, asked.messages)
        except (ValueError, TemplateError) as exc:
            # The chat template refuses these messages (a role order it does
            # not allow, a system message it cannot place): the client's doing.
            log.warning("%s chat template rejected the messages: %s", request_id, exc)
            raise APIError(400, f"The model's chat template rejected the messages: {exc}", param="messages") from exc
        params = gen_params(req, prompt_tokens, asked)
        # A batched engine takes the request here, before any of the response is sent, so that a full
        # queue (QueueFull) is a 503 for a streamed request too.
        generation = engine.start(asked.messages, params) if batched else None
        if req.stream:
            include_usage = req.stream_options is not None and req.stream_options.include_usage
            return stream_response(request, request_id, asked, params, received, include_usage, generation)

        async def complete() -> tuple[str, list[dict], GenResult, str]:
            text, calls, done = [], [], None
            async with aclosing(serve(request_id, asked.messages, params, received, generation)) as events:
                async for kind, payload in read_reply(events, asked):
                    if kind == "delta":
                        text.append(payload)
                    elif kind == "call":
                        calls.append(payload)
                    else:
                        done = payload
            return "".join(text), calls, *done

        completion = asyncio.create_task(complete())
        watcher = asyncio.create_task(cancel_on_disconnect(request, completion))
        try:
            text, calls, result, reason = await completion
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                raise
            return Response(status_code=499)  # the client is gone; nobody reads this
        finally:
            watcher.cancel()
            if generation is not None:
                generation.cancel()  # also if serve() never ran; nothing to a request that has ended
        return ChatCompletionResponse(
            id=request_id,
            created=int(time.time()),
            model=engine.model_id,
            choices=[
                Choice(
                    message=ResponseMessage(content=text or (None if calls else ""), tool_calls=calls or None),
                    finish_reason=reason,
                )
            ],
            usage=usage_of(result),
        )

    @app.get("/v1/models", response_model=ModelList)
    async def models():
        return ModelList(data=[ModelCard(id=engine.model_id, created=started)])

    @app.get("/dashboard")
    async def dashboard():
        return FileResponse(DASHBOARD, headers={"Cache-Control": "no-cache"})

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/metrics")
    async def get_metrics():
        return {**metrics.snapshot(), **engine_snapshot(engine), "server": info}

    return app
