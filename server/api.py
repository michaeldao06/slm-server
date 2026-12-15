"""HTTP layer: OpenAI-compatible chat completions on top of one engine.

Phase 1 baseline, on purpose: a single asyncio.Lock serializes the engine, so
requests are served strictly one at a time in arrival order. Requests waiting
for the lock are what /metrics reports as queue_depth.
"""

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .config import Config
from .engine import EngineBase, Event, GenParams, GenResult, Message, astream, build_engine
from .metrics import Metrics
from .schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    ModelCard,
    ModelList,
    ResponseMessage,
    Usage,
    error_body,
)

log = logging.getLogger("slm.api")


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


def create_app(config: Config, engine: EngineBase | None = None) -> FastAPI:
    engine = engine or build_engine(config)
    metrics = Metrics(engine.name, engine.model_id)
    engine_lock = asyncio.Lock()
    started = int(time.time())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log.info("loading engine=%s model=%s", engine.name, engine.model_id)
        await asyncio.to_thread(engine.load)
        log.info("engine ready n_ctx=%d", engine.n_ctx)
        yield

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
        message = f"{param}: {err['msg']}" if param else err["msg"]
        return JSONResponse(error_body(message, param=param), status_code=400)

    @app.exception_handler(Exception)
    async def server_error(request, exc: Exception):
        return JSONResponse(error_body("Internal server error.", type="server_error"), status_code=500)

    def gen_params(req: ChatCompletionRequest, prompt_tokens: int) -> GenParams:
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
        )

    async def serve(
        request_id: str, messages: list[Message], params: GenParams, received: float
    ) -> AsyncIterator[Event]:
        """Wait for the engine, then yield its events, keeping metrics current."""
        metrics.queue_depth += 1
        try:
            await engine_lock.acquire()
        finally:
            metrics.queue_depth -= 1
        try:
            acquired = time.monotonic()
            first_delta = None
            async with aclosing(astream(engine, messages, params)) as events:
                async for kind, payload in events:
                    if kind == "delta":
                        if first_delta is None:
                            first_delta = time.monotonic()
                            metrics.ttft_ms_last = round((first_delta - received) * 1000, 1)
                        metrics.record_delta()
                    else:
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
        finally:
            engine_lock.release()

    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
    async def chat_completions(req: ChatCompletionRequest):
        if req.stream:
            raise APIError(400, "Streaming is not supported yet.", param="stream")
        received = time.monotonic()
        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        metrics.requests_total += 1
        metrics.requests_active += 1
        try:
            messages = [m.model_dump() for m in req.messages]
            prompt_tokens = await asyncio.to_thread(engine.count_tokens, messages)
            params = gen_params(req, prompt_tokens)
            text = []
            result: GenResult | None = None
            async with aclosing(serve(request_id, messages, params, received)) as events:
                async for kind, payload in events:
                    if kind == "delta":
                        text.append(payload)
                    else:
                        result = payload
        finally:
            metrics.requests_active -= 1
        return ChatCompletionResponse(
            id=request_id,
            created=int(time.time()),
            model=engine.model_id,
            choices=[
                Choice(
                    message=ResponseMessage(content="".join(text)),
                    finish_reason=result.finish_reason,
                )
            ],
            usage=Usage(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.prompt_tokens + result.completion_tokens,
            ),
        )

    @app.get("/v1/models", response_model=ModelList)
    async def models():
        return ModelList(data=[ModelCard(id=engine.model_id, created=started)])

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/metrics")
    async def get_metrics():
        return metrics.snapshot()

    return app
