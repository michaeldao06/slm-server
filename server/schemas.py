"""OpenAI chat-completions wire format: request, response, and error shapes."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_serializer


class TextPart(BaseModel):
    type: Literal["text"]
    text: str


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str | list[TextPart]

    @field_validator("content")
    @classmethod
    def _flatten_parts(cls, v: str | list[TextPart]) -> str:
        return v if isinstance(v, str) else "".join(p.text for p in v)


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(None, ge=0, le=2)
    top_p: float | None = Field(None, ge=0, le=1)
    max_tokens: int | None = Field(None, ge=1)
    max_completion_tokens: int | None = Field(None, ge=1)
    stop: list[str] = Field(default_factory=list, max_length=4)
    stream: bool = False
    stream_options: StreamOptions | None = None
    n: int = Field(1, ge=1, le=1)
    seed: int | None = None
    # Declared only so that unsupported_parameter() can refuse them: the server
    # applies none of these, and at their defaults they change nothing.
    tools: list | None = None
    response_format: dict | None = None
    logit_bias: dict | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None

    @field_validator("stop", mode="before")
    @classmethod
    def _normalize_stop(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            v = [v]
        return [s for s in v if s != ""] if isinstance(v, list) else v

    def unsupported_parameter(self) -> str | None:
        """The first parameter set to a value that would change the output if
        this server honored it, or None. An empty tools list, a text
        response_format, an empty logit_bias and zero penalties are the
        defaults, so they pass."""
        if self.tools:
            return "tools"
        if self.response_format is not None and self.response_format.get("type") != "text":
            return "response_format"
        if self.logit_bias:
            return "logit_bias"
        if self.frequency_penalty:
            return "frequency_penalty"
        if self.presence_penalty:
            return "presence_penalty"
        return None


class ResponseMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class Choice(BaseModel):
    index: int = 0
    message: ResponseMessage
    logprobs: None = None
    finish_reason: Literal["stop", "length"]


class PromptTokensDetails(BaseModel):
    cached_tokens: int


class Usage(BaseModel):
    """prompt_tokens_details.cached_tokens is how many of the prompt's tokens
    the prefix cache had already. A server without a prefix cache leaves the
    key out, so its usage is what it was before there was a cache."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_tokens_details: PromptTokensDetails | None = None

    @model_serializer(mode="wrap")
    def _without_empty_details(self, handler):
        data = handler(self)
        if self.prompt_tokens_details is None:
            data.pop("prompt_tokens_details", None)
        return data


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "slm-server"


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


def chunk_body(
    request_id: str,
    created: int,
    model: str,
    delta: dict | None = None,
    finish_reason: str | None = None,
    include_usage: bool = False,
    usage: Usage | None = None,
) -> dict:
    """One chat.completion.chunk. With include_usage, every chunk carries a
    usage key: null until the last chunk, which has no choices (delta=None)
    and the real usage."""
    body = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": []
        if delta is None
        else [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish_reason}],
    }
    if include_usage:
        body["usage"] = usage.model_dump() if usage else None
    return body


def error_body(
    message: str,
    type: str = "invalid_request_error",
    param: str | None = None,
    code: str | None = None,
) -> dict:
    return {"error": {"message": message, "type": type, "param": param, "code": code}}
