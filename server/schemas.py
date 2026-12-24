"""OpenAI chat-completions wire format: request, response, and error shapes."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_serializer, model_validator


class TextPart(BaseModel):
    type: Literal["text"]
    text: str


class CalledFunction(BaseModel):
    name: str
    arguments: str  # JSON text


class ToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: CalledFunction


class ChatMessage(BaseModel):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[TextPart] | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None

    @field_validator("role")
    @classmethod
    def _developer_is_system(cls, v: str) -> str:
        return "system" if v == "developer" else v

    @field_validator("content", mode="before")
    @classmethod
    def _text_only(cls, v):
        for part in v if isinstance(v, list) else []:
            kind = part.get("type") if isinstance(part, dict) else None
            if isinstance(kind, str) and kind != "text":
                raise ValueError(
                    f"This server is text only: it cannot read images, audio or files, and got a {kind!r} part. "
                    "Send 'text' parts or a string."
                )
        return v

    @field_validator("content")
    @classmethod
    def _flatten_parts(cls, v: str | list[TextPart] | None) -> str | None:
        return "".join(p.text for p in v) if isinstance(v, list) else v

    @model_validator(mode="after")
    def _fields_fit_the_role(self):
        if self.tool_calls and self.role != "assistant":
            raise ValueError("only an 'assistant' message can have 'tool_calls'")
        if self.role == "tool" and self.tool_call_id is None:
            raise ValueError("a 'tool' message needs the 'tool_call_id' of the call it answers")
        if self.content is None and not self.tool_calls:
            raise ValueError("'content' is required")
        return self


class FunctionDef(BaseModel):
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    description: str | None = None
    parameters: dict[str, Any] | None = None
    strict: bool | None = None


class Tool(BaseModel):
    type: Literal["function"]
    function: FunctionDef


class JsonSchemaFormat(BaseModel):
    name: str
    description: str | None = None
    schema_: dict[str, Any] = Field(alias="schema")
    strict: bool | None = None


class ResponseFormat(BaseModel):
    type: Literal["text", "json_object", "json_schema"]
    json_schema: JsonSchemaFormat | None = None

    @model_validator(mode="after")
    def _has_its_schema(self):
        if (self.type == "json_schema") != (self.json_schema is not None):
            raise ValueError("'json_schema' is required with type 'json_schema' and only allowed with it")
        return self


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
    response_format: ResponseFormat | None = None
    tools: list[Tool] | None = Field(None, max_length=128)
    tool_choice: str | None = None  # "none", "auto", "required" or, once validated, "=" and the function's name
    parallel_tool_calls: bool | None = None
    # Declared only so that unsupported_parameter() can refuse them: the server
    # applies none of these, and at their defaults they change nothing.
    functions: list | None = None
    function_call: Any = None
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

    @field_validator("messages")
    @classmethod
    def _tool_calls_are_answered(cls, messages: list[ChatMessage]) -> list[ChatMessage]:
        """As OpenAI has it: the results of a message's calls follow it directly, one for each call."""
        waiting: set[str] = set()
        for i, message in enumerate(messages):
            if message.role == "tool":
                if message.tool_call_id not in waiting:
                    raise ValueError(
                        f"messages[{i}] answers tool call {message.tool_call_id!r}, which is not an unanswered call "
                        "of the assistant message before it"
                    )
                waiting.remove(message.tool_call_id)
            elif waiting:
                break
            else:
                waiting = {call.id for call in message.tool_calls or []}
                if len(waiting) < len(message.tool_calls or []):
                    raise ValueError(f"messages[{i}] has two tool calls with the same id")
        if waiting:
            raise ValueError(f"no 'tool' message follows for the tool calls {', '.join(sorted(waiting))}")
        return messages

    @field_validator("tools")
    @classmethod
    def _names_differ(cls, tools: list[Tool] | None) -> list[Tool] | None:
        names = [tool.function.name for tool in tools or []]
        if len(set(names)) < len(names):
            raise ValueError("two functions have the same name")
        return tools

    @field_validator("tool_choice", mode="before")
    @classmethod
    def _parse_choice(cls, v):
        if v is None or v in ("none", "auto", "required"):
            return v
        name = v.get("function") if isinstance(v, dict) and v.get("type") == "function" else None
        name = name.get("name") if isinstance(name, dict) else None
        if not isinstance(name, str):
            raise ValueError(
                "must be 'none', 'auto', 'required' or {\"type\": \"function\", \"function\": {\"name\": ...}}"
            )
        return f"={name}"

    @property
    def chosen_function(self) -> str | None:
        """The function a tool_choice names."""
        return self.tool_choice[1:] if (self.tool_choice or "").startswith("=") else None

    def unsupported_parameter(self) -> str | None:
        """The first parameter set to a value that would change the output if
        this server honored it, or None. An empty logit_bias and zero
        penalties are the defaults, so they pass."""
        if self.functions:
            return "functions"
        if self.function_call is not None:
            return "function_call"
        if self.logit_bias:
            return "logit_bias"
        if self.frequency_penalty:
            return "frequency_penalty"
        if self.presence_penalty:
            return "presence_penalty"
        return None


class ResponseMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str | None
    tool_calls: list[ToolCall] | None = None

    @model_serializer(mode="wrap")
    def _without_tool_calls_if_none(self, handler) -> dict:
        body = handler(self)
        if self.tool_calls is None:
            del body["tool_calls"]
        return body


class Choice(BaseModel):
    index: int = 0
    message: ResponseMessage
    logprobs: None = None
    finish_reason: Literal["stop", "length", "tool_calls"]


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
