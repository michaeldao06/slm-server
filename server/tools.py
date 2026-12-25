"""Tool calls and JSON replies: what the prompt says about them, the grammar
that enforces them, and finding the calls in the reply.

The formats are those of the models' own chat templates. Phi-4-mini's takes
the tools as a JSON string in the system message's 'tools' and puts it
between <|tool|> and <|/tool|>. The list holds bare functions, {"name",
"description", "parameters"}: shown OpenAI's {"type": "function", "function":
...} wrapper, the model copies the wrapper instead of making a call. It calls
with

    <|tool_call|>[{"name": "f", "arguments": {...}}, ...]<|/tool_call|>

and the template renders a "tool" message as <|tool|>result<|end|>. Both
markers are control tokens, which come out as no text, so a reply reaches this
module without them; ReplyParser recognizes the list itself. Only where the
reply may also be JSON (response_format) does the engine spell the markers out,
because JSON can look like a list of calls.
"""

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

from .constraints import Constraint, check_grammar
from .json_schema import MAX_GRAMMAR_CHARS, Compiler, SchemaError, literal, matches
from .prompt import Marked, Marker
from .schemas import ChatCompletionRequest, ChatMessage, FunctionDef

log = logging.getLogger("slm.tools")

MAX_CALLS = 16  # in one reply


@dataclass(frozen=True)
class ToolFormat:
    open: str  # the token before a call, or before the list of calls
    close: str
    listed: bool  # all calls in one JSON list between the markers, or each call between its own


PHI = ToolFormat("<|tool_call|>", "<|/tool_call|>", listed=True)
HERMES = ToolFormat("<tool_call>", "</tool_call>", listed=False)  # Qwen

# The system message of the model card's example, for a request that has none of its own.
PHI_SYSTEM = "You are a helpful assistant with some tools."

# Qwen's template writes this itself when it is given the tools, but the engines give a template only messages.
HERMES_TOOLS = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>"""


class ToolsNotSupported(ValueError):
    pass


def format_of(template: str) -> ToolFormat | None:
    """The tool format a chat template was written for."""
    if "<|tool|>" in template:
        return PHI
    if "<tool_call>" in template:
        return HERMES
    return None


@lru_cache
def format_of_model(path: str) -> ToolFormat | None:
    """The tool format of a GGUF file's chat template. Reads the file's metadata, not the weights."""
    import llama_cpp

    params = llama_cpp.llama_model_default_params()
    params.vocab_only = True
    model = llama_cpp.llama_model_load_from_file(path.encode(), params)
    if not model:
        raise RuntimeError(f"could not read {path}")
    try:
        template = llama_cpp.llama_model_chat_template(model, None)
        return format_of(template.decode("utf-8")) if template else None
    finally:
        llama_cpp.llama_model_free(model)


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False)


@dataclass(frozen=True)
class ReplyPlan:
    """What a request asks for beyond plain text."""

    messages: list[dict]  # for the engine
    constraint: Constraint | None
    callable: dict[str, dict | None]  # the functions the reply may call, and their parameters
    format: ToolFormat | None
    single: bool  # at most one call
    or_json: bool  # the reply is calls or JSON, and only calls begin with the marker
    only_calls: bool  # the reply is calls and nothing else
    whole: bool  # the reply is all JSON or all calls, which cutting it at a stop sequence would break

    def parser(self) -> "ReplyParser | None":
        return ReplyParser(self.format, self.callable, self.single, self.or_json) if self.callable else None


def plan(req: ChatCompletionRequest, tool_format) -> ReplyPlan:
    """tool_format() is the model's ToolFormat or None; it is only called for requests that involve tools. Raises
    SchemaError, whose text starts with the request's field, and ToolsNotSupported."""
    tools = req.tools or []
    choice = req.tool_choice or "auto"
    called_before = any(m.tool_calls or m.role == "tool" for m in req.messages)
    fmt = tool_format() if tools or called_before else None
    if fmt is None and (tools or called_before):
        raise ToolsNotSupported("This model's chat template has no format for tools.")

    offered = [] if choice == "none" else [tool.function for tool in tools]
    named = req.chosen_function
    usable = [f for f in offered if f.name == named] if named else offered
    forced = bool(offered) and choice != "auto"
    single = named is not None or req.parallel_tool_calls is False

    compiler = Compiler()
    reply = None  # the rule for a reply that is not a call
    if not forced and req.response_format is not None:
        if req.response_format.type == "json_object":
            reply = "object"
        elif req.response_format.type == "json_schema":
            reply = _compile(compiler, req.response_format.json_schema.schema_, "response_format.json_schema.schema")

    root, trigger, markers = reply, None, ()
    if usable:
        where = {tool.function.name: f"tools.{i}.function.parameters" for i, tool in enumerate(tools)}
        calls = _calls(compiler, fmt, usable, where, single)
        markers = (fmt.open, fmt.close)
        if forced:
            root = calls
        elif reply is not None:
            root = f"{calls} | {reply}"
        else:
            trigger = fmt.open
            # Phi-4-mini sometimes opens a call and then answers in words after all. Let it: forced to go on with a
            # call it would make one up. The words cannot begin like a call, which is for the grammar to check.
            words = "[ \\t\\r\\n]* ([^[{ \\t\\r\\n\\x00] [^\\x00]*)?"
            root = f"{calls} | {fmt.open} {words}" if fmt.listed else calls
    banned = (fmt.open,) if fmt and not usable else ()  # tools the model has seen but may not call now

    constraint = None
    if root is not None or banned:
        grammar = None if root is None else compiler.text(root)
        if grammar is not None:
            checked = root
            for marker in markers:  # they name tokens, which cannot be looked up without a model
                checked = checked.replace(marker, literal("x"))
            if len(grammar) > MAX_GRAMMAR_CHARS or not check_grammar(compiler.text(checked)):
                param = "response_format" if reply is not None else "tools"
                raise SchemaError(param, "the schema is too large for llama.cpp's grammars")
        constraint = Constraint(grammar, trigger, markers, banned, spelled=bool(usable) and reply is not None)
    return ReplyPlan(
        messages=_messages(req, offered, fmt, reply),
        constraint=constraint,
        callable={f.name: f.parameters for f in usable},
        format=fmt,
        single=single,
        or_json=bool(usable) and reply is not None,
        only_calls=forced,
        whole=root is not None and trigger is None,
    )


def _compile(compiler: Compiler, schema, param: str, lenient: bool = False) -> str:
    try:
        return compiler.compile(schema, lenient)
    except SchemaError as exc:
        raise SchemaError(param, str(exc)) from exc


def _calls(
    compiler: Compiler, fmt: ToolFormat, functions: list[FunctionDef], where: dict[str, str], single: bool
) -> str:
    options = []
    for function in functions:
        param = where[function.name]
        if function.parameters is None:
            arguments = '"{}"'
        elif function.parameters.get("type", "object") != "object" or {"$ref", "anyOf", "oneOf", "allOf", "enum"} & set(
            function.parameters
        ):
            raise SchemaError(param, f"the parameters of {function.name!r} must be a schema of type 'object'")
        else:
            # Without "strict", OpenAI promises no match, so a schema we cannot enforce in full is no reason to refuse.
            arguments = _compile(
                compiler, {**function.parameters, "type": "object"}, param, lenient=not function.strict
            )
        options.append(f'{literal(f'{{"name": {_json(function.name)}, "arguments": ')} {arguments} "}}"')
    call = compiler.rule(" | ".join(options))
    more = "" if single else f"{{0,{MAX_CALLS - 1}}}"
    if fmt.listed:
        rest = more and f" ({literal(', ')} {call}){more}"
        return f'{fmt.open} "[" {call}{rest} "]" {fmt.close}'
    block = f'{fmt.open} "\\n" {call} "\\n" {fmt.close}'
    return block + (more and f' ("\\n" {block}){more}')


def _messages(req: ChatCompletionRequest, functions: list[FunctionDef], fmt: ToolFormat | None, reply: str | None) -> list[dict]:
    """The conversation as the engine's chat template takes it."""
    messages = []
    for turn in _in_call_order(req.messages):
        message = {"role": turn.role, "content": turn.content or ""}
        if turn.tool_calls:
            calls = [{"name": c.function.name, "arguments": _arguments(c.function.arguments)} for c in turn.tool_calls]
            if fmt.listed:
                message["content"] = Marked([message["content"], Marker(fmt.open), _json(calls), Marker(fmt.close)])
            else:
                message["tool_calls"] = [{"function": call} for call in calls]
        messages.append(message)

    notes = []
    system = next((m for m in messages if m["role"] == "system"), None)
    if functions or (reply is not None and req.response_format.json_schema is not None):
        if system is None:
            system = {"role": "system", "content": PHI_SYSTEM if functions and fmt.listed else ""}
            messages.insert(0, system)
    if functions:
        shown = [f.model_dump(include={"name", "description", "parameters"}, exclude_none=True) for f in functions]
        if fmt.listed:
            system["tools"] = _json(shown)
        else:
            lines = "\n".join(_json({"type": "function", "function": f}) for f in shown)
            notes.append(HERMES_TOOLS.format(tools=lines))
    if reply is not None and req.response_format.json_schema is not None:
        wanted = req.response_format.json_schema
        when = "When you do not call a tool, reply" if functions else "Reply"
        about = f" ({wanted.description})" if wanted.description else ""
        notes.insert(0, f"{when} with JSON{about} that matches this JSON Schema:\n{_json(wanted.schema_)}")
    if notes:
        system["content"] = "\n\n".join(filter(None, [system["content"], *notes]))
    return messages


def _arguments(text: str):
    """A past call's arguments, as an object if they are one."""
    try:
        return json.loads(text or "{}")
    except ValueError:
        return text


def _in_call_order(turns: list[ChatMessage]) -> list[ChatMessage]:
    """Tool results in the order of their calls: neither template shows the model which call a result belongs to."""
    ordered: list[ChatMessage] = []
    order: dict[str, int] = {}
    results: list[ChatMessage] = []
    for turn in turns:
        if turn.role == "tool":
            results.append(turn)
            continue
        ordered += sorted(results, key=lambda r: order[r.tool_call_id])
        results = []
        order = {call.id: i for i, call in enumerate(turn.tool_calls or [])}
        ordered.append(turn)
    return ordered + sorted(results, key=lambda r: order[r.tool_call_id])


def _refuse(constant: str):
    raise ValueError(f"{constant} is not JSON")


class ReplyParser:
    """Splits a reply, as it arrives, into ("text", str) and ("call", (name, arguments)).

    A call is passed on when it is complete, with its arguments as JSON text of an object. Text that may be the start
    of a call is held back until that is settled. What turns out to be a broken call (not JSON, an unknown function,
    arguments that do not match the function's parameters, cut off by max_tokens) is dropped, never passed on as text or
    as a call. The arguments are checked here because the grammar does not see every call: without a forced call it
    starts at the marker, and a model can write the list without one.

    `functions` are those that may be called, with their parameters: a JSON Schema, or None for no arguments.
    With `or_json` a reply that does not begin with the marker is JSON, and all of it is text.
    """

    def __init__(
        self, fmt: ToolFormat, functions: dict[str, dict | None], single: bool = False, or_json: bool = False
    ) -> None:
        self._format = fmt
        self._functions = functions
        self._single = single
        self._lists = [f'[{{"name":"{name}"' for name in functions] if fmt.listed else []
        self._decode = json.JSONDecoder().raw_decode
        self._buffer = ""
        self._undecided = or_json
        self._is_json = False
        self._in_call = False
        self._opened = False  # by its marker, with nothing of the call seen yet
        self._closing = False  # the list of calls has ended
        self._blank = ""  # whitespace that is only text if more text follows
        self._said = False
        self.calls = 0

    def feed(self, text: str) -> Iterator[tuple]:
        self._buffer += text
        yield from self._advance(final=False)

    def finish(self) -> Iterator[tuple]:
        yield from self._advance(final=True)
        if self._blank and not self.calls:
            yield "text", self._blank

    def _advance(self, final: bool) -> Iterator[tuple]:
        if self._undecided:
            if len(self._buffer) < len(self._format.open) and self._format.open.startswith(self._buffer):
                return
            self._undecided = False
            self._is_json = not self._buffer.startswith(self._format.open)
        if self._is_json:
            text, self._buffer = self._buffer, ""
            if text:
                yield "text", text
            return
        more = True
        while more:
            more = yield from self._call(final) if self._in_call else self._text(final)

    def _say(self, text: str) -> Iterator[tuple]:
        text = self._blank + text
        self._blank = ""
        if self._said or text.strip():
            self._said = True
            if text:
                yield "text", text
        else:
            self._blank = text

    def _text(self, final: bool) -> Iterator[tuple]:
        """Pass on text up to the next call. True if there is more to do."""
        buffer = self._buffer
        starts = [(i, marker) for marker in (self._format.open, self._format.close) if (i := buffer.find(marker)) != -1]
        hold = len(buffer)
        for marker in (self._format.open, self._format.close):
            for k in range(1, len(marker)):
                if buffer.endswith(marker[:k]):
                    hold = min(hold, len(buffer) - k)
        i = buffer.find("[") if self._lists else -1
        while i != -1:
            seen = "".join(buffer[i:].split())
            if any(seen.startswith(start) for start in self._lists):
                starts.append((i, ""))
                break
            if any(start.startswith(seen) for start in self._lists):
                hold = min(hold, i)
                break
            i = buffer.find("[", i + 1)
        if starts:
            at, marker = min(starts)
            yield from self._say(buffer[:at])
            self._buffer = buffer[at + len(marker) :]
            self._in_call = marker != self._format.close
            self._opened = marker == self._format.open
            self._closing = False
            self._said = self._said and not self._in_call
            return True
        hold = len(buffer) if final else hold
        self._buffer = buffer[hold:]
        yield from self._say(buffer[:hold])
        return False

    def _call(self, final: bool) -> Iterator[tuple]:
        """Pass on the calls that are complete. True if there is more to do."""
        rest = self._buffer.lstrip()
        if not rest:
            return False
        close = self._format.close
        if rest.startswith(close):
            self._buffer = rest[len(close) :]
            self._in_call = False
            return True
        if close.startswith(rest) and not final:
            return False
        if self._closing or (self._opened and rest[0] not in "[{"):
            self._in_call = False  # text after the list, or a marker the model followed with text instead of a call
            return True
        self._opened = False
        if rest[0] in "[,]":
            self._buffer = rest[1:]
            self._closing = rest[0] == "]"
            return True
        broken_at = 0
        if rest[0] == "{":
            try:
                call, end = self._decode(rest)
            except json.JSONDecodeError as exc:
                # What comes before this place is sound, so a close marker there is part of a string. So is one in a
                # string that has not ended yet.
                broken_at = len(rest) if exc.msg.startswith("Unterminated string") else exc.pos
            except (ValueError, RecursionError):  # a number or a nesting that Python does not take
                pass
            else:
                self._buffer = rest[end:]
                if (valid := self._valid(call)) and not (self._single and self.calls):
                    self.calls += 1
                    yield "call", valid
                return True
        if (at := rest.find(close, broken_at)) != -1:
            log.warning("dropped a malformed tool call: %.200r", rest)
            self._buffer = rest[at + len(close) :]
            self._in_call = False
            return True
        if final:
            log.warning("dropped an unfinished tool call: %.200r", rest)
            self._buffer = ""
        return False

    def _valid(self, call: dict) -> tuple[str, str] | None:
        try:
            arguments = call.get("arguments")
            if isinstance(arguments, str):  # some models write them as OpenAI's API does
                arguments = json.loads(arguments, parse_constant=_refuse)
            if call.get("name") in self._functions and isinstance(arguments, dict):
                text = json.dumps(arguments, ensure_ascii=False, allow_nan=False)
                text.encode()
                parameters = self._functions[call["name"]]
                if matches(arguments, parameters) if parameters is not None else not arguments:
                    return call["name"], text
        except (ValueError, TypeError, RecursionError):
            pass
        log.warning("dropped an invalid tool call: %.200r", call)
        return None
