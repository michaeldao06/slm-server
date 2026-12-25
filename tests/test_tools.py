"""Tool calls and structured output through the official openai client, on
scripted stand-ins for the engines, and the constraints on the tiny model."""

import asyncio
import json
import threading
import time
from contextlib import closing, contextmanager

import httpx
import openai
import pydantic
import pytest
import uvicorn
from grammars import TINY, GrammarTester, matches, strict_loads

from server.api import create_app
from server.config import Config
from server.constraints import Constraint, check_grammar
from server.engine import BatchedEngine, BatchedLlama, GenParams, LlamaEngine, MockBatched, MockEngine
from server.json_schema import compile_schema
from server.schemas import ChatCompletionRequest
from server.tools import HERMES, PHI, ReplyParser, format_of, format_of_model, plan

needs_tiny_model = pytest.mark.skipif(not TINY.exists(), reason=f"models/{TINY.name} is missing")

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city"],
        },
    },
}
TIME = {"type": "function", "function": {"name": "get_time"}}
TOOLS = [WEATHER, TIME]
ASK = [{"role": "user", "content": "Weather in Paris?"}]
PARIS = '{"name": "get_weather", "arguments": {"city": "Paris"}}'
OSLO = '{"name": "get_weather", "arguments": {"city": "Oslo", "unit": "celsius"}}'
PERSON = {
    "type": "object",
    "properties": {"name": {"type": "string", "maxLength": 40}, "age": {"type": "integer", "minimum": 0, "maximum": 120}},
    "required": ["name", "age"],
    "additionalProperties": False,
}


def pieces_of(text: str, size: int = 3) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


class Scripted(MockEngine):
    """MockEngine that says what it is told to, and remembers what it was asked."""

    def __init__(self, reply: str | list[str] = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self.reply = pieces_of(reply) if isinstance(reply, str) else reply
        self.asked: list[tuple[list[dict], GenParams]] = []

    def generate_stream(self, messages, params):
        self.asked.append((messages, params))
        return super().generate_stream(messages, params)

    def _pieces(self):
        for piece in self.reply:
            if self.token_delay_s:
                time.sleep(self.token_delay_s)
            yield piece


class ScriptedBatch(MockBatched):
    """MockBatched whose sequences each spell out the reply their last message asks for."""

    def tokenize(self, messages):
        return [ord(c) for c in messages[-1]["content"]]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.scripts = {}
        self.constraints = {}
        self.together = 0  # the most sequences in one decode()

    def set_sampler(self, seq, temperature, top_p, seed, constraint=None):
        self.constraints[seq] = constraint

    def decode(self, feed):
        for seq, tokens in feed.items():
            if not self._sampled[seq]:  # still its prompt, which may come in several parts
                self.scripts.setdefault(seq, []).extend(tokens)
        self.together = max(self.together, len(feed))
        return super().decode(feed)

    def sample(self, seq):
        i = super().sample(seq)
        return self.scripts[seq][i] if i < len(self.scripts[seq]) else -1

    def is_eog(self, token):
        return token == -1

    def piece(self, token, special=False):
        return chr(token).encode()

    def clear(self, seq):
        super().clear(seq)
        self.scripts.pop(seq, None)

    def move(self, src, dst):
        super().move(src, dst)
        self.scripts[dst] = self.scripts.pop(src)


@contextmanager
def serving(engine, config=Config(engine="mock")):
    """The app behind a real socket, and the official client pointed at it."""
    server = uvicorn.Server(uvicorn.Config(create_app(config, engine), port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        assert thread.is_alive()
        time.sleep(0.005)
    url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    try:
        with openai.OpenAI(base_url=f"{url}/v1", api_key="unused", max_retries=0, timeout=60) as client:
            yield client
    finally:
        server.should_exit = True
        thread.join()


def ask(client, **body):
    return client.chat.completions.create(**{"model": "mock", "messages": ASK, **body})


def called(message) -> list[tuple[str, dict]]:
    return [(c.function.name, strict_loads(c.function.arguments)) for c in message.tool_calls or []]


def collect(stream) -> tuple[str, list[dict], str]:
    """A stream put together the way client code does it."""
    text, calls, reason = "", [], None
    for chunk in stream:
        choice = chunk.choices[0]
        assert reason is None, "a chunk after the one with the finish_reason"
        text += choice.delta.content or ""
        for part in choice.delta.tool_calls or []:
            if part.index == len(calls):
                assert part.id and part.type == "function" and part.function.name
                calls.append({"id": part.id, "name": part.function.name, "arguments": ""})
            calls[part.index]["arguments"] += part.function.arguments or ""
        reason = choice.finish_reason
    return text, calls, reason


# --- replies with calls in them ---

MARKED, BARE = "<|tool_call|>[{}]<|/tool_call|>", "[{}]"  # control tokens are invisible, so an engine's text is BARE
MENTION = '{"name": "get_weather", "arguments": {"city": "what does <|/tool_call|> mean?"}}'
REPLIES = [
    # reply, text, calls, finish_reason
    ("Hello there.", "Hello there.", [], "stop"),
    (MARKED.format(PARIS), None, [("get_weather", {"city": "Paris"})], "tool_calls"),
    (BARE.format(PARIS), None, [("get_weather", {"city": "Paris"})], "tool_calls"),
    (
        MARKED.format(f"{PARIS}, {OSLO}, {{\"name\": \"get_time\", \"arguments\": {{}}}}"),
        None,
        [("get_weather", {"city": "Paris"}), ("get_weather", {"city": "Oslo", "unit": "celsius"}), ("get_time", {})],
        "tool_calls",
    ),
    ("Let me look." + BARE.format(PARIS), "Let me look.", [("get_weather", {"city": "Paris"})], "tool_calls"),
    (f"\n {MARKED.format(PARIS)}\n", None, [("get_weather", {"city": "Paris"})], "tool_calls"),
    (f"{MARKED.format(PARIS)} Done.", " Done.", [("get_weather", {"city": "Paris"})], "tool_calls"),
    (f"{BARE.format(PARIS)} Done.", " Done.", [("get_weather", {"city": "Paris"})], "tool_calls"),
    (f"[ {{\n\"name\" : \"get_time\",\n\"arguments\":{{}} }} ]", None, [("get_time", {})], "tool_calls"),
    ('[{"name": "get_weather", "arguments": "{\\"city\\": \\"Rome\\"}"}]', None, [("get_weather", {"city": "Rome"})], "tool_calls"),
    (MARKED.format('{"name": "get_weather", "arguments": {"city": "]}, [{ <|x|>"}}'), None, [("get_weather", {"city": "]}, [{ <|x|>"})], "tool_calls"),
    (MARKED.format(MENTION), None, [("get_weather", {"city": "what does <|/tool_call|> mean?"})], "tool_calls"),
    (BARE.format(f"{MENTION}, {OSLO}") + " Done.", " Done.", [("get_weather", {"city": "what does <|/tool_call|> mean?"}), ("get_weather", {"city": "Oslo", "unit": "celsius"})], "tool_calls"),
    (MARKED.format('{"name": "get_weather", "arguments": {"city": "Zürich 漢"}}'), None, [("get_weather", {"city": "Zürich 漢"})], "tool_calls"),
    # Not calls: these are answers.
    ("<|tool_call|>I can't do that.", "I can't do that.", [], "stop"),
    ('[{"name": "Alice"}, {"name": "Bob"}]', '[{"name": "Alice"}, {"name": "Bob"}]', [], "stop"),
    ("See [1] and [{x}] <|tool", "See [1] and [{x}] <|tool", [], "stop"),
    ("a[", "a[", [], "stop"),
    # Broken calls: neither text nor a call.
    (MARKED.format('{"name": "get_weather", "arguments": {"city": }}'), "", [], "stop"),
    (MARKED.format('{"name": "get_weather", "arguments": {"city": NaN}}'), "", [], "stop"),
    (MARKED.format('{"name": "get_weather", "arguments": {"n": 1e999}}'), "", [], "stop"),
    (MARKED.format('{"name": "get_weather", "arguments": [1]}'), "", [], "stop"),
    (MARKED.format('{"name": "get_weather", "arguments": "{oops"}'), "", [], "stop"),
    (MARKED.format('{"name": "get_weather"}'), "", [], "stop"),
    (MARKED.format('{"name": "made_up", "arguments": {}}'), "", [], "stop"),
    (MARKED.format('{"name": "get_weather", "arguments": {}}'), "", [], "stop"),
    ('Write [{"name": "get_weather", "arguments": {}}] to call it.', "Write  to call it.", [], "stop"),
    (BARE.format(PARIS + ', {"name": "get_weather", "arguments": {"city": 5}}'), None, [("get_weather", {"city": "Paris"})], "tool_calls"),
    (MARKED.format('{"name": ["x"], "arguments": {}}'), "", [], "stop"),
    ("<|tool_call|>[" + PARIS[:-9], "", [], "stop"),
    ('Wait.[{"name": "get_weather", "arg', "Wait.", [], "stop"),
    ("<|tool_call|>[oops]<|/tool_call|>Sorry.", "Sorry.", [], "stop"),
    (BARE.format(MENTION)[:-12], "", [], "stop"),
    (MARKED.format('{"name": "get_weather", "arguments": {"city": "a <|/tool_call|> b", "unit": oops}}') + "Sorry.", "Sorry.", [], "stop"),
    (MARKED.format('{"name": "get_weather", "arguments": {"city": "a <|/tool_call|> b", "n": NaN}}') + "Sorry.", "Sorry.", [], "stop"),
    (MARKED.format('{"name": "get_weather, "arguments": {"city": "Rome"}}') + "Sorry.", "Sorry.", [], "stop"),
    (MARKED.format(f'{PARIS}, {{"name": "get_weather", "arguments": {{'), None, [("get_weather", {"city": "Paris"})], "tool_calls"),
]


@pytest.fixture(scope="module")
def scripted():
    engine = Scripted()
    with serving(engine) as client:
        yield engine, client


@pytest.mark.parametrize("size", [1, 7, 1000])
@pytest.mark.parametrize("reply, text, calls, reason", REPLIES)
def test_reply(scripted, reply, text, calls, reason, size):
    engine, client = scripted
    engine.reply = pieces_of(reply, size)

    choice = ask(client, tools=TOOLS).choices[0]
    assert choice.message.content == text
    assert called(choice.message) == calls
    assert choice.finish_reason == reason
    assert (choice.message.tool_calls is None) == (not calls)

    streamed, parts, streamed_reason = collect(ask(client, tools=TOOLS, stream=True))
    assert streamed == (text or "")
    assert [(p["name"], json.loads(p["arguments"])) for p in parts] == calls
    assert streamed_reason == reason
    assert len({p["id"] for p in parts}) == len(parts)


# Ways a list of calls reaches the parser. Only the first is what the grammar holds a model to.
WRITTEN = {
    "as the grammar has it": "<|tool_call|>[{}]<|/tool_call|>",
    "without the marker": "[{}]",
    "without the brackets": "<|tool_call|>{}<|/tool_call|>",
    "after a space": "<|tool_call|> [{}]",
    "after words": "<|tool_call|>Sure: [{}]",
}
BOOK = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "minLength": 2},
        "nights": {"type": "integer", "minimum": 1, "maximum": 30},
        "room": {"enum": ["single", "double", 1]},
        "guests": {"type": "array", "items": {"$ref": "#/$defs/guest"}, "maxItems": 2},
        "from": {"type": "string", "format": "date"},
        "pay": {"anyOf": [{"type": "null"}, {"const": "card"}]},
    },
    "required": ["city"],
    "additionalProperties": False,
    "$defs": {"guest": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
}
FITS = [
    {"city": "Oslo"},
    {"nights": 30, "city": "Oslo"},  # not in the schema's order
    {"city": "Oslo", "nights": 2.0, "room": 1, "guests": [{"name": "Ada", "age": 36}], "from": "2028-02-29", "pay": None},
]
DOES_NOT_FIT = [
    {},
    {"town": "Oslo"},
    {"city": 5},
    {"city": "O"},
    {"city": "Oslo", "unit": "kelvin"},
    {"city": "Oslo", "nights": "2"},
    {"city": "Oslo", "nights": 2.5},
    {"city": "Oslo", "nights": 31},
    {"city": "Oslo", "nights": True},
    {"city": "Oslo", "room": "suite"},
    {"city": "Oslo", "room": True},
    {"city": "Oslo", "guests": [{"name": "Ada"}, {}]},
    {"city": "Oslo", "guests": [{"name": "Ada"}] * 3},
    {"city": "Oslo", "from": "2027-02-29"},
    {"city": "Oslo", "pay": "cash"},
]


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("written", WRITTEN)
def test_only_calls_that_match_the_parameters_reach_the_client(scripted, written, strict):
    engine, client = scripted
    tools = [TIME, {"type": "function", "function": {"name": "book", "parameters": BOOK, "strict": strict}}]
    for arguments in FITS + DOES_NOT_FIT:
        for sent in (arguments, json.dumps(arguments)):  # as an object, and as the text of one
            engine.reply = [WRITTEN[written].replace("{}", json.dumps({"name": "book", "arguments": sent}))]
            choice = ask(client, tools=tools).choices[0]
            text, calls, reason = collect(ask(client, tools=tools, stream=True))
            wanted = [("book", arguments)] if arguments in FITS else []
            assert called(choice.message) == wanted == [(c["name"], json.loads(c["arguments"])) for c in calls], arguments
            assert choice.finish_reason == reason == ("tool_calls" if wanted else "stop")
            assert (choice.message.content or "") == text and "book" not in text


@pytest.mark.parametrize("choice", ["auto", "required"])
def test_an_argument_may_mention_the_close_marker(scripted, choice):
    engine, client = scripted
    for size in (1, 5, 1000):
        engine.reply = pieces_of(BARE.format(MENTION), size)
        text, calls, reason = collect(ask(client, tools=TOOLS, tool_choice=choice, stream=True))
        assert (text, [json.loads(c["arguments"]) for c in calls], reason) == ("", [{"city": "what does <|/tool_call|> mean?"}], "tool_calls")


@pytest.mark.parametrize("value", ["1" * 5000, "[" * 100_000], ids=["digits", "nesting"])
def test_json_that_python_does_not_read_is_a_broken_call(value):
    parser = ReplyParser(PHI, {"f": {}})
    reply = MARKED.format('{"name": "f", "arguments": {"x": ' + value + "}}") + "Sorry."
    assert [*parser.feed(reply), *parser.finish()] == [("text", "Sorry.")]


def test_a_function_without_parameters_takes_no_arguments(scripted):
    engine, client = scripted
    engine.reply = ['[{"name": "get_time", "arguments": {"zone": "UTC"}}, {"name": "get_time", "arguments": {}}]']
    assert called(ask(client, tools=TOOLS).choices[0].message) == [("get_time", {})]


@needs_tiny_model
def test_a_list_after_the_marker_is_always_held_to_the_grammar():
    """The words the grammar lets a model write instead of a call must not be a list the parser would take for one."""
    asked = plan(ChatCompletionRequest(messages=ASK, tools=[WEATHER]), lambda: PHI)
    grammar = asked.constraint.grammar.replace(PHI.open, '"@"').replace(PHI.close, '"@"')  # not tokens of this vocabulary
    with closing(GrammarTester()) as tester:
        for text in (f"@[{PARIS}]@", "@I can't do that [1].", "@ \n Sorry.", "@", "@ "):
            assert tester.accepts(grammar, text), text
        bad = '{"name": "get_weather", "arguments": {"town": 5}}'
        for text in (f"@[{bad}]@", f"@ [{bad}]", f"@\n\n[{bad}]", f"@{bad}", f"@ {bad}"):
            assert not tester.accepts(grammar, text), text


def test_text_is_not_held_back_longer_than_needed():
    parser = ReplyParser(PHI, {"f": {}})
    assert list(parser.feed("Hi [")) == [("text", "Hi ")]
    assert list(parser.feed("1] <")) == [("text", "[1] ")]
    assert list(parser.feed("b> [{")) == [("text", "<b> ")]
    assert list(parser.feed('"name": "g')) == [("text", '[{"name": "g')]


def test_a_call_is_passed_on_as_soon_as_it_is_complete():
    parser = ReplyParser(PHI, {"get_weather": WEATHER["function"]["parameters"]})
    assert list(parser.feed(f"[{PARIS[:-1]}")) == []
    assert list(parser.feed("}")) == [("call", ("get_weather", '{"city": "Paris"}'))]
    assert list(parser.feed(f", {OSLO}")) == [("call", ("get_weather", '{"city": "Oslo", "unit": "celsius"}'))]


def test_qwen_format():
    parser = ReplyParser(HERMES, {"get_weather": WEATHER["function"]["parameters"]})
    reply = f"<think>\n\n</think>\n\n<tool_call>\n{PARIS}\n</tool_call>\n<tool_call>\n{OSLO}\n</tool_call>"
    found = [event for piece in pieces_of(reply, 2) for event in parser.feed(piece)] + list(parser.finish())
    assert "".join(payload for kind, payload in found if kind == "text").rstrip() == "<think>\n\n</think>"
    assert [json.loads(payload[1])["city"] for kind, payload in found if kind == "call"] == ["Paris", "Oslo"]


def test_max_tokens_in_a_call_is_length_and_keeps_the_complete_ones():
    reply = pieces_of(MARKED.format(f"{PARIS}, {OSLO}"))
    for engine_stops_at, calls in ((8, []), (30, [("get_weather", {"city": "Paris"})])):
        with serving(Scripted(reply)) as client:
            choice = ask(client, tools=TOOLS, max_tokens=engine_stops_at).choices[0]
            assert (called(choice.message), choice.finish_reason) == (calls, "length")
            text, parts, reason = collect(ask(client, tools=TOOLS, max_tokens=engine_stops_at, stream=True))
            assert (text, len(parts), reason) == ("", len(calls), "length")


def test_stream_chunks_have_openais_shape():
    with serving(Scripted(MARKED.format(f"{PARIS}, {OSLO}"))) as client:
        chunks = [chunk.model_dump(exclude_unset=True) for chunk in ask(client, tools=TOOLS, stream=True, stream_options={"include_usage": True})]
        assert ask(client, tools=TOOLS, tool_choice="required", stream=True).__next__().choices[0].delta.content is None
    first, *deltas, last, usage = chunks
    assert first["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    ids = [c["choices"][0]["delta"]["tool_calls"][0].pop("id") for c in deltas]
    assert all(i.startswith("call_") for i in ids) and len(set(ids)) == 2
    assert [c["choices"][0]["delta"] for c in deltas] == [
        {"tool_calls": [{"index": 0, "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
        {"tool_calls": [{"index": 1, "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Oslo", "unit": "celsius"}'}}]},
    ]
    assert (last["choices"][0]["delta"], last["choices"][0]["finish_reason"]) == ({}, "tool_calls")
    assert usage["choices"] == [] and usage["usage"]["completion_tokens"] > 0


def test_the_clients_own_helpers_work():
    """client.chat.completions.stream() and .parse(), which check more than create() does."""

    class Person(pydantic.BaseModel):
        name: str
        age: int

    with serving(Scripted(MARKED.format(PARIS))) as client:
        with client.chat.completions.stream(model="mock", messages=ASK, tools=[TIME, WEATHER]) as stream:
            kinds = [event.type for event in stream]
            final = stream.get_final_completion()
        assert "tool_calls.function.arguments.done" in kinds
        assert called(final.choices[0].message) == [("get_weather", {"city": "Paris"})]
    engine = Scripted('{"name": "Ada", "age": 36}')
    with serving(engine) as client:
        parsed = client.chat.completions.parse(model="mock", messages=ASK, response_format=Person)
        assert parsed.choices[0].message.parsed == Person(name="Ada", age=36)
    assert check_grammar(engine.asked[0][1].constraint.grammar)


# --- what the engine is asked ---


def test_a_round_trip_reaches_the_engine_in_the_models_format():
    engine = Scripted("It is 7 degrees.")
    messages = [
        {"role": "system", "content": "Be brief."},
        *ASK,
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}},
                {"id": "b", "type": "function", "function": {"name": "get_time", "arguments": ""}},
            ],
        },
        {"role": "tool", "tool_call_id": "b", "content": "noon"},
        {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "7 C"}]},
    ]
    with serving(engine) as client:
        assert ask(client, messages=messages, tools=TOOLS).choices[0].message.content == "It is 7 degrees."
        ask(client, messages=messages)  # the results without the tools
        ask(client, tools=TOOLS)
    sent, params = engine.asked[0]
    tools = sent[0].pop("tools")
    assert json.loads(tools) == [WEATHER["function"], TIME["function"]]
    turns = [
        {"role": "system", "content": "Be brief."},
        *ASK,
        {"role": "assistant", "content": f'<|tool_call|>[{PARIS}, {{"name": "get_time", "arguments": {{}}}}]<|/tool_call|>'},
        {"role": "tool", "content": "7 C"},  # in the order of the calls
        {"role": "tool", "content": "noon"},
    ]
    assert sent == turns
    assert params.constraint.trigger == "<|tool_call|>"

    sent, params = engine.asked[1]
    assert sent == turns
    assert params.constraint == Constraint(banned=("<|tool_call|>",))

    sent, _ = engine.asked[2]
    assert sent[0]["role"] == "system" and json.loads(sent[0]["tools"]) and sent[1:] == ASK


def test_plain_requests_are_not_constrained():
    engine = Scripted("Hi.")
    with serving(engine) as client:
        ask(client)
        ask(client, tools=[], response_format={"type": "text"}, tool_choice="none")
        ask(client, messages=[{"role": "developer", "content": "x"}, *ASK])
    assert [params.constraint for _, params in engine.asked] == [None] * 3
    assert engine.asked[0][0] == ASK
    assert engine.asked[2][0] == [{"role": "system", "content": "x"}, *ASK]


def test_tool_choice_and_parallel_tool_calls_decide_the_grammar():
    engine = Scripted(MARKED.format(f"{PARIS}, {OSLO}"))
    named = {"type": "function", "function": {"name": "get_weather"}}
    with serving(engine) as client:
        none = ask(client, tools=TOOLS, tool_choice="none")
        required = ask(client, tools=TOOLS, tool_choice="required")
        one = ask(client, tools=TOOLS, tool_choice=named)
        single = ask(client, tools=TOOLS, parallel_tool_calls=False)
    assert none.choices[0].message.tool_calls is None
    assert [len(r.choices[0].message.tool_calls) for r in (required, one, single)] == [2, 1, 1]
    sent, constraints = zip(*[(messages, params.constraint) for messages, params in engine.asked])
    assert not any("tools" in m for m in sent[0]) and constraints[0] == Constraint(banned=("<|tool_call|>",))
    assert [c.trigger for c in constraints[1:]] == [None, None, "<|tool_call|>"]
    assert "get_time" in constraints[1].grammar and "get_time" not in constraints[2].grammar
    assert all("get_time" in m[0]["tools"] for m in sent[1:])


def test_the_model_is_shown_the_response_schema():
    engine = Scripted("{}")
    wanted = {"type": "json_schema", "json_schema": {"name": "person", "schema": PERSON}}
    with serving(engine) as client:
        ask(client, response_format=wanted)
        ask(client, response_format={"type": "json_object"})
        ask(client, response_format=wanted, tools=TOOLS)
    assert json.dumps(PERSON) in engine.asked[0][0][0]["content"]
    assert engine.asked[1][0] == ASK and engine.asked[1][1].constraint.grammar.startswith("root ::= object\n")
    both = engine.asked[2][1].constraint
    assert both.trigger is None and "<|tool_call|>" in both.grammar


SCORES = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {"name": {"type": "string"}, "score": {"type": "integer"}, "arguments": {"type": "object"}},
        "required": ["name"],
    },
}


@pytest.mark.parametrize(
    "reply",
    [
        '[{"name": "get_weather", "score": 1}]',
        '[{"name": "get_weather", "arguments": {"city": "Paris"}}]',  # only the marker makes it a call
        '[{"name": "get_weather", "arguments": {"city": "<|tool_call|>[{<|/tool_call|>"}}]',
        '[{"name": "<|tool_call|>"}, {"name": "get_weather", "score": 2}]',
        "[]",
    ],
)
def test_a_json_reply_is_never_taken_for_a_call(scripted, reply):
    engine, client = scripted
    wanted = {"type": "json_schema", "json_schema": {"name": "scores", "schema": SCORES}}
    for size in (1, 7, 1000):
        engine.reply = pieces_of(reply, size)
        choice = ask(client, tools=TOOLS, response_format=wanted).choices[0]
        assert (choice.message.content, choice.message.tool_calls, choice.finish_reason) == (reply, None, "stop")
        assert collect(ask(client, tools=TOOLS, response_format=wanted, stream=True)) == (reply, [], "stop")
        engine.reply = pieces_of(MARKED.format(f"{PARIS}, {OSLO}"), size)
        choice = ask(client, tools=TOOLS, response_format=wanted).choices[0]
        assert choice.message.content is None and choice.finish_reason == "tool_calls"
        assert [name for name, _ in called(choice.message)] == ["get_weather"] * 2


def test_the_engines_spell_out_the_markers_where_they_tell_a_call_from_json():
    engine = Scripted("{}")
    with serving(engine) as client:
        ask(client, response_format={"type": "json_object"}, tools=TOOLS)
        ask(client, tools=TOOLS)
        ask(client, tools=TOOLS, tool_choice="required")
        ask(client, response_format={"type": "json_object"})
    assert [params.constraint.spelled for _, params in engine.asked] == [True, False, False, False]


# --- requests that are refused ---


def tool(parameters, **more):
    return {"type": "function", "function": {"name": "f", "parameters": parameters, **more}}


def result(call_id):
    return {"role": "tool", "tool_call_id": call_id, "content": "x"}


CALLED = {"role": "assistant", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
PATTERN = {"type": "object", "properties": {"x": {"type": "string", "pattern": "a"}}, "required": ["x"]}
BAD_REQUESTS = [
    ({"messages": [{"role": "user", "content": [{"type": "text", "text": "What is this?"}, IMAGE]}]}, "messages.0.content", "text only"),
    ({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": PATTERN}}}, "response_format.json_schema.schema", "/properties/x/pattern"),
    ({"response_format": {"type": "json_schema"}}, "response_format", "json_schema"),
    ({"response_format": {"type": "xml"}}, "response_format.type", "json_object"),
    ({"response_format": {"type": "json_object"}, "stop": ["}"]}, "stop", "cannot be combined"),
    ({"tools": TOOLS, "tool_choice": "required", "stop": ["}"]}, "stop", "cannot be combined"),
    ({"tools": [WEATHER, tool(PATTERN, strict=True)]}, "tools.1.function.parameters", "pattern"),
    ({"tools": [WEATHER, tool(PATTERN, strict=True)], "tool_choice": {"type": "function", "function": {"name": "f"}}}, "tools.1.function.parameters", "pattern"),
    ({"tools": [tool({"type": "string"})]}, "tools.0.function.parameters", "type 'object'"),
    ({"tools": [tool({"type": "object", "properties": 3}, strict=True)]}, "tools.0.function.parameters", "properties"),
    ({"tools": [WEATHER, WEATHER]}, "tools", "same name"),
    ({"tools": [{"type": "function", "function": {"name": "no spaces"}}]}, "tools.0.function.name", "pattern"),
    ({"tools": [{"type": "custom", "custom": {"name": "x"}}]}, "tools.0.type", "function"),
    ({"tools": TOOLS, "tool_choice": "any"}, "tool_choice", "required"),
    ({"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "nope"}}}, "tool_choice", "nope"),
    ({"tool_choice": "required"}, "tool_choice", "only allowed"),
    ({"functions": [{"name": "f"}]}, "functions", "not supported"),
    ({"messages": [*ASK, result("a")]}, "messages", "'a'"),
    ({"messages": [*ASK, CALLED, *ASK]}, "messages", "no 'tool' message"),
    ({"messages": [*ASK, CALLED]}, "messages", "no 'tool' message"),
    ({"messages": [*ASK, CALLED, result("a"), result("a")]}, "messages", "'a'"),
    ({"messages": [{"role": "user"}]}, "messages.0", "content"),
    ({"messages": [{"role": "tool", "content": "x"}]}, "messages.0", "tool_call_id"),
    ({"messages": [{**CALLED, "role": "user"}]}, "messages.0", "assistant"),
]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("body, param, words", BAD_REQUESTS)
def test_bad_requests_are_400_and_say_why(scripted, body, param, words, stream):
    _, client = scripted
    with pytest.raises(openai.BadRequestError) as caught:
        ask(client, stream=stream, **body)
    assert caught.value.param == param
    assert words in caught.value.body["message"]


@pytest.mark.parametrize("strict", [True, False])
def test_a_schema_that_takes_too_long_to_compile_is_a_400(scripted, strict):
    _, client = scripted
    schema = {"type": "object", "properties": {"x": {"oneOf": [{"const": i} for i in range(3000)]}}}
    wanted = {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}
    for body, param in (
        ({"tools": [WEATHER, tool(schema, strict=strict)]}, "tools.1.function.parameters"),
        ({"response_format": wanted}, "response_format.json_schema.schema"),
    ):
        with pytest.raises(openai.BadRequestError, match="too much work") as caught:
            ask(client, **body)
        assert (caught.value.param, caught.value.code) == (param, "invalid_schema")


def test_a_tool_that_is_not_strict_may_have_parameters_we_cannot_enforce(scripted):
    engine, client = scripted
    engine.reply = [MARKED.format('{"name": "f", "arguments": {"x": "b"}}')]
    assert called(ask(client, tools=[tool(PATTERN)]).choices[0].message) == [("f", {"x": "b"})]


def test_a_schema_may_contain_the_text_of_a_marker(scripted):
    engine, client = scripted
    engine.reply = ["Hi."]
    parameters = {"type": "object", "properties": {"<|tool_call|>": {"enum": ["<|/tool_call|>"]}}}
    for choice in ("auto", "required"):
        assert ask(client, tools=[tool(parameters, strict=True)], tool_choice=choice).choices[0].message.content == "Hi."


# --- disconnects, and several requests at once ---


def metrics(client) -> dict:
    return httpx.get(str(client.base_url).replace("/v1/", "/metrics")).json()


def wait_for(condition, timeout_s=3.0):
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting"
        time.sleep(0.01)


@pytest.mark.parametrize("batched", [False, True])
def test_a_client_that_leaves_inside_a_call_frees_the_engine(batched):
    long_call = f'[{PARIS}, {{"name": "get_weather", "arguments": {{"city": "{"x" * 3000}"}}}}]'
    if batched:
        engine = BatchedEngine(ScriptedBatch(1, token_delay_s=0.002), "mock", 4096)
        ask_long = {"messages": [{"role": "user", "content": long_call}]}
    else:
        engine = Scripted(pieces_of(long_call, 1), token_delay_s=0.002)
        ask_long = {}
    with serving(engine) as client:
        stream = ask(client, tools=TOOLS, stream=True, **ask_long)
        for chunk in stream:
            if chunk.choices[0].delta.tool_calls:
                break
        assert metrics(client)["requests_active"] == 1
        stream.close()
        wait_for(lambda: metrics(client)["requests_active"] == 0)
        assert metrics(client)["requests_cancelled"] == 1
        assert ask(client, max_tokens=2, messages=[{"role": "user", "content": "ab"}]).choices[0].finish_reason == "length" or batched

        with pytest.raises(openai.APITimeoutError):  # and without streaming
            ask(client, tools=TOOLS, timeout=0.2, **ask_long)
        wait_for(lambda: metrics(client)["requests_cancelled"] == 2 and metrics(client)["requests_active"] == 0)


@pytest.mark.parametrize("static", [False, True])
def test_requests_with_different_grammars_share_a_batch(static):
    llm = ScriptedBatch(4, token_delay_s=0.002)
    person = '{"name": "Ada", "age": 36}'
    schema = {"type": "json_schema", "json_schema": {"name": "p", "schema": PERSON}}
    requests = [
        ({"tools": TOOLS}, BARE.format(f"{PARIS}, {OSLO}")),
        ({"tools": TOOLS, "tool_choice": "required"}, BARE.format(OSLO)),
        ({"response_format": schema}, person),
        ({}, BARE.format(PARIS)),  # no tools: this is just text
    ]
    seen = []
    llm.set_sampler = lambda seq, t, p, s, constraint=None: seen.append(constraint)
    results = [None] * 4
    with serving(BatchedEngine(llm, "mock", 4096, static=static)) as client:

        def run(i):
            body, script = requests[i]
            results[i] = collect(ask(client, messages=[{"role": "user", "content": script}], stream=True, **body))

        threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert [(text, len(calls), reason) for text, calls, reason in results] == [
        ("", 2, "tool_calls"),
        ("", 1, "tool_calls"),
        (person, 0, "stop"),
        (requests[3][1], 0, "stop"),
    ]
    assert static or llm.together > 1
    assert seen.count(None) == 1 and len({c.grammar for c in seen if c}) == 3


class RefusesConstraints(ScriptedBatch):
    def set_sampler(self, seq, temperature, top_p, seed, constraint=None):
        if constraint is not None:
            raise ValueError("llama.cpp does not accept the request's grammar")


@pytest.mark.parametrize("prefill_chunk", [0, 4])
def test_a_sampler_that_cannot_be_built_costs_only_its_own_request(prefill_chunk):
    engine = BatchedEngine(RefusesConstraints(2, token_delay_s=0.002), "mock", 4096, prefill_chunk=prefill_chunk)
    with serving(engine) as client:
        running = ask(client, messages=[{"role": "user", "content": "x" * 200}], stream=True)
        next(running)
        with pytest.raises(openai.InternalServerError):
            ask(client, response_format={"type": "json_object"})
        assert collect(running)[2] == "stop"
        assert ask(client, messages=[{"role": "user", "content": "ab"}]).choices[0].message.content == "ab"


# --- the real thing, on the tiny model and the CPU ---

ON_CPU = Config(model_path=str(TINY), n_ctx=1024, n_gpu_layers=0, max_seqs=4)


@pytest.fixture(scope="module", params=["sequential", "continuous", "static", "chunked"])
def tiny_served(request):
    if not TINY.exists():
        pytest.skip(f"models/{TINY.name} is missing")
    if request.param == "sequential":
        engine = LlamaEngine(ON_CPU)
    else:
        config = Config(**{**ON_CPU.__dict__, "n_ctx": 4096})
        chunk = 32 if request.param == "chunked" else 0
        engine = BatchedEngine(BatchedLlama(config, 4), "tiny", 1024, static=request.param == "static", prefill_chunk=chunk)
    with serving(engine, ON_CPU) as client:
        yield engine, client


@pytest.fixture(scope="module")
def tiny(tiny_served):
    return tiny_served[1]


@needs_tiny_model
def test_formats_are_read_from_the_model_file():
    assert format_of_model(str(TINY)) == HERMES
    assert format_of("{{ '<|tool|>' }}") == PHI
    assert format_of("{{ messages }}") is None


@pytest.mark.parametrize("temperature", [0, 1.5])
def test_tiny_json_schema(tiny, temperature):
    schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string", "minLength": 3, "maxLength": 30},
            "year": {"type": "integer", "minimum": 1900, "maximum": 2030},
            "score": {"type": "number", "minimum": 0, "maximum": 1},
            "genres": {"type": "array", "items": {"enum": ["drama", "comedy", "war"]}, "minItems": 1, "maxItems": 2},
            "sequel": {"anyOf": [{"type": "null"}, {"type": "string", "maxLength": 20}]},
        },
        "required": ["title", "year", "score", "genres", "sequel"],
        "additionalProperties": False,
    }
    wanted = {"type": "json_schema", "json_schema": {"name": "film", "schema": schema}}
    reply = ask(
        tiny,
        messages=[{"role": "user", "content": "Describe a film as JSON."}],
        response_format=wanted,
        temperature=temperature,
        seed=1,
        max_tokens=250,
    ).choices[0]
    assert reply.finish_reason == "stop"
    assert matches(strict_loads(reply.message.content), schema), reply.message.content


def test_tiny_json_object_and_length(tiny):
    body = {"messages": [{"role": "user", "content": "Give me a JSON object about Rome."}], "response_format": {"type": "json_object"}}
    cut = ask(tiny, max_tokens=6, temperature=0, **body).choices[0]
    assert cut.finish_reason == "length" and cut.message.content.startswith("{")
    reply = ask(tiny, max_tokens=150, temperature=1, seed=2, **body).choices[0]
    assert reply.finish_reason == "length" or isinstance(strict_loads(reply.message.content), dict)


def test_tiny_tool_calls(tiny):
    named = {"type": "function", "function": {"name": "get_time"}}
    for choice, temperature in (("required", 2), (named, 1)):
        reply = ask(tiny, tools=TOOLS, tool_choice=choice, temperature=temperature, seed=1, max_tokens=80, parallel_tool_calls=False).choices[0]
        assert reply.finish_reason == "tool_calls" and reply.message.content is None
        for name, arguments in called(reply.message):
            if name == "get_time":
                assert arguments == {}
            else:
                assert matches(arguments, WEATHER["function"]["parameters"])
        assert choice == "required" or called(reply.message) == [("get_time", {})]

    text, calls, reason = collect(ask(tiny, tools=TOOLS, temperature=0, max_tokens=400, stream=True))
    assert reason == "tool_calls" and calls[0]["name"] == "get_weather" and "Paris" in calls[0]["arguments"]
    assert "tool_call" not in text.partition("</think>")[2]


def test_tiny_different_grammars_at_once(tiny):
    """What each request gets does not depend on the others: as different as they can be, and all together."""

    def digits(n):
        return {"type": "json_schema", "json_schema": {"name": "d", "schema": {"type": "array", "items": {"const": n}, "minItems": 6, "maxItems": 6}}}

    async def run():
        async with openai.AsyncOpenAI(base_url=tiny.base_url, api_key="unused", max_retries=0) as client:

            async def one(**body):
                return (await client.chat.completions.create(model="tiny", messages=ASK, temperature=1, max_tokens=40, **body)).choices[0]

            return await asyncio.gather(
                *(one(response_format=digits(n)) for n in range(3)),
                one(tools=TOOLS, tool_choice="required", parallel_tool_calls=False),
                one(),
            )

    *arrays, call, free = asyncio.run(run())
    assert [json.loads(a.message.content) for a in arrays] == [[n] * 6 for n in range(3)]
    assert called(call.message)
    assert free.message.content and free.message.tool_calls is None


def test_tiny_control_tokens_have_text_only_where_it_is_asked_for(tiny_served):
    """Phi-4-mini's markers are control tokens. This model has others."""
    engine, _ = tiny_served

    async def reply(spelled):
        constraint = Constraint('root ::= <|fim_prefix|> "a" <|fim_suffix|>', markers=("<|fim_prefix|>", "<|fim_suffix|>"), spelled=spelled)
        params = GenParams(max_tokens=20, temperature=0.0, constraint=constraint)
        if isinstance(engine, LlamaEngine):
            events = list(engine.generate_stream(ASK, params))
        else:
            generation = engine.start(ASK, params)
            events = [event async for event in generation.events()]
            await generation.finished  # the engine still reports to this loop, which is about to close
        return "".join(payload for kind, payload in events if kind == "delta")

    assert asyncio.run(reply(True)) == "<|fim_prefix|>a<|fim_suffix|>"
    assert asyncio.run(reply(False)) == "a"


@needs_tiny_model
def test_the_shortlist_does_not_change_what_is_sampled(monkeypatch):
    """A constrained reply is the same whether the grammar saw the likeliest tokens first or all of them."""
    from server import constraints

    constraint = Constraint(compile_schema(PERSON))
    engine = LlamaEngine(ON_CPU)
    engine.load()
    replies = {}
    for shortlist in (constraints.SHORTLIST, 10**9):
        monkeypatch.setattr(constraints, "SHORTLIST", shortlist)
        replies[shortlist] = [
            "".join(
                payload
                for kind, payload in engine.generate_stream(
                    [{"role": "user", "content": "Invent a person."}],
                    GenParams(max_tokens=60, temperature=temperature, top_p=top_p, seed=seed, constraint=constraint),
                )
                if kind == "delta"
            )
            for seed, temperature, top_p in ((1, 0.0, 1.0), (2, 1.0, 1.0), (3, 1.0, 0.8), (4, 1.8, 1.0))
        ]
    first, second = replies.values()
    assert first == second


@needs_tiny_model
def test_a_token_against_the_grammar_ends_the_reply_not_the_process():
    import llama_cpp

    from server.constraints import Vocab

    llm = BatchedLlama(Config(model_path=str(TINY), n_ctx=512, n_gpu_layers=0), 1)
    llm.load()
    with closing(llm):
        sampler = Vocab(llama_cpp, llm._vocab).sampler(Constraint('root ::= "a"'))
        llama_cpp.llama_sampler_accept(sampler, 5)  # not an "a": llama.cpp itself would abort
        data = (llama_cpp.llama_token_data * llm._n_vocab)(*[(i, 0.0, 0.0) for i in range(llm._n_vocab)])
        candidates = llama_cpp.llama_token_data_array(data, llm._n_vocab, -1, False)
        import ctypes

        llama_cpp.llama_sampler_apply(sampler, ctypes.byref(candidates))
        assert all(llm.is_eog(data[i].id) for i in range(candidates.size)) and candidates.size
        llama_cpp.llama_sampler_free(sampler)
        with pytest.raises(ValueError, match="grammar"):
            llm.set_sampler(0, 0.0, 1.0, None, Constraint("root ::= nope"))
        with pytest.raises(ValueError, match="single token"):
            llm.set_sampler(0, 0.0, 1.0, None, Constraint('root ::= "a"', trigger="two tokens"))
