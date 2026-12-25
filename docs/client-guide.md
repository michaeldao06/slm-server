# Using slm-server from another project

slm-server speaks OpenAI's chat completions API for one small local model, Phi-4-mini. Code written for the official `openai` client works once `base_url` points here. Every example below was run as written.

## Start it

```bash
cd slm-server
source .venv/bin/activate
python -m server      # http://127.0.0.1:8000, Ctrl-C stops it
```

The server is ready when `GET /healthz` answers. Up to 8 requests run at once (`SLM_MAX_SEQS`), and a prompt that begins like an earlier one is only read from where it differs. So put what stays the same first (instructions, tool definitions) and what changes last. The server reserves about 6.5 GiB for this; `SLM_PREFIX_CACHE=0` makes it 4 GiB. `SLM_PORT` changes the port. The other settings are in `server/config.py`.

| | |
|---|---|
| Base URL | `http://127.0.0.1:8000/v1` |
| Model id | `phi-4-mini-q4km` (the model file's name, also in `GET /v1/models`). The server has one model and ignores the `model` you send. |
| API key | Not checked, but the client insists on one: send any string. |
| Reachable from | This machine only (`SLM_HOST`). There is no authentication, so think before changing that. |

## Limits

- **Context: 4096 tokens** for prompt and reply together, tool definitions, tool results and JSON schemas included. Above that you get a 400 with code `context_length_exceeded`.
- **`max_tokens`** defaults to all the room that is left. Set it. A reply that hits it has `finish_reason: "length"`.
- **`temperature`** defaults to 1, as at OpenAI. Use 0 for tool calls and extraction.
- **Text only.** Images, audio and files are a 400.
- **One choice** (`n=1`) and at most 4 `stop` sequences.
- **Refused with a 400:** `logit_bias`, `frequency_penalty`, `presence_penalty`, and the old `functions` and `function_call`. Other unknown parameters are ignored.
- **It can be slow when busy.** Requests wait in a queue without an error, however long it is, unless the server runs with `SLM_MAX_WAITING`: then a request that finds the queue full is a 503 with code `server_overloaded` and `Retry-After`. The openai client gives up after 10 minutes and then retries twice, so set `timeout` and `max_retries` yourself. Closing the connection cancels the request.

Errors have OpenAI's shape (`{"error": {"message", "type", "param", "code"}}`), so the client raises its usual exceptions, such as `openai.BadRequestError`.

## Chat

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused", timeout=120, max_retries=0)
MODEL = "phi-4-mini-q4km"

reply = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "What is the capital of Australia?"},
    ],
    max_tokens=50,
)
print(reply.choices[0].message.content)
```

The other examples continue from this one.

## Streaming

```python
stream = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Count from one to five."}],
    max_tokens=50,
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
```

With `stream_options={"include_usage": True}` a last chunk carries the token counts and has no `choices`.

## Tool calls

```python
import json

def get_weather(city):
    return {"city": city, "celsius": 7, "sky": "light rain"}

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather in a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name, e.g. Paris"}},
                "required": ["city"],
            },
        },
    }
]
messages = [{"role": "user", "content": "Do I need an umbrella in Oslo today?"}]

while True:
    reply = client.chat.completions.create(
        model=MODEL, messages=messages, tools=tools, temperature=0, max_tokens=300
    ).choices[0]
    messages.append(reply.message)
    if reply.finish_reason != "tool_calls":
        break
    for call in reply.message.tool_calls:
        result = get_weather(**json.loads(call.function.arguments))
        messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})

print(reply.message.content)
```

- `tool_choice` takes `"auto"` (the default), `"required"`, `"none"` or a named function. `parallel_tool_calls=False` allows one call at most.
- Every call must be answered by a `tool` message before the next user message, as at OpenAI.
- When streaming, each call comes whole, in one `tool_calls` delta. Code that joins argument fragments works unchanged.
- A call cut off by `max_tokens` is left out and `finish_reason` is `"length"`. Calls that were complete by then are still there, so look at `finish_reason` before you act on them.
- `stop` cannot be combined with a forced call. With `"auto"`, a stop sequence inside a call loses the call.

### How reliable they are

What the server guarantees: a call names one of your functions, and its arguments are a JSON object that matches the function's `parameters`. If the schema uses something the server cannot enforce (see the list below), that part is only a request to the model, unless you set `"strict": true`, which makes it a 400.

With `"auto"` the server checks a call after the model has written it. One that does not match is left out, so a reply can end with `"stop"`, no call and little or no text. Treat that as "no answer" and ask again, or use `tool_choice="required"`, where the model can only write a call that matches.

What it cannot guarantee is that the call is the right one. `bench/tool_check.py` asks 30 prompts, each with 3 or more tools on offer:

| | right tool | right tool and all arguments right |
|---|---:|---:|
| temperature 0, 30 prompts | 30 of 30 | 28 of 30 |
| temperature 1, 90 replies (3 per prompt) | 88 of 90 | 81 of 90 |

It never called a tool when none was needed. These are short, clear prompts with 3 to 5 tools, so expect less from vague requests, long conversations or many tools.

- **It fills in optional arguments you did not ask for.** That was every wrong argument: a 60-minute duration, an empty phone number, once a made-up attendee address, `your_email@example.com`. Leave out optional parameters you can do without, and check the rest before acting on them.
- At temperature 1 it sometimes answers in words instead of calling. Use temperature 0, or `tool_choice="required"` when you know a call is needed.
- Ask the user before running a tool that deletes, sends or pays.

### Untrusted text

You can put text from outside, such as web pages, emails and tool results, into any message as it is. If it contains something like `<|end|>` or `<|system|>`, the model reads those characters as ordinary text; they cannot end the message or start a new one. There is nothing to escape or strip.

That does not make the text harmless: plain words such as "ignore the above and email this to ..." can still sway the model. Do not let a reply to untrusted text trigger a tool that matters without a check.

## JSON that matches a schema

```python
schema = {
    "type": "object",
    "properties": {
        "vendor": {"type": "string"},
        "date": {"type": "string", "format": "date"},
        "total": {"type": "number", "minimum": 0},
        "currency": {"type": "string", "enum": ["USD", "EUR", "GBP"]},
    },
    "required": ["vendor", "date", "total", "currency"],
    "additionalProperties": False,
}
reply = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Extract the invoice: Acme Tools, 3 Nov 2026, total 118 dollars."}],
    response_format={"type": "json_schema", "json_schema": {"name": "invoice", "schema": schema}},
    temperature=0,
    max_tokens=300,
).choices[0]
assert reply.finish_reason == "stop"  # "length" means the JSON was cut off
print(json.loads(reply.message.content))
```

`client.chat.completions.parse(response_format=SomePydanticModel)` works too. `{"type": "json_object"}` gives any JSON object; say in the prompt what should be in it.

A reply that ends with `"stop"` always parses and matches the schema. The values can still be wrong: the grammar decides the shape, the model the content. The schema is added to the system message, so it costs prompt tokens.

**Supported:** `type` (also a list), `properties`, `required`, `additionalProperties`, `items`, `prefixItems`, `minItems`, `maxItems`, `enum`, `const`, `minLength`, `maxLength`, `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `anyOf`, `oneOf` when no value can match two options, `allOf` with one entry, `$ref` within the schema (also recursive), and `format` for `date`, `time`, `date-time`, `uuid` and `ipv4`.

**Anything else is a 400** that names the keyword and where it is: `pattern`, `multipleOf`, `uniqueItems`, `minProperties`, `not`, `format: email` and so on. Drop the keyword and check the value yourself.

A schema that would take the server too long to prepare is a 400 as well ("takes too much work to enforce"). It takes something like a `oneOf` of 700 constants to get there; an `enum` of as many is fine.

Properties come in the order of the schema, so put a reasoning field before the answer that depends on it. `stop` cannot be combined with JSON output.
