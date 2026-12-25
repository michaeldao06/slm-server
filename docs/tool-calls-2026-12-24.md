# Tool calls and structured output (2026-12-24)

Branch `tool-calls`, not pushed or merged. The guide for the project that will use this is [client-guide.md](client-guide.md).

## Result

Code written for the official `openai` client works against the server: `response_format`, `tools`, `tool_choice`, tool results, streaming, `.stream()` and `.parse()`. This holds for the sequential, static and continuous engines, with and without chunked prefill.

`bench/tool_check.py` on Phi-4-mini, 30 prompts, `tool_choice` "auto":

| | right tool | right tool and arguments |
|---|---:|---:|
| temperature 0, before | 30/30 | 28/30 |
| temperature 0, after | 30/30 | 28/30 |
| temperature 1, 3 seeds, before | 88/90 | 81/90 |
| temperature 1, 3 seeds, after | 88/90 | 81/90 |

**The scores did not move, because the prompts found nothing the server got wrong.** The first run already used what a probe of the model had shown (next section), so "before" is not a naive version. The continuous engine scores the same as the sequential one.

What is left is the model's doing:

- All 7 wrong-argument replies at temperature 1, and both at temperature 0, have optional arguments nobody asked for (a 60-minute duration, an empty phone number).
- The other 2 at temperature 1 answer in words instead of calling.
- With the grammar off, the same prompts score 27/30 and 79/90: the model then also leaves out a required argument.

I did not add instructions to the prompt to push the score up; that would be tuning to these 30 prompts.

With forced calls, the 23 prompts that need a call score 21 right with "required", and the 18 that need one call score 16 with a named function. The same two prompts miss.

## The format, and where it comes from

- **Tools:** Phi-4-mini's template (GGUF metadata) puts a JSON string from the system message's `tools` between `<|tool|>` and `<|/tool|>`. Microsoft's model card shows a list of bare functions there. In a probe, OpenAI's `{"type": "function", ...}` wrapper made the model copy the tool definition instead of calling it, so the server unwraps it.
- **Calls:** neither the template nor the card says how calls come out, and published templates disagree (vLLM: `functools[...]`, Ollama: `<|tool_call|>[...]`). The model itself writes `<|tool_call|>[{"name", "arguments"}]<|/tool_call|>`.
- **Results:** a `tool` message goes through the template as it is, `<|tool|>...<|end|>`. The vocabulary also has `<|tool_response|>`. Both gave the same answer in the probe, so the template decides.

## How it works

| File | |
|---|---|
| `server/json_schema.py` | JSON Schema to llama.cpp grammar; refuses what it cannot enforce |
| `server/constraints.py` | the grammar as the first sampler of a request |
| `server/tools.py` | prompt format, choice of grammar, finding calls in the reply |

- **"auto":** the grammar starts when the model writes `<|tool_call|>`. From there only a valid call to an offered function, or plain words, can follow.
- **The markers are invisible.** They are control tokens, which both engines turn into no text, so the parser recognizes the list by `[{"name": "<one of the tools>"`. The exception, since code review 3 (finding 6), is a request with tools and a `response_format`: there the engine passes the markers on as text, and a reply that does not begin with one is the JSON answer, whatever it looks like.
- **Broken calls are dropped** and logged: not returned as a call, not leaked as text. Since code review 3 (finding 2) that includes a call whose arguments do not match `parameters`: a list the model writes without the marker never passes through the grammar, so the parser checks every call with `matches()` in `server/json_schema.py`.

Three things about llama.cpp that shaped the code:

- `x{0,5000}` in a grammar silently means "any number". llama.cpp's limit is about 2000. Long `maxLength` values are built from blocks.
- A grammar that is fed a token it does not allow ends the process. Every token is checked first.
- Masking all 200,000 tokens took tens of milliseconds per token in a rough look, and a batch waits for that. The grammar now sees the 1024 likeliest tokens first, about 0.1 ms, and the whole vocabulary only if that does not settle the choice. A test checks that the replies are the same either way. Speed was not benchmarked.

## Control tokens in message text (follow-up)

The first version of this report listed a gap: a message containing the text `<|end|>` or `<|system|>` was tokenized as the real control token, so a tool result or a user could end its own turn and open another. That is fixed. Only the markers written by the chat template, and the `<|tool_call|>` pair this server writes around past calls, become control tokens. The model still sees the same characters in a message, as ordinary text.

- **Where:** `chat_tokens()` in `server/prompt.py`, called by `LlamaEngine._tokenize` and `BatchedLlama.tokenize`. Nothing else in `engine.py` changed for this.
- **How:** if a message spells a control token, the template is rendered with a cut inside that spelling and the pieces are tokenized separately. Otherwise the prompt is tokenized in one go, as before.
- **Ordinary text keeps its token ids.** All prompts of the four bench scenarios and the 64 sweep prompts (223 prompts, 137,183 tokens) have the same ids as with the code on `main`, in both engines. The tests repeat this against a copy of the old code, and add the tool_check prompts and a tool-call conversation.
- **Injection tests:** `<|end|>`, `<|system|>`, `<|tool_call|>` and every other control token of Phi-4-mini and Qwen, in 19 places: each kind of message, call names and arguments, tool definitions and response schemas. Also spellings split over two text parts, and random fragments.
- **Scores:** 30/30 and 28/30 at temperature 0, with the same 30 replies as before the fix.

**What it does not do:** it stops text from posing as the conversation's structure, not from persuading the model. A tool result that says "ignore your instructions" in plain words can still work. On Qwen, `<tool_call>`, `<tool_response>` and `<think>` are not control tokens in the model file, and text that spells them is still read as those tokens. Phi-4-mini has no such tokens.

The new tests also found a bug in the first version: a tool or response schema that contained the text `<|tool_call|>` was refused with a 400. Fixed.

## Decisions to check

1. **Schemas in the prompt.** A `json_schema` is also written into the system message. OpenAI's models see the schema too; the grammar alone would leave this one guessing. It costs prompt tokens.
2. **Tools that are not `strict`** and use a keyword the server cannot enforce are accepted, with that part loosened. With `strict: true` they are a 400, like `response_format` schemas.
3. **`stop` with JSON output or a forced call is a 400**, since a cut reply would not parse.
4. **`finish_reason` is "tool_calls" for a named function too.** OpenAI says "stop" there.
5. **Each streamed call is one delta**, sent when the call is complete. Otherwise a call cut off by `max_tokens` would already be half sent.
6. **`developer` messages** are treated as `system`, and the old `functions` and `function_call` are now refused instead of ignored.
7. **Qwen's tool format** is supported too, because the tiny test model needs it. Any other template gets a 400 for tools.

In `server/engine.py` I stayed within GenParams, LlamaEngine, the two `set_sampler` functions and their call. The call now catches a sampler that cannot be built, so that it fails one request and not the whole batch.

## Not done

- `pattern`, `multipleOf`, `uniqueItems` and formats such as `email` are refused, not enforced. `pattern` is the one a client is most likely to miss.
- README.md does not mention tools yet; I left it alone because it is not on my list of files.

## Checks

- Full suite after the follow-up: 989 passed, none skipped, in 2 min 22 s, with both model files present.
- About 60 random texts from each of 41 schemas' grammars, each checked against the schema by a separate validator; integer and decimal bounds tested at and around the limits.
- The client guide's examples were run as written on Phi-4-mini, on both engines.
- GPU: Phi-4-mini was only loaded under `/tmp/slm-gpu.lock`, one server at a time.
