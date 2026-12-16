"""Engine interface, the llama.cpp and mock implementations, and the
thread-to-event-loop bridge the API consumes.

An engine's generate_stream() is a BLOCKING generator: it yields
("delta", text) events and finishes with one ("done", GenResult).

The batched path sits beside that one and is not served over HTTP yet:
BatchedLlama decodes several sequences per llama_decode(), and
generate_static() runs prompts through it with static batching.
"""

import abc
import asyncio
import codecs
import ctypes
import logging
import os
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass

from .config import Config
from .scheduler import StepResult

Message = dict  # {"role": str, "content": str}
Event = tuple  # ("delta", str) | ("done", GenResult)


@dataclass(frozen=True)
class GenParams:
    max_tokens: int
    temperature: float = 1.0
    top_p: float = 1.0
    stop: tuple[str, ...] = ()
    seed: int | None = None


@dataclass(frozen=True)
class GenResult:
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str  # "stop" | "length"


class EngineBase(abc.ABC):
    name: str
    model_id: str
    n_ctx: int

    @abc.abstractmethod
    def load(self) -> None: ...

    @abc.abstractmethod
    def count_tokens(self, messages: list[Message]) -> int:
        """Prompt length in tokens after the chat template is applied."""

    @abc.abstractmethod
    def generate_stream(
        self, messages: list[Message], params: GenParams
    ) -> Iterator[Event]: ...


class _StopMatcher:
    """Passes text through, holding back any tail that could be the start of
    a stop sequence until it either completes the match or is ruled out."""

    def __init__(self, stops: tuple[str, ...]) -> None:
        self._stops = stops
        self._held = ""

    def feed(self, text: str) -> tuple[str, bool]:
        """Returns (text safe to emit, whether a stop sequence was hit)."""
        buf = self._held + text
        hits = [i for i in (buf.find(s) for s in self._stops) if i != -1]
        if hits:
            self._held = ""
            return buf[: min(hits)], True
        hold = 0
        for stop in self._stops:
            for k in range(min(len(stop) - 1, len(buf)), hold, -1):
                if buf.endswith(stop[:k]):
                    hold = k
                    break
        self._held = buf[len(buf) - hold :]
        return buf[: len(buf) - hold], False

    def flush(self) -> str:
        held, self._held = self._held, ""
        return held


def _emit(pieces: Iterator[str], prompt_tokens: int, params: GenParams) -> Iterator[Event]:
    """Turn one-text-piece-per-token into delta/done events, applying stop
    sequences and max_tokens. `pieces` running out means the model ended its
    turn. completion_tokens counts every sampled token, including those that
    completed a stop sequence."""
    matcher = _StopMatcher(params.stop)
    n = 0
    finish = "stop"
    stopped = False
    with closing(pieces):
        for piece in pieces:
            n += 1
            text, stopped = matcher.feed(piece)
            if text:
                yield ("delta", text)
            if stopped:
                break
            if n >= params.max_tokens:
                finish = "length"
                break
    if not stopped:
        tail = matcher.flush()
        if tail:
            yield ("delta", tail)
    yield ("done", GenResult(prompt_tokens, n, finish))


class LlamaEngine(EngineBase):
    """llama.cpp through llama-cpp-python's high-level Llama object.

    One context, one sequence: callers must serialize generate_stream().
    Only temperature and top_p are taken from the request; the other sampler
    settings (top_k=40, min_p=0.05) stay at llama-cpp-python's defaults.
    """

    name = "llama"

    def __init__(self, config: Config) -> None:
        self._config = config
        self.model_id = config.model_id
        self.n_ctx = config.n_ctx
        self._llm = None

    def load(self) -> None:
        import llama_cpp
        from llama_cpp.llama_chat_format import Jinja2ChatFormatter

        cfg = self._config
        llm = llama_cpp.Llama(
            model_path=cfg.model_path,
            n_ctx=cfg.n_ctx,
            n_gpu_layers=cfg.n_gpu_layers,
            flash_attn=cfg.flash_attn,
            verbose=cfg.verbose,
        )
        template = llm.metadata.get("tokenizer.chat_template")
        if template is None:
            raise RuntimeError(f"{cfg.model_path} has no chat template in its GGUF metadata")

        def special_text(token: int) -> str:
            return llm.detokenize([token], special=True).decode() if token != -1 else ""

        self._format = Jinja2ChatFormatter(
            template=template,
            eos_token=special_text(llm.token_eos()),
            bos_token=special_text(llm.token_bos()),
        )
        vocab = llama_cpp.llama_model_get_vocab(llm.model)
        self._is_eog = lambda token: llama_cpp.llama_vocab_is_eog(vocab, token)
        self._random_seed = llama_cpp.LLAMA_DEFAULT_SEED
        self.n_ctx = llm.n_ctx()
        self._llm = llm

    def _tokenize(self, messages: list[Message]) -> list[int]:
        formatted = self._format(messages=messages)
        return self._llm.tokenize(
            formatted.prompt.encode("utf-8"),
            add_bos=not formatted.added_special,
            special=True,
        )

    def count_tokens(self, messages: list[Message]) -> int:
        return len(self._tokenize(messages))

    def generate_stream(self, messages: list[Message], params: GenParams) -> Iterator[Event]:
        prompt = self._tokenize(messages)
        return _emit(self._pieces(prompt, params), len(prompt), params)

    def _pieces(self, prompt: list[int], params: GenParams) -> Iterator[str]:
        llm = self._llm
        llm.set_seed(self._random_seed if params.seed is None else params.seed)
        # A token can end mid-way through a multi-byte character; the decoder
        # holds the partial bytes until the next token completes them.
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        with closing(llm.generate(prompt, temp=params.temperature, top_p=params.top_p)) as tokens:
            for token in tokens:
                if self._is_eog(token):
                    return
                yield decoder.decode(llm.detokenize([token]))


class MockEngine(EngineBase):
    """Deterministic stand-in for tests: one whitespace-separated word is one
    token, and the reply is always "w0 w1 w2 ..." for reply_tokens tokens."""

    name = "mock"

    def __init__(
        self,
        model_id: str = "mock",
        n_ctx: int = 4096,
        token_delay_s: float = 0.0,
        reply_tokens: int = 64,
    ) -> None:
        self.model_id = model_id
        self.n_ctx = n_ctx
        self.token_delay_s = token_delay_s
        self.reply_tokens = reply_tokens

    def load(self) -> None:
        pass

    def count_tokens(self, messages: list[Message]) -> int:
        return sum(1 + len(m["content"].split()) for m in messages)

    def generate_stream(self, messages: list[Message], params: GenParams) -> Iterator[Event]:
        return _emit(self._pieces(), self.count_tokens(messages), params)

    def _pieces(self) -> Iterator[str]:
        for i in range(self.reply_tokens):
            if self.token_delay_s:
                time.sleep(self.token_delay_s)
            yield f"w{i}" if i == 0 else f" w{i}"


def build_engine(config: Config) -> EngineBase:
    if config.engine == "llama":
        return LlamaEngine(config)
    if config.engine == "mock":
        return MockEngine(n_ctx=config.n_ctx, token_delay_s=config.mock_token_delay_s)
    raise ValueError(f"unknown engine {config.engine!r} (expected 'llama' or 'mock')")


class Generation:
    """One generate_stream() call running in a worker thread, consumed from
    the event loop.

    `finished` resolves when the worker thread has exited, which is the moment
    the engine is actually idle. cancel() makes the worker stop after the
    token in flight; it cannot interrupt a llama.cpp call that is under way,
    so a request cancelled during prefill stops once its prompt is evaluated.
    """

    def __init__(self, engine: EngineBase, messages: list[Message], params: GenParams) -> None:
        self._loop = asyncio.get_running_loop()
        self._queue: asyncio.Queue = asyncio.Queue()
        self._cancel = threading.Event()
        self.finished = self._loop.run_in_executor(None, self._work, engine, messages, params)

    def cancel(self) -> None:
        self._cancel.set()

    def _work(self, engine: EngineBase, messages: list[Message], params: GenParams) -> None:
        def put(item) -> None:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, item)

        try:
            with closing(engine.generate_stream(messages, params)) as events:
                for event in events:
                    if self._cancel.is_set():
                        break
                    put(event)
        except Exception as exc:
            put(("error", exc))
        finally:
            put(None)

    async def events(self) -> AsyncIterator[Event]:
        while (event := await self._queue.get()) is not None:
            if event[0] == "error":
                raise event[1]
            yield event


N_BATCH = 512  # most tokens per llama_decode(): llama-cpp-python's default, so also the sequential engine's


def _layout(feed: Mapping[int, Sequence[int]], n_past: Sequence[int]) -> list[tuple[int, int, int, bool]]:
    """A feed as llama_batch entries (seq id, position, token, logits wanted),
    in ascending seq id order whatever the feed's own order: BatchedLlama's
    docstring says why. Logits are wanted for each sequence's last token."""
    return [
        (seq, n_past[seq] + i, token, i == len(feed[seq]) - 1)
        for seq in sorted(feed)
        for i, token in enumerate(feed[seq])
    ]


class BatchedLlama:
    """llama.cpp through llama-cpp-python's low-level API: one context that
    holds up to n_seq_max sequences and decodes them together.

    A sequence lives under a llama.cpp seq id, 0..n_seq_max-1, which is the
    scheduler's slot. decode() appends tokens to any number of sequences with
    one llama_decode(); clear() drops a sequence's KV cells so that its id can
    be reused.

    KV layout. By default (kv_unified off, llama.cpp's own default) every
    sequence has a private stream of n_ctx_seq = n_ctx / n_seq_max cells. In
    that layout llama.cpp computes sequences in one pass over the model only
    if their seq ids are consecutive and ascending in the batch and they
    bring the same number of tokens. decode() therefore lays the batch out in
    seq id order, and anything else costs extra passes inside the same
    llama_decode(): a gap in the ids (an idle slot between two running
    ones), or prompts of different lengths. With kv_unified on, all sequences
    share one buffer of n_ctx cells and there is no such rule, but every
    token then attends over a buffer that holds everyone's cells.

    Model, context and thread settings match what llama-cpp-python's Llama
    object gives the sequential engine. Not thread-safe: one thread owns it.
    """

    def __init__(self, config: Config, n_seq_max: int, kv_unified: bool = False) -> None:
        if n_seq_max < 1:
            raise ValueError(f"n_seq_max must be >= 1, got {n_seq_max}")
        self._config = config
        self.n_seq_max = n_seq_max
        self.kv_unified = kv_unified
        self.n_ctx = config.n_ctx
        self.n_ctx_seq = config.n_ctx
        self._lib = None
        self._model = None
        self._ctx = None
        self._batch = None
        self._n_past = [0] * n_seq_max

    def load(self) -> None:
        import llama_cpp
        import numpy as np
        from llama_cpp.llama_chat_format import Jinja2ChatFormatter

        cfg = self._config
        self._lib = llama_cpp
        self._as_array = np.ctypeslib.as_array
        logging.getLogger("llama-cpp-python").setLevel(logging.DEBUG if cfg.verbose else logging.ERROR)
        llama_cpp.llama_backend_init()

        mparams = llama_cpp.llama_model_default_params()
        mparams.n_gpu_layers = 0x7FFFFFFF if cfg.n_gpu_layers == -1 else cfg.n_gpu_layers
        mparams.load_mode = llama_cpp.LLAMA_LOAD_MODE_MMAP
        self._model = llama_cpp.llama_model_load_from_file(cfg.model_path.encode(), mparams)
        if not self._model:
            raise RuntimeError(f"could not load {cfg.model_path}")

        cparams = llama_cpp.llama_context_default_params()
        cparams.n_ctx = cfg.n_ctx
        cparams.n_batch = cparams.n_ubatch = N_BATCH
        cparams.n_seq_max = self.n_seq_max
        cparams.n_threads = max(os.cpu_count() // 2, 1)
        cparams.n_threads_batch = os.cpu_count()
        cparams.flash_attn_type = (
            llama_cpp.LLAMA_FLASH_ATTN_TYPE_ENABLED if cfg.flash_attn else llama_cpp.LLAMA_FLASH_ATTN_TYPE_DISABLED
        )
        cparams.kv_unified = self.kv_unified
        self._ctx = llama_cpp.llama_init_from_model(self._model, cparams)
        if not self._ctx:
            self.close()
            raise RuntimeError(f"could not create a context with n_ctx={cfg.n_ctx}, n_seq_max={self.n_seq_max}")

        self._memory = llama_cpp.llama_get_memory(self._ctx)
        self._batch = llama_cpp.llama_batch_init(N_BATCH, 0, 1)
        self._vocab = llama_cpp.llama_model_get_vocab(self._model)
        self._n_vocab = llama_cpp.llama_vocab_n_tokens(self._vocab)
        # llama.cpp rounds both up to multiples of 256.
        self.n_ctx = llama_cpp.llama_n_ctx(self._ctx)
        self.n_ctx_seq = llama_cpp.llama_n_ctx_seq(self._ctx)

        template = llama_cpp.llama_model_chat_template(self._model, None)
        if template is None:
            self.close()
            raise RuntimeError(f"{cfg.model_path} has no chat template in its GGUF metadata")

        def special_text(token: int) -> str:
            return self._piece(token, special=True).decode() if token != -1 else ""

        self._format = Jinja2ChatFormatter(
            template=template.decode("utf-8"),
            eos_token=special_text(llama_cpp.llama_vocab_eos(self._vocab)),
            bos_token=special_text(llama_cpp.llama_vocab_bos(self._vocab)),
        )

    def close(self) -> None:
        if self._batch is not None:
            self._lib.llama_batch_free(self._batch)
            self._batch = None
        if self._ctx:
            self._lib.llama_free(self._ctx)
            self._ctx = None
        if self._model:
            self._lib.llama_model_free(self._model)
            self._model = None
        # A call after close() now raises instead of handing llama.cpp a freed pointer.
        self._lib = None

    def tokenize(self, messages: list[Message]) -> list[int]:
        """The chat template applied to the messages, as token ids."""
        formatted = self._format(messages=messages)
        text = formatted.prompt.encode("utf-8")
        tokens = (self._lib.llama_token * (len(text) + 2))()
        n = self._lib.llama_tokenize(
            self._vocab, text, len(text), tokens, len(tokens), not formatted.added_special, True
        )
        if n < 0:
            raise RuntimeError(f"llama_tokenize failed ({n})")
        return tokens[:n]

    def _piece(self, token: int, special: bool = False) -> bytes:
        buf = ctypes.create_string_buffer(64)
        n = self._lib.llama_token_to_piece(self._vocab, token, buf, len(buf), 0, special)
        if n < 0:
            buf = ctypes.create_string_buffer(-n)
            n = self._lib.llama_token_to_piece(self._vocab, token, buf, len(buf), 0, special)
        return buf.raw[:n]

    def detokenize(self, tokens: Sequence[int]) -> str:
        return b"".join(self._piece(t) for t in tokens).decode("utf-8", errors="replace")

    def is_eog(self, token: int) -> bool:
        return self._lib.llama_vocab_is_eog(self._vocab, token)

    def clear(self, seq: int) -> None:
        """Drop everything the sequence holds, so the seq id can start again at position 0."""
        self._check_seq(seq)
        self._lib.llama_memory_seq_rm(self._memory, seq, -1, -1)
        self._n_past[seq] = 0

    def _check_seq(self, seq: int) -> None:
        # A negative id must never reach llama.cpp: there, -1 means "every sequence".
        if not 0 <= seq < self.n_seq_max:
            raise ValueError(f"seq id {seq} is outside 0..{self.n_seq_max - 1}")

    def decode(self, feed: Mapping[int, Sequence[int]]) -> dict:
        """Append tokens to sequences and run them through the model together.

        feed maps a seq id to the tokens to append to it: the whole prompt for
        a sequence that is starting, the token sampled last step for one that
        is running. Returns, per seq id, the logits that follow its last
        token, as float32 arrays that are only valid until the next decode().

        One llama_decode() unless the feed holds more than N_BATCH tokens,
        which only prompts can cause; then it is split into several. If
        llama.cpp refuses the batch, the sequences in the feed are cleared
        and RuntimeError is raised.
        """
        lib, batch = self._lib, self._batch
        for seq, tokens in feed.items():
            self._check_seq(seq)
            if not tokens:
                raise ValueError(f"no tokens for seq id {seq}")
            held = self._n_past[seq] + len(tokens)
            if held > self.n_ctx_seq:
                raise ValueError(f"seq id {seq} would hold {held} tokens but a sequence has {self.n_ctx_seq} cells")
        total = sum(self._n_past) + sum(len(tokens) for tokens in feed.values())
        if self.kv_unified and total > self.n_ctx:
            raise ValueError(f"the sequences would hold {total} tokens between them but n_ctx is {self.n_ctx}")

        entries = _layout(feed, self._n_past)
        logits = {}
        for offset in range(0, len(entries), N_BATCH):
            chunk = entries[offset : offset + N_BATCH]
            batch.n_tokens = len(chunk)
            for i, (seq, pos, token, want_logits) in enumerate(chunk):
                batch.token[i] = token
                batch.pos[i] = pos
                batch.n_seq_id[i] = 1
                batch.seq_id[i][0] = seq
                batch.logits[i] = want_logits
            status = lib.llama_decode(self._ctx, batch)
            if status != 0:
                for seq in feed:
                    self.clear(seq)
                raise RuntimeError(f"llama_decode returned {status} for a batch of {len(chunk)} tokens")
            # llama_decode() returns before the GPU is done; fetching logits waits for it.
            last_chunk = offset + N_BATCH >= len(entries)
            for i, (seq, _, _, want_logits) in enumerate(chunk):
                if want_logits:
                    row = self._as_array(lib.llama_get_logits_ith(self._ctx, i), shape=(self._n_vocab,))
                    # The next llama_decode() overwrites the buffer this row points into.
                    logits[seq] = row if last_chunk else row.copy()
        for seq, tokens in feed.items():
            self._n_past[seq] += len(tokens)
        return logits


@dataclass(frozen=True)
class BatchStep:
    """One step of a batched run: what the schedule did and what it cost."""

    result: StepResult
    tokens_in: int  # tokens given to llama_decode(): whole prompts on admission, then one per sequence
    decode_s: float  # llama_decode(), including the wait for the GPU
    sample_s: float  # choosing every sequence's next token from its logits


@dataclass(frozen=True)
class BatchRun:
    outputs: list[list[int]]  # generated token ids per prompt, without the end-of-turn token
    finish_reasons: list[str]  # "length" | "stop"
    steps: list[BatchStep]


def generate_static(
    llm,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: Sequence[int],
    batch_size: int,
    on_logits: Callable | None = None,
) -> BatchRun:
    """Static batching with greedy sampling, on a BatchedLlama.

    Takes up to batch_size prompts in order into slots 0, 1, ..., decodes
    them together until ALL have finished, then clears the slots and takes
    the next batch. A sequence that finishes early, by an end-of-turn token
    or by reaching its max_new_tokens, leaves its slot idle until the longest
    one in its batch is done.

    Step accounting is scheduler.run_static_batching()'s, with the prompt's
    index as the sequence id: the step that admits a batch decodes its
    prompts and yields each sequence's first token, every later step is one
    llama_decode() of one token per unfinished sequence, and a batch is
    retired in the step that admits the next.

    on_logits(prompt index, logits), if given, sees every logits row before
    its token is chosen.
    """
    if not 1 <= batch_size <= llm.n_seq_max:
        raise ValueError(f"batch_size must be 1..{llm.n_seq_max}, got {batch_size}")
    if len(prompts) != len(max_new_tokens):
        raise ValueError(f"{len(prompts)} prompts but {len(max_new_tokens)} max_new_tokens")
    for i, (prompt, max_new) in enumerate(zip(prompts, max_new_tokens)):
        if not prompt or max_new < 1:
            raise ValueError(f"prompt {i} needs at least one token and max_new_tokens >= 1")
        if len(prompt) + max_new > llm.n_ctx_seq:
            raise ValueError(
                f"prompt {i} needs {len(prompt)} + {max_new} tokens but a sequence has {llm.n_ctx_seq} cells"
            )

    outputs: list[list[int]] = [[] for _ in prompts]
    reasons: list[str] = [""] * len(prompts)  # empty until the sequence finishes
    queue = deque(range(len(prompts)))
    batch: list[int] = []  # the prompt index in each slot
    steps: list[BatchStep] = []
    while queue or batch:
        retired = []
        if batch and all(reasons[i] for i in batch):
            for slot, i in enumerate(batch):
                llm.clear(slot)
                retired.append((i, slot))
            batch = []

        admitted = []
        if not batch:
            while queue and len(batch) < batch_size:
                admitted.append((queue[0], len(batch)))
                batch.append(queue.popleft())

        feed = {
            slot: prompts[i] if admitted else outputs[i][-1:]
            for slot, i in enumerate(batch)
            if not reasons[i]
        }
        finished = []
        decode_s = sample_s = 0.0
        if feed:
            start = time.perf_counter()
            logits = llm.decode(feed)
            decoded = time.perf_counter()
            for slot in feed:
                i = batch[slot]
                if on_logits is not None:
                    on_logits(i, logits[slot])
                token = int(logits[slot].argmax())
                if llm.is_eog(token):
                    reasons[i] = "stop"
                else:
                    outputs[i].append(token)
                    if len(outputs[i]) == max_new_tokens[i]:
                        reasons[i] = "length"
                if reasons[i]:
                    finished.append(i)
            decode_s = decoded - start
            sample_s = time.perf_counter() - decoded

        result = StepResult(
            len(steps) + 1,
            tuple(retired),
            tuple(admitted),
            tuple((batch[slot], slot) for slot in feed),
            tuple(finished),
        )
        steps.append(BatchStep(result, sum(len(tokens) for tokens in feed.values()), decode_s, sample_s))
    return BatchRun(outputs, reasons, steps)
