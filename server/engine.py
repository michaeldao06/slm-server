"""Engine interface, the llama.cpp and mock implementations, and the
thread-to-event-loop bridge the API consumes.

There are two kinds of engine, chosen by Config.scheduler.

Sequential (LlamaEngine, MockEngine): generate_stream() is a BLOCKING
generator that yields ("delta", text) events and finishes with one
("done", GenResult). One request at a time; the API serializes them and
runs each in a worker thread through Generation.

Batched (BatchedEngine): one engine thread decodes several requests per
llama_decode() through BatchedLlama, admitting and retiring them as the
Scheduler says, with static or continuous batching. Under continuous
batching a joining request's prompt can go in chunk by chunk beside the
running requests' tokens (Config.prefill_chunk). start() hands the API a
BatchedGeneration that carries the same events.

generate_static() is the offline static-batching loop of Phase 4, which the
batch-size sweep and the batched-vs-alone check run on.
"""

import abc
import asyncio
import codecs
import ctypes
import logging
import os
import queue
import threading
import time
import zlib
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, replace

from .config import Config
from .constraints import Constraint, Vocab
from .kv import KVBudget, kv_bytes_per_token
from .prefix_cache import BlockHasher, PrefixCache
from .prompt import chat_tokens, control_spelling
from .scheduler import QueueFull, Scheduler, Seq, StepResult

log = logging.getLogger("slm.engine")

Message = dict  # {"role": str, "content": str}
Event = tuple  # ("delta", str) | ("done", GenResult)


@dataclass(frozen=True)
class GenParams:
    max_tokens: int
    temperature: float = 1.0
    top_p: float = 1.0
    stop: tuple[str, ...] = ()
    seed: int | None = None
    constraint: Constraint | None = None  # what the reply may look like; None = anything


@dataclass(frozen=True)
class GenResult:
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str  # "stop" | "length"
    cached_tokens: int | None = None  # prompt tokens the prefix cache had already; None without a cache


class EngineBase(abc.ABC):
    name: str
    model_id: str
    n_ctx: int

    @abc.abstractmethod
    def load(self) -> None: ...

    def close(self) -> None:
        """Give back what load() took. Nothing to do by default."""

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


def _token_piece(lib, vocab, token: int, special: bool = False) -> bytes:
    """The token's text as bytes, which may end part-way through a character.
    Llama.detokenize() is not used for this: it returns nothing for a piece
    longer than its 32-byte buffer."""
    buf = ctypes.create_string_buffer(64)
    n = lib.llama_token_to_piece(vocab, token, buf, len(buf), 0, special)
    if n < 0:
        buf = ctypes.create_string_buffer(-n)
        n = lib.llama_token_to_piece(vocab, token, buf, len(buf), 0, special)
    return buf.raw[:n]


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
        self._constraint: Constraint | None = None  # of the request being generated
        self._constraints: Vocab | None = None  # set up by the first request that has a constraint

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
        self._piece = lambda token, special=False: _token_piece(llama_cpp, vocab, token, special)
        self._random_seed = llama_cpp.LLAMA_DEFAULT_SEED
        self.n_ctx = llm.n_ctx()
        self._llm = llm

        self._vocab = vocab
        self._spelling = control_spelling(llama_cpp, vocab)
        # Llama.generate() has no parameter for a constraint, but it asks this method for the request's samplers.
        self._init_sampler = llm._init_sampler
        llm._init_sampler = self._constrained_sampler

    def _constrained_sampler(self, **settings):
        """The samplers llama-cpp-python would use, behind the request's constraint if it has one."""
        theirs = self._init_sampler(**settings)
        if self._constraint is None:
            return theirs
        import llama_cpp

        self._constraints = self._constraints or Vocab(llama_cpp, self._vocab)
        chain = type(theirs)()
        llama_cpp.llama_sampler_chain_add(chain.sampler, self._constraints.sampler(self._constraint))
        while llama_cpp.llama_sampler_chain_n(theirs.sampler):
            llama_cpp.llama_sampler_chain_add(chain.sampler, llama_cpp.llama_sampler_chain_remove(theirs.sampler, 0))
        return chain

    def _tokenize(self, messages: list[Message]) -> list[int]:
        import llama_cpp

        return chat_tokens(llama_cpp, self._vocab, self._format, self._spelling, messages)

    def count_tokens(self, messages: list[Message]) -> int:
        return len(self._tokenize(messages))

    def generate_stream(self, messages: list[Message], params: GenParams) -> Iterator[Event]:
        prompt = self._tokenize(messages)
        return _emit(self._pieces(prompt, params), len(prompt), params)

    def _pieces(self, prompt: list[int], params: GenParams) -> Iterator[str]:
        llm = self._llm
        llm.set_seed(self._random_seed if params.seed is None else params.seed)
        self._constraint = params.constraint
        spelled = params.constraint is not None and params.constraint.spelled
        # A token can end mid-way through a multi-byte character; the decoder
        # holds the partial bytes until the next token completes them.
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        with closing(llm.generate(prompt, temp=params.temperature, top_p=params.top_p)) as tokens:
            for token in tokens:
                if self._is_eog(token):
                    return
                yield decoder.decode(self._piece(token, spelled))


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


SCHEDULERS = ("sequential", "static", "continuous")

# The most seq ids a llama.cpp context takes (LLAMA_MAX_SEQ). BatchedLlama.load() asks the library itself.
MAX_SEQ_IDS = 256


def check_config(config: Config) -> None:
    """ValueError for settings that cannot work, alone or together.
    build_engine() calls it, so the server refuses to start with them."""
    if config.engine not in ("llama", "mock"):
        raise ValueError(f"unknown engine {config.engine!r} (expected 'llama' or 'mock')")
    if config.scheduler not in SCHEDULERS:
        raise ValueError(f"unknown scheduler {config.scheduler!r} (expected one of {SCHEDULERS})")
    sequential = config.scheduler == "sequential"
    if config.prefix_cache:
        if config.scheduler != "continuous":
            raise ValueError(
                f"SLM_PREFIX_CACHE needs SLM_SCHEDULER=continuous, not {config.scheduler!r}: "
                "only continuous batching has the prefix cache"
            )
        if config.prefix_cache_entries < 1:
            raise ValueError(
                f"SLM_PREFIX_CACHE_ENTRIES must be >= 1 with SLM_PREFIX_CACHE on, got {config.prefix_cache_entries}: "
                "the cache needs a seq id for each prefix it retains"
            )
        seq_ids = config.max_seqs + config.prefix_cache_entries + 1  # one is kept free: see BatchedEngine
        if seq_ids > MAX_SEQ_IDS:
            raise ValueError(
                f"SLM_MAX_SEQS={config.max_seqs} and SLM_PREFIX_CACHE_ENTRIES={config.prefix_cache_entries} need "
                f"{seq_ids} seq ids, but llama.cpp has {MAX_SEQ_IDS}. SLM_PREFIX_CACHE=0 turns the cache off"
            )
    if config.kv_budget_mb is not None:
        if sequential:
            raise ValueError("SLM_KV_BUDGET_MB needs SLM_SCHEDULER=static or continuous: the sequential engine has no KV budget")
        if config.kv_budget_mb <= 0:
            raise ValueError(f"SLM_KV_BUDGET_MB must be > 0, got {config.kv_budget_mb}")
    if config.max_waiting < 0:
        raise ValueError(f"SLM_MAX_WAITING must be >= 0, got {config.max_waiting}")
    if config.max_waiting and sequential:
        raise ValueError("SLM_MAX_WAITING needs SLM_SCHEDULER=static or continuous: the sequential engine has no bounded queue")


def build_engine(config: Config) -> "EngineBase | BatchedEngine":
    check_config(config)
    if config.scheduler == "sequential":
        if config.engine == "llama":
            return LlamaEngine(config)
        return MockEngine(n_ctx=config.n_ctx, token_delay_s=config.mock_token_delay_s)
    static = config.scheduler == "static"
    prefill_chunk = 0 if static else config.prefill_chunk
    if prefill_chunk < 0:
        raise ValueError(f"prefill_chunk must be >= 0, got {prefill_chunk}")
    # With a prefix cache the context has seq ids beyond the slots: one for each prefix it may retain,
    # and one that is always free (BatchedEngine says why).
    n_seq_max = config.max_seqs + (config.prefix_cache_entries + 1 if config.prefix_cache else 0)
    if config.engine == "llama":
        # n_ctx cells for every sequence: a KV stream each, or with kv_unified one buffer of that size
        # between them. A step with chunked prefill is one llama_decode() of a chunk and a token of
        # every other sequence, which has to fit n_batch. The seq id that is kept free is a whole
        # stream with a stream per sequence, and nothing in the shared buffer.
        kv_unified = config.kv_unified and not static
        streams = n_seq_max - (1 if kv_unified and config.prefix_cache else 0)
        llm = BatchedLlama(
            replace(config, n_ctx=config.n_ctx * streams),
            n_seq_max,
            kv_unified=kv_unified,
            n_batch=max(N_BATCH, prefill_chunk + config.max_seqs),
            request_ctx=config.n_ctx,
        )
        model_id = config.model_id
    else:
        llm = MockBatched(n_seq_max, n_ctx_seq=config.n_ctx, token_delay_s=config.mock_token_delay_s)
        model_id = "mock"
    return BatchedEngine(
        llm,
        model_id,
        config.n_ctx,
        static=static,
        name=f"{config.engine}-{config.scheduler}",
        prefill_chunk=prefill_chunk,
        max_seqs=config.max_seqs,
        prefix_cache=config.prefix_cache,
        kv_budget_mb=config.kv_budget_mb,
        max_waiting=config.max_waiting,
    )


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


# Most tokens per pass over the model (n_ubatch) and, unless a BatchedLlama is given a larger n_batch, per
# llama_decode(): llama-cpp-python's default, so also the sequential engine's.
N_BATCH = 512


def _ctx_cells(n_ctx: int) -> int:
    """llama.cpp rounds a context size up to a multiple of 256 cells."""
    return -(-n_ctx // 256) * 256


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

    A sequence lives under a llama.cpp seq id, 0..n_seq_max-1. decode()
    appends tokens to any number of sequences with one llama_decode(); clear()
    drops a sequence's KV cells so that its id can be reused; move() gives a
    sequence another id. For the prefix cache, share() starts an empty seq id
    with the first cells of another and trim() cuts a sequence down to its
    first cells.

    Sampling is per sequence: set_sampler() gives a seq id its own llama.cpp
    sampler chain and random stream, and sample() draws the sequence's next
    token from the logits of the last decode(). The chain is the one
    llama-cpp-python builds for the sequential engine (top_k 40, top_p,
    min_p 0.05, temperature; greedy at temperature 0), so the same request
    samples the same way on either engine.

    KV layout. By default (kv_unified off, llama.cpp's own default) every
    sequence has a private stream of n_ctx_seq = n_ctx / n_seq_max cells. In
    that layout llama.cpp computes sequences in one pass over the model only
    if their seq ids are consecutive and ascending in the batch and they
    bring the same number of tokens. decode() therefore lays the batch out in
    seq id order, and anything else costs extra passes inside the same
    llama_decode(): a gap in the ids (an unused id between two running
    ones), or prompts of different lengths. With kv_unified on, all sequences
    share one buffer of n_ctx cells and there is no such rule: llama.cpp
    takes the tokens of a llama_decode() in order, n_ubatch to a pass,
    whoever they belong to. So n_ubatch is n_batch there, and a prompt chunk
    with a token of every other sequence is one pass. The price is that
    every token attends over a buffer that holds everyone's cells.

    Model, context and thread settings match what llama-cpp-python's Llama
    object gives the sequential engine. Not thread-safe: one thread owns it.
    """

    def __init__(
        self,
        config: Config,
        n_seq_max: int,
        kv_unified: bool = False,
        n_batch: int = N_BATCH,
        request_ctx: int | None = None,
    ) -> None:
        if n_seq_max < 1:
            raise ValueError(f"n_seq_max must be >= 1, got {n_seq_max}")
        if n_batch < N_BATCH:
            raise ValueError(f"n_batch must be >= {N_BATCH}, got {n_batch}")
        self._config = config
        self.n_seq_max = n_seq_max
        # The most tokens one request may hold: n_ctx / n_seq_max unless the caller says otherwise, which
        # it must when the shared buffer is not sized as n_seq_max requests (seq ids kept for a cache).
        self._request_ctx = config.n_ctx // n_seq_max if request_ctx is None else request_ctx
        self.kv_bytes_per_token = 0  # set by load()
        self._shared = False  # shared buffer: some cells have more than one seq id, so _n_past counts them twice
        self.kv_unified = kv_unified
        self.n_batch = n_batch  # most tokens per llama_decode()
        self.n_ubatch = n_batch if kv_unified else N_BATCH  # most tokens per pass over the model
        self.n_ctx = config.n_ctx
        self.n_ctx_seq = config.n_ctx
        self.rope_original_ctx = 0  # set by load() when it had to keep llama.cpp from the long-context RoPE factors
        self._lib = None
        self._model = None
        self._ctx = None
        self._batch = None
        self._n_past = [0] * n_seq_max
        self._samplers: dict[int, object] = {}
        self._rows: dict[int, int] = {}  # seq id -> where its logits are in the last llama_decode()

    def load(self) -> None:
        import llama_cpp
        import numpy as np
        from llama_cpp.llama_chat_format import Jinja2ChatFormatter

        cfg = self._config
        if self.n_seq_max > llama_cpp.llama_max_parallel_sequences():
            raise ValueError(
                f"n_seq_max={self.n_seq_max} but llama.cpp takes {llama_cpp.llama_max_parallel_sequences()} seq ids"
            )
        self._lib = llama_cpp
        self._as_array = np.ctypeslib.as_array
        logging.getLogger("llama-cpp-python").setLevel(logging.DEBUG if cfg.verbose else logging.ERROR)
        llama_cpp.llama_backend_init()

        self._model = self._load_model()
        key = f"{self._meta('general.architecture')}.rope.scaling.original_context_length"
        original_ctx = int(self._meta(key) or 0)  # where the model's RoPE factors change, if its file says
        if self.kv_unified and _ctx_cells(self._request_ctx) <= original_ctx < _ctx_cells(cfg.n_ctx):
            llama_cpp.llama_model_free(self._model)
            self._model = self._load_model({key: _ctx_cells(cfg.n_ctx)})
            self.rope_original_ctx = original_ctx

        cparams = llama_cpp.llama_context_default_params()
        if self.rope_original_ctx:
            cparams.yarn_orig_ctx = self.rope_original_ctx  # everything but the choice of factors keeps the file's value
        cparams.n_ctx = cfg.n_ctx
        cparams.n_batch = self.n_batch
        cparams.n_ubatch = self.n_ubatch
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
        self._batch = llama_cpp.llama_batch_init(self.n_batch, 0, 1)
        self._vocab = llama_cpp.llama_model_get_vocab(self._model)
        self._n_vocab = llama_cpp.llama_vocab_n_tokens(self._vocab)
        # llama.cpp rounds both up to multiples of 256.
        self.n_ctx = llama_cpp.llama_n_ctx(self._ctx)
        self.n_ctx_seq = llama_cpp.llama_n_ctx_seq(self._ctx)
        self.kv_bytes_per_token = self._kv_bytes_per_token()

        template = llama_cpp.llama_model_chat_template(self._model, None)
        if template is None:
            self.close()
            raise RuntimeError(f"{cfg.model_path} has no chat template in its GGUF metadata")

        def special_text(token: int) -> str:
            return self.piece(token, special=True).decode() if token != -1 else ""

        self._format = Jinja2ChatFormatter(
            template=template.decode("utf-8"),
            eos_token=special_text(llama_cpp.llama_vocab_eos(self._vocab)),
            bos_token=special_text(llama_cpp.llama_vocab_bos(self._vocab)),
        )
        self._spelling = control_spelling(llama_cpp, self._vocab)

    def _load_model(self, overrides: Mapping[str, int] | None = None):
        """The model, loaded as if its file's metadata had the integers in `overrides`.

        What load() uses that for. Phi-3 and Phi-4 (and a few other architectures) carry two sets of
        RoPE factors, and llama.cpp computes with the long-context set when one sequence may be longer
        than the model's original context: 4096 tokens for Phi-4-mini. With the shared KV buffer
        llama.cpp takes the whole buffer for the length of one sequence, so every request would be
        computed with the long set, which is another function than a stream per sequence computes for
        the same request. load() therefore raises the original context to the size of the buffer when
        the buffer is past it and one request's limit is not, and the long set is not chosen."""
        llama_cpp = self._lib
        cfg = self._config
        mparams = llama_cpp.llama_model_default_params()
        mparams.n_gpu_layers = 0x7FFFFFFF if cfg.n_gpu_layers == -1 else cfg.n_gpu_layers
        mparams.load_mode = llama_cpp.LLAMA_LOAD_MODE_MMAP
        if overrides:
            entries = (llama_cpp.llama_model_kv_override * (len(overrides) + 1))()  # an empty key ends the list
            for entry, (key, value) in zip(entries, overrides.items()):
                entry.key = key.encode()
                entry.tag = llama_cpp.LLAMA_KV_OVERRIDE_TYPE_INT
                entry.value.val_i64 = value
            mparams.kv_overrides = entries
        model = llama_cpp.llama_model_load_from_file(cfg.model_path.encode(), mparams)
        if not model:
            raise RuntimeError(f"could not load {cfg.model_path}")
        return model

    def _meta(self, key: str) -> str | None:
        """A value of the loaded model's GGUF metadata, as the file has it."""
        value = ctypes.create_string_buffer(256)
        found = self._lib.llama_model_meta_val_str(self._model, key.encode(), value, len(value)) >= 0
        return value.value.decode() if found else None

    def _kv_bytes_per_token(self) -> int:
        """Bytes of KV cache per cell, as llama.cpp allocates them: in every layer a key and a value
        of head size x KV heads, in 16-bit floats. The head size is the file's if it names one (the
        tiny model's is not n_embd / n_head)."""
        lib, model = self._lib, self._model
        arch = self._meta("general.architecture")
        head = lib.llama_model_n_embd(model) // lib.llama_model_n_head(model)
        key = int(self._meta(f"{arch}.attention.key_length") or head)
        value = int(self._meta(f"{arch}.attention.value_length") or head)
        heads = lib.llama_model_n_head_kv(model)
        return kv_bytes_per_token(lib.llama_model_n_layer(model), key * heads, value * heads)

    def close(self) -> None:
        for sampler in self._samplers.values():
            self._lib.llama_sampler_free(sampler)
        self._samplers = {}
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
        return chat_tokens(self._lib, self._vocab, self._format, self._spelling, messages)

    def piece(self, token: int, special: bool = False) -> bytes:
        return _token_piece(self._lib, self._vocab, token, special)

    def detokenize(self, tokens: Sequence[int]) -> str:
        return b"".join(self.piece(t) for t in tokens).decode("utf-8", errors="replace")

    def is_eog(self, token: int) -> bool:
        return self._lib.llama_vocab_is_eog(self._vocab, token)

    def clear(self, seq: int) -> None:
        """Drop everything the sequence holds, its sampler too, so the seq id can start again at position 0."""
        self._check_seq(seq)
        self._lib.llama_memory_seq_rm(self._memory, seq, -1, -1)
        self._n_past[seq] = 0
        self._rows.pop(seq, None)
        if seq in self._samplers:
            self._lib.llama_sampler_free(self._samplers.pop(seq))
        if not any(self._n_past):
            self._shared = False

    def trim(self, seq: int, tokens: int) -> None:
        """Keep the sequence's first `tokens` cells and nothing else of it: the rest of its cells,
        its sampler and its logits go. What the prefix cache retains of a request that has ended."""
        self._check_seq(seq)
        if not 0 < tokens <= self._n_past[seq]:
            raise ValueError(f"cannot cut seq id {seq} to {tokens} tokens: it holds {self._n_past[seq]}")
        if not self._lib.llama_memory_seq_rm(self._memory, seq, tokens, -1):
            raise RuntimeError(f"llama_memory_seq_rm refused to cut seq id {seq} to {tokens} tokens")
        self._n_past[seq] = tokens
        self._rows.pop(seq, None)
        if seq in self._samplers:
            self._lib.llama_sampler_free(self._samplers.pop(seq))

    def share(self, src: int, dst: int, tokens: int) -> None:
        """Start the empty seq id `dst` with the first `tokens` cells of `src`, which stays as it is.
        In the shared buffer the cells get a second seq id and nothing is copied. With a stream per
        sequence llama.cpp can only copy a whole stream, which it does inside the next llama_decode(),
        so the copy is cut down to `tokens` afterwards. Both were checked against a sequence that
        decodes the same tokens itself (docs/phase6-design.md, "To verify on llama.cpp")."""
        self._check_seq(src)
        self._check_seq(dst)
        if src == dst or self._n_past[dst]:
            raise ValueError(f"cannot share seq id {src} with {dst}: the target must be another, empty seq id")
        if not 0 < tokens <= self._n_past[src]:
            raise ValueError(f"cannot share {tokens} tokens of seq id {src}: it holds {self._n_past[src]}")
        if self.kv_unified:
            self._lib.llama_memory_seq_cp(self._memory, src, dst, 0, tokens)
            self._shared = True
        else:
            self._lib.llama_memory_seq_cp(self._memory, src, dst, -1, -1)
            if not self._lib.llama_memory_seq_rm(self._memory, dst, tokens, -1):
                raise RuntimeError(f"llama_memory_seq_rm refused to cut seq id {dst} to {tokens} tokens")
        self._n_past[dst] = tokens

    def move(self, src: int, dst: int) -> None:
        """Give the sequence under `src` the unused seq id `dst`: its KV
        cells, its position and its sampler. With per-sequence streams
        llama.cpp copies the whole stream, used cells or not, inside the next
        llama_decode(); with the shared buffer the cells are only relabelled."""
        self._check_seq(src)
        self._check_seq(dst)
        if src == dst or self._n_past[dst]:
            raise ValueError(f"cannot move seq id {src} to {dst}: the target must be another, empty seq id")
        self._lib.llama_memory_seq_cp(self._memory, src, dst, -1, -1)
        self._lib.llama_memory_seq_rm(self._memory, src, -1, -1)
        self._n_past[dst], self._n_past[src] = self._n_past[src], 0
        for per_seq in (self._samplers, self._rows):
            if src in per_seq:
                per_seq[dst] = per_seq.pop(src)

    _constraints: Vocab | None = None  # set up by the first set_sampler() with a constraint

    def set_sampler(
        self, seq: int, temperature: float, top_p: float, seed: int | None, constraint: Constraint | None = None
    ) -> None:
        """How sample() chooses this sequence's tokens until clear(). No seed means a random one."""
        self._check_seq(seq)
        lib = self._lib
        if seq in self._samplers:
            lib.llama_sampler_free(self._samplers.pop(seq))
        first = None
        if constraint is not None:
            self._constraints = self._constraints or Vocab(lib, self._vocab)
            first = self._constraints.sampler(constraint)
        chain = lib.llama_sampler_chain_init(lib.llama_sampler_chain_default_params())
        if first is not None:
            lib.llama_sampler_chain_add(chain, first)
        if temperature == 0:
            lib.llama_sampler_chain_add(chain, lib.llama_sampler_init_greedy())
        else:
            lib.llama_sampler_chain_add(chain, lib.llama_sampler_init_top_k(40))
            lib.llama_sampler_chain_add(chain, lib.llama_sampler_init_top_p(top_p, 1))
            lib.llama_sampler_chain_add(chain, lib.llama_sampler_init_min_p(0.05, 1))
            lib.llama_sampler_chain_add(chain, lib.llama_sampler_init_temp(temperature))
            lib.llama_sampler_chain_add(
                chain, lib.llama_sampler_init_dist(lib.LLAMA_DEFAULT_SEED if seed is None else seed)
            )
        self._samplers[seq] = chain

    def sample(self, seq: int) -> int:
        """The sequence's next token, drawn by its sampler from the logits the
        last decode() produced for it. Call it once per decode(): every call
        draws again and advances the sequence's random stream."""
        if seq not in self._rows:
            raise ValueError(f"seq id {seq} has no logits in the last llama_decode()")
        return self._lib.llama_sampler_sample(self._samplers[seq], self._ctx, self._rows[seq])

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

        One llama_decode() unless the feed holds more than n_batch tokens,
        which only whole prompts can cause; then it is split into several,
        and sample() is only possible for the sequences in the last. If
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
        # Once cells are shared the sum counts them once per holder, so it proves nothing: llama.cpp
        # refuses the batch itself when the buffer is full, and the KV budget keeps it from coming to that.
        if self.kv_unified and not self._shared and total > self.n_ctx:
            raise ValueError(f"the sequences would hold {total} tokens between them but n_ctx is {self.n_ctx}")

        entries = _layout(feed, self._n_past)
        logits = {}
        for offset in range(0, len(entries), self.n_batch):
            chunk = entries[offset : offset + self.n_batch]
            self._rows = {}  # each llama_decode() replaces the logits of the one before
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
            last_chunk = offset + self.n_batch >= len(entries)
            for i, (seq, _, _, want_logits) in enumerate(chunk):
                if want_logits:
                    row = self._as_array(lib.llama_get_logits_ith(self._ctx, i), shape=(self._n_vocab,))
                    # The next llama_decode() overwrites the buffer this row points into.
                    logits[seq] = row if last_chunk else row.copy()
                    self._rows[seq] = i
        for seq, tokens in feed.items():
            self._n_past[seq] += len(tokens)
        return logits


class MockBatched:
    """BatchedLlama's interface with no model behind it: every sequence gets
    MockEngine's reply, "w0 w1 w2 ...", and each decode() takes
    token_delay_s however many sequences are in it."""

    def __init__(
        self, n_seq_max: int, n_ctx_seq: int = 4096, token_delay_s: float = 0.0, reply_tokens: int = 64
    ) -> None:
        self.n_seq_max = n_seq_max
        self.n_ctx_seq = n_ctx_seq
        self.n_ctx = n_ctx_seq * n_seq_max
        self.kv_bytes_per_token = 131072  # Phi-4-mini's, so that a KV budget in MiB means what it does there
        self.token_delay_s = token_delay_s
        self.reply_tokens = reply_tokens
        self._sampled = [0] * n_seq_max

    def load(self) -> None:
        pass

    def close(self) -> None:
        pass

    def tokenize(self, messages: list[Message]) -> list[int]:
        """A token for each message's role and one for each word, the same for the same word, so
        that prompts that begin alike have the same first tokens, as the prefix cache needs."""
        return [zlib.crc32(word.encode()) for m in messages for word in (m["role"], *m["content"].split())]

    def set_sampler(
        self, seq: int, temperature: float, top_p: float, seed: int | None, constraint: Constraint | None = None
    ) -> None:
        pass

    def decode(self, feed: Mapping[int, Sequence[int]]) -> dict:
        if self.token_delay_s:
            time.sleep(self.token_delay_s)
        return dict.fromkeys(feed)

    def sample(self, seq: int) -> int:
        """Token i is word i of the reply; the one after the last word ends the turn."""
        self._sampled[seq] += 1
        return self._sampled[seq] - 1

    def is_eog(self, token: int) -> bool:
        return token >= self.reply_tokens

    def piece(self, token: int, special: bool = False) -> bytes:
        return (f"w{token}" if token == 0 else f" w{token}").encode()

    def clear(self, seq: int) -> None:
        self._sampled[seq] = 0

    def trim(self, seq: int, tokens: int) -> None:
        self._sampled[seq] = 0

    def share(self, src: int, dst: int, tokens: int) -> None:
        pass

    def move(self, src: int, dst: int) -> None:
        self._sampled[dst], self._sampled[src] = self._sampled[src], 0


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
    try:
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
    finally:
        # Only an exception leaves a batch behind. Its sequences that had already finished were not in
        # the decode() that failed, so nothing else would clear them before the context is used again.
        for slot in range(len(batch)):
            llm.clear(slot)
    return BatchRun(outputs, reasons, steps)


class BatchedGeneration:
    """One request in a BatchedEngine as the event loop sees it: Generation's
    interface without a thread of its own, plus `admitted`.

    `admitted` resolves when the request gets a slot, or when it is known
    that it never will. `finished` resolves when the engine holds nothing of
    the request any more: its slot is free and its KV cells are dropped.
    """

    def __init__(self, engine: "BatchedEngine", messages: list[Message], params: GenParams) -> None:
        self._loop = asyncio.get_running_loop()
        self._queue: asyncio.Queue = asyncio.Queue()
        self._engine = engine
        self.messages = messages
        self.params = params
        self.admitted = self._loop.create_future()
        self.finished = self._loop.create_future()
        # The rest belongs to the engine thread.
        self.prompt: list[int] = []
        self.prefilled = 0  # prompt tokens decoded so far, when prefill is chunked
        self.seq: Seq | None = None  # set once the scheduler has it
        self.seq_id: int | None = None  # its llama.cpp seq id, while it holds a slot
        self.completion_tokens = 0
        self.last_token = -1
        self.token_at = 0.0  # when its last token was chosen
        self.ended = False  # its last event is sent; all that is left is to retire it
        self.hasher: BlockHasher | None = None  # with a prefix cache: the keys of its token blocks, as they fill
        self.spelled = params.constraint is not None and params.constraint.spelled
        self.matcher = _StopMatcher(params.stop)
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def cancel(self) -> None:
        self._engine._inbox.put(("cancel", self))

    async def events(self) -> AsyncIterator[Event]:
        while (event := await self._queue.get()) is not None:
            if event[0] == "error":
                raise event[1]
            yield event

    def _send(self, event) -> None:
        self._loop.call_soon_threadsafe(self._queue.put_nowait, event)

    def _resolve(self, future: asyncio.Future) -> None:
        # Whoever awaited the future may have been cancelled, and the future with it.
        self._loop.call_soon_threadsafe(lambda: future.done() or future.set_result(None))


class BatchedEngine:
    """Static or continuous batching: one engine thread owns the model (a
    BatchedLlama, or a stand-in with its interface) and a Scheduler, and
    does what each scheduler step plans:

        retired   the sequence's KV cells are dropped
        admitted  pause-the-world prefill: the prompt goes through
                  llama_decode() calls of its own while every running
                  sequence waits, and its last logits give the first token
        advanced  one llama_decode() of one token per running sequence, then
                  each sequence's own sampler chooses its next token

    With prefill_chunk=N a prompt is not decoded on admission. The step's one
    llama_decode() also carries the prompt tokens the scheduler lists in
    `prefilled`, at most N per step, and a request gets its first token from
    the step that carries the last of its prompt. llama.cpp computes such a
    step in two passes over the model, one with a token of every sequence
    and one with the rest of the chunk, so the running requests keep
    getting tokens during a long prefill but each of those steps takes a
    chunk's prefill longer. With the shared KV buffer (kv_unified) it is one
    pass.

    A request ends on an end-of-turn token or a stop sequence, which the
    scheduler is told with finish(); on max_tokens, which the scheduler
    counts itself; or when it is cancelled. Either way its slot is free from
    the next step. Stop sequences, max_tokens and usage follow _emit().

    The scheduler's slots say how many requests run; their llama.cpp seq
    ids are the engine's business. Running requests always hold the ids
    0..n-1: a new request takes the next id, and when one is retired the
    request with the highest id is moved into its place. llama.cpp computes
    sequences in one pass over the model only while their ids are
    consecutive, and with 16 running a gap makes a step up to three times as
    long; a move costs about 12 ms (bench/results/kv_layout.md).

    Phase 6 (docs/phase6-design.md) puts three things behind the scheduler.
    A KV budget (kv_budget_mb) admits a request only if its worst case,
    prompt plus max_tokens, fits beside what the running ones have reserved.
    A bounded queue (max_waiting) refuses a request when that many are
    waiting beyond the free slots: start() raises QueueFull. And a prefix cache
    (prefix_cache): the scheduler reports per step what the cache did, and
    the engine does it to the context before the step's decode. A retired
    request's cells are kept as an entry, cut down to whole blocks of
    tokens; a request whose prompt begins with cached blocks starts from a
    share of them, or takes an entry's place, and decodes only the rest of
    its prompt. The cache then also takes the keys of the blocks that
    generated tokens fill, so the next turn of a conversation can start
    from the reply.

    Seq ids with a prefix cache. Entries hold seq ids too, so the context
    has more of them than max_seqs. Running requests still hold 0..n-1 at
    every decode, entries the ids above. A retired request that is kept
    stays under its seq id; when a running request needs that id, the entry
    is moved to a free one. Moving needs an empty seq id to move to, and
    when all slots are busy and the cache is full there would be none, so
    the cache gets one id fewer than the context has: one is always free.
    With a stream per sequence that is one more stream than max_seqs plus
    the cache's entries, and a move is a copy of a stream.

    Whenever a step leaves the context short of what the scheduler planned
    for a request, the scheduler is told the request is lost, and nothing of
    it is kept: a batch llama.cpp refused, a prompt whose decoding a
    cancellation cut short, a token planned for a request that was cancelled
    while a joiner's prompt was decoded. After a step that fails half-way
    the whole context is emptied and the cache forgets its entries.

    Requests reach the engine thread through an inbox and their events go
    back with call_soon_threadsafe(); the two sides share nothing else,
    except that count_tokens() runs on the caller's thread, which is safe
    because tokenizing only reads the vocabulary, and that the engine
    thread leaves a copy of the KV budget's numbers for stats(). A request cancelled during
    its own prefill stops at the next llama_decode() boundary, so within
    N_BATCH prompt tokens, or within one step when prefill is chunked.

    With manual=True there is no engine thread and nothing happens until the
    caller calls tick(): tests use that to place arrivals and cancellations
    at exact steps.
    """

    def __init__(
        self,
        llm,
        model_id: str,
        n_ctx: int,
        static: bool = False,
        name: str = "batched",
        manual: bool = False,
        prefill_chunk: int = 0,
        max_seqs: int | None = None,
        prefix_cache: bool = False,
        kv_budget_mb: float | None = None,
        max_waiting: int = 0,
        block_tokens: int = 32,
    ) -> None:
        self._llm = llm
        self.model_id = model_id
        self.n_ctx = n_ctx  # the most one request may hold, prompt and completion together
        self.name = name
        self.max_seqs = llm.n_seq_max if max_seqs is None else max_seqs  # requests decoded together
        if prefix_cache and static:
            raise ValueError("static batching has no prefix cache")
        if prefix_cache and llm.n_seq_max < self.max_seqs + 2:
            raise ValueError(
                f"a prefix cache needs a seq id for an entry and one that stays free beyond max_seqs={self.max_seqs}, "
                f"but the context has {llm.n_seq_max}"
            )
        if max_waiting < 0:
            raise ValueError(f"max_waiting must be >= 0, got {max_waiting}")
        self._static = static
        self._manual = manual
        self._prefill_chunk = prefill_chunk
        self._prefix_cache = prefix_cache
        self._block_tokens = block_tokens
        self._kv_budget_mb = kv_budget_mb
        self._max_waiting = max_waiting  # 0 = no bound
        self._inbox: queue.SimpleQueue = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._stop = False
        self._seqs: list[BatchedGeneration] = []  # the running requests; the index is the seq id
        self._cache: PrefixCache | None = None  # set by load()
        self._kept: dict[BatchedGeneration, int] = {}  # the cache's entries, by the request that left them: seq id
        # The event loop's side of stats(): requests not yet admitted, requests with a slot, requests refused.
        self._waiting: set[BatchedGeneration] = set()
        self._running: set[BatchedGeneration] = set()
        self._rejected = 0
        self._kv_stats: dict | None = None  # the engine thread's copy of the budget's numbers, replaced after every step
        # For checks: called with (generation, logits row) before each token is chosen.
        self.on_logits: Callable | None = None
        # What the work cost, logged by close(): per number of sequences decoded together, [steps, seconds].
        self._decode_cost: dict[int, list] = {}
        self._prefill_cost = [0, 0.0]  # prompt tokens, seconds: prompts decoded whole
        # Steps that carried a chunk of a prompt, per number of sequences that got a token: [steps, seconds, prompt tokens].
        self._chunk_cost: dict[int, list] = {}
        # Since the engine was last idle: requests retired, and the longest time between two tokens of one request.
        self._busy = [0, 0.0]

    def load(self) -> None:
        llm = self._llm
        llm.load()
        self.n_ctx = min(self.n_ctx, llm.n_ctx_seq)
        cells = llm.n_ctx
        if self._prefix_cache:
            unified = getattr(llm, "kv_unified", False)
            self._cache = PrefixCache(self._block_tokens, "unified" if unified else "streams", seq_ids=llm.n_seq_max - 1)
            if not unified:
                cells -= llm.n_ctx_seq  # the stream of the seq id that stays free
        bytes_per_token = getattr(llm, "kv_bytes_per_token", None)
        if bytes_per_token:
            budget = KVBudget.for_context(cells, bytes_per_token, self._kv_budget_mb, cache=self._cache)
        elif self._kv_budget_mb is None:
            budget = KVBudget(cells, cache=self._cache)
        else:
            raise ValueError("a KV budget in MiB needs a model that says how many bytes a token takes")
        # A request larger than the budget could never be admitted: the API refuses it as too long.
        self.n_ctx = min(self.n_ctx, budget.capacity)
        self._scheduler = Scheduler(
            self.max_seqs,
            budget,
            static=self._static,
            prefill_chunk=self._prefill_chunk,
            max_waiting=self._max_waiting + self.max_seqs if self._max_waiting else None,
        )
        self._kv_stats = budget.stats()
        if self._cache is not None:
            log.info(
                "prefix cache: blocks of %d tokens, %d seq ids for requests, %d for retained prefixes, 1 kept free (%s)",
                self._cache.block_tokens,
                self.max_seqs,
                llm.n_seq_max - self.max_seqs - 1,
                self._cache.layout,
            )
        if not self._manual:
            self._thread = threading.Thread(target=self._run, name="engine", daemon=True)
            self._thread.start()

    def close(self) -> None:
        if self._thread is not None:
            self._inbox.put(("stop", None))
            self._thread.join()
            self._thread = None
        for n, (steps, seconds) in sorted(self._decode_cost.items()):
            log.info("decode steps of %d sequences: %d, mean %.1f ms", n, steps, 1000 * seconds / steps)
        log.info("prefill: %d prompt tokens in %.1f s", *self._prefill_cost)
        for n, (steps, seconds, tokens) in sorted(self._chunk_cost.items()):
            log.info(
                "steps with a prompt chunk and %d tokens out: %d, mean %.1f ms, %d prompt tokens",
                n,
                steps,
                1000 * seconds / steps,
                tokens,
            )
        self._llm.close()

    def count_tokens(self, messages: list[Message]) -> int:
        return len(self._llm.tokenize(messages))

    def start(self, messages: list[Message], params: GenParams) -> BatchedGeneration:
        """Queue a request. Call from the event loop.

        Raises QueueFull when max_waiting requests are waiting already, not
        counting as many as there are free slots: those only wait for the
        engine's next step, which can be a long prefill away. The counts are
        the event loop's own, so the refusal does not wait for the engine
        thread. The scheduler's bound is the most that can pass here, so it
        does not come into play."""
        # A static batch takes nobody in before it has ended.
        free = 0 if self._static and self._running else self.max_seqs - len(self._running)
        if self._max_waiting and len(self._waiting) >= self._max_waiting + free:
            self._rejected += 1
            raise QueueFull(
                f"{len(self._waiting)} requests are waiting already and {free} slots are free (max_waiting={self._max_waiting})"
            )
        generation = BatchedGeneration(self, messages, params)
        self._waiting.add(generation)

        def admitted(future: asyncio.Future) -> None:
            self._waiting.discard(generation)
            if not (future.cancelled() or generation.finished.done()):
                self._running.add(generation)

        generation.admitted.add_done_callback(admitted)
        generation.finished.add_done_callback(lambda _: self._running.discard(generation))
        self._inbox.put(("submit", generation))
        return generation

    def stats(self) -> dict:
        """For /metrics. Call from the event loop.

        running: requests that hold a slot. waiting: requests started and not
        yet admitted. rejected: requests start() refused with QueueFull. kv:
        KVBudget.stats() as of the engine's last step, None before load()."""
        return {
            "running": len(self._running),
            "max_seqs": self.max_seqs,
            "waiting": len(self._waiting),
            "rejected": self._rejected,
            "kv": self._kv_stats,
        }

    # Everything below runs on the engine thread (with manual=True, on the caller's).

    def tick(self) -> None:
        """One turn of the engine loop: take in what has arrived, then run
        one scheduler step if there is anything to do."""
        if not self._drain() or self._scheduler.idle:
            return
        result = self._scheduler.step()
        try:
            self._step(result)
        except Exception as exc:
            # A bug, not a refused batch. The step may have stopped half-way, so nothing the engine
            # holds can be trusted: every request with a slot fails and the context starts empty.
            log.exception("engine step failed")
            for generation, *_ in (*result.retired, *result.advanced, *result.prefilled):
                generation.seq_id = None
                self._drop(generation, exc)  # does nothing to a request that had already ended
                generation._resolve(generation.admitted)
                generation._resolve(generation.finished)
            self._seqs = []
            self._kept = {}
            for seq_id in range(self._llm.n_seq_max):
                self._llm.clear(seq_id)
            self._scheduler.context_lost()  # nothing of these requests is kept, and the cache's entries are gone
        self._kv_stats = self._scheduler.budget.stats()
        self._busy[0] += len(result.retired)
        if self._scheduler.idle:
            log.info("idle after %d requests: longest pause between two tokens of a request %.0f ms", self._busy[0], 1000 * self._busy[1])
            self._busy = [0, 0.0]

    def _run(self) -> None:
        while self._drain(wait=self._scheduler.idle):
            self.tick()
        closed = RuntimeError("the engine was closed")
        for generation in [*self._seqs, *(seq.id for seq in self._scheduler.waiting)]:
            self._drop(generation, closed)
            generation._resolve(generation.finished)  # no step will retire it now

    def _drain(self, wait: bool = False) -> bool:
        """Take in what the inbox holds, blocking for the first message if
        `wait`. False once the engine has been told to stop."""
        while not self._stop:
            try:
                kind, generation = self._inbox.get(wait)
            except queue.Empty:
                break
            wait = False
            if kind == "stop":
                self._stop = True
            elif kind == "submit":
                self._submit(generation)
            else:
                self._drop(generation)
        return not self._stop

    def _submit(self, generation: BatchedGeneration) -> None:
        try:
            generation.prompt = self._llm.tokenize(generation.messages)
            if not generation.prompt:
                raise ValueError("the request has no prompt tokens")
            needed = len(generation.prompt) + generation.params.max_tokens
            if needed > self.n_ctx:
                raise ValueError(f"the request needs {needed} tokens but a sequence has {self.n_ctx}")
            seq = Seq(generation, len(generation.prompt), generation.params.max_tokens)
            if self._cache is not None:
                generation.hasher = BlockHasher(self._cache.block_tokens)
                seq.block_keys = generation.hasher.feed(generation.prompt)
            generation.seq = self._scheduler.submit(seq)
        except Exception as exc:
            self._drop(generation, exc)

    def _drop(self, generation: BatchedGeneration, error: Exception | None = None) -> None:
        """End a request that gets no more tokens: cancelled, or failed with `error`."""
        if generation.ended:
            return
        generation.ended = True
        if error is not None:
            generation._send(("error", error))
        generation._send(None)
        if generation.seq is not None:
            self._scheduler.cancel(generation)
        if generation.seq_id is None:  # there is nothing to retire
            generation._resolve(generation.admitted)
            generation._resolve(generation.finished)

    def _step(self, result: StepResult) -> None:
        if self._cache is not None:
            self._place(result)
        else:
            for generation, _ in result.retired:
                self._retire(generation)
            for generation, _ in result.admitted:
                generation.seq_id = len(self._seqs)
                self._seqs.append(generation)
                generation._resolve(generation.admitted)
        if result.admitted:
            log.info(
                "step %d: admitted %d, %d running, %d waiting",
                result.step,
                len(result.admitted),
                len(result.advanced),
                len(self._scheduler.waiting),
            )
        chunks = {generation: tokens for generation, _, tokens in result.prefilled}
        whole = set()  # admitted with their prompt decoded on the spot: they have their token for this step
        for generation, _ in result.admitted:
            params = generation.params
            constraint = () if params.constraint is None else (params.constraint,)
            try:
                self._llm.set_sampler(generation.seq_id, params.temperature, params.top_p, params.seed, *constraint)
            except Exception as exc:  # a grammar llama.cpp refuses costs its own request, not the others
                log.exception("no sampler for seq id %d", generation.seq_id)
                self._drop(generation, exc)
                continue
            if not self._prefill_chunk:
                self._prefill(generation)
                whole.add(generation)
        feed = {}
        for generation, _ in result.advanced:
            if generation in whole:
                continue
            if generation.ended:
                # Cancelled while a joiner's prompt was decoded, after the step was planned: the plan
                # counts a token of this step that the context will not get.
                self._scheduler.cancel(generation, lost=True)
                continue
            feed[generation.seq_id] = [generation.last_token]
        for generation, tokens in chunks.items():  # also for a request in `advanced`: its prompt ends in this step
            feed[generation.seq_id] = generation.prompt[generation.prefilled : generation.prefilled + tokens]
        started = time.perf_counter()
        if feed and (logits := self._decode(feed)) is not None:
            for generation, tokens in chunks.items():
                generation.prefilled += tokens
            out = 0
            for generation, _ in result.advanced:
                if generation not in whole and not generation.ended:
                    self._next_token(generation, logits[generation.seq_id])
                    out += 1
            seconds = time.perf_counter() - started
            if chunks:
                cost = self._chunk_cost.setdefault(out, [0, 0.0, 0])
                cost[2] += sum(chunks.values())
            else:
                cost = self._decode_cost.setdefault(out, [0, 0.0])
            cost[0] += 1
            cost[1] += seconds

    def _place(self, result: StepResult) -> None:
        """With a prefix cache, the part of a step before any decode: retire, do what the cache did
        (StepResult.cache, in order) and give the admitted requests their seq ids. Afterwards the
        requests that were running hold 0..m-1 and those admitted in this step the ids above them,
        as without a cache. The class docstring has the rules."""
        if not (result.retired or result.admitted or result.cache):
            return
        llm, kept = self._llm, self._kept
        retained = {op[1]: op[2] for op in result.cache if op[0] == "retain"}
        ids = dict(enumerate(self._seqs))  # seq id -> running request, while they are reordered
        for generation, _ in result.retired:
            if generation.seq_id is None:
                continue  # it was failed by a step that went wrong, and its cells went with it
            seq_id, generation.seq_id = generation.seq_id, None
            del ids[seq_id]
            if generation in retained:
                llm.trim(seq_id, retained[generation])
                kept[generation] = seq_id
            else:
                llm.clear(seq_id)
            generation._resolve(generation.finished)

        def spare() -> int:
            """The highest seq id nothing holds. There always is one: the cache has one id fewer than the context."""
            held = set(ids) | set(kept.values())
            return max(seq_id for seq_id in range(llm.n_seq_max) if seq_id not in held)

        def vacate(n: int) -> int:
            """The lowest seq id under n that no running request holds, emptied if an entry was there."""
            seq_id = next(seq_id for seq_id in range(n) if seq_id not in ids)
            for entry, at in kept.items():
                if at == seq_id:
                    kept[entry] = spare()
                    llm.move(seq_id, kept[entry])
                    break
            return seq_id

        def close_up(n: int) -> None:
            """Move the running requests above n-1 down, into the ids under n that no running request holds."""
            for seq_id in sorted((seq_id for seq_id in ids if seq_id >= n), reverse=True):
                to = vacate(n)  # while the request still counts as holding seq_id: an entry must not be moved there
                llm.move(seq_id, to)
                ids[to] = ids.pop(seq_id)
                ids[to].seq_id = to

        close_up(len(ids))  # first those that go on: one decode has them all, the newcomers' prompts apart
        n = len(ids) + len(result.admitted)
        for op in result.cache:
            if op[0] == "trim":
                llm.trim(kept[op[1]], op[2])
            elif op[0] == "drop":
                llm.clear(kept.pop(op[1]))
            elif op[0] == "move":  # the request takes the entry's place: its seq id and its first cells
                _, generation, entry, tokens = op
                generation.seq_id = kept.pop(entry)
                llm.trim(generation.seq_id, tokens)
                ids[generation.seq_id] = generation
            elif op[0] == "share":  # the request starts with a copy of the first cells of a running request or an entry
                _, generation, source, tokens = op
                generation.seq_id = vacate(n)  # which may move the source: look it up afterwards
                llm.share(kept[source] if source in kept else source.seq_id, generation.seq_id, tokens)
                ids[generation.seq_id] = generation
        for generation, _ in result.admitted:
            if generation.seq_id is None:  # nothing cached for it
                generation.seq_id = vacate(n)
                ids[generation.seq_id] = generation
            generation.prefilled = generation.seq.cached_tokens
            generation._resolve(generation.admitted)
        close_up(n)  # a request that took an entry's place has the entry's seq id
        self._seqs = [ids[seq_id] for seq_id in range(n)]

    def _retire(self, generation: BatchedGeneration) -> None:
        """Drop the request's KV cells and close the gap its seq id leaves."""
        if generation.seq_id is None:
            return  # it was failed by a step that went wrong, and its cells went with it
        seq_id, generation.seq_id = generation.seq_id, None
        self._llm.clear(seq_id)
        last = self._seqs.pop()
        if last is not generation:
            self._llm.move(last.seq_id, seq_id)
            self._seqs[seq_id] = last
            last.seq_id = seq_id
        generation._resolve(generation.finished)

    def _prefill(self, generation: BatchedGeneration) -> None:
        """Pause-the-world prefill: the whole prompt now, and the request's first token from it."""
        seq_id = generation.seq_id  # ids only change when a step retires
        started = time.perf_counter()
        logits = None
        for start in range(generation.prefilled, len(generation.prompt), N_BATCH):  # from what the prefix cache had
            # Between the llama_decode()s of a long prompt, hear cancellations.
            if not self._drain() or generation.ended:
                # The plan has the whole prompt in the context, and it is not there.
                self._scheduler.cancel(generation, lost=True)
                return
            logits = self._decode({seq_id: generation.prompt[start : start + N_BATCH]})
            if logits is None:
                return
        self._next_token(generation, logits[seq_id])
        self._prefill_cost[0] += len(generation.prompt) - generation.prefilled
        self._prefill_cost[1] += time.perf_counter() - started

    def _decode(self, feed: dict[int, list[int]]) -> dict | None:
        """decode(), or None after failing the requests in the feed: a batch
        llama.cpp refuses costs its own sequences, not the others."""
        try:
            return self._llm.decode(feed)
        except Exception as exc:
            log.exception("decode failed for seq ids %s", sorted(feed))
            for seq_id in feed:
                self._drop(self._seqs[seq_id], exc)
                # Its cells are gone, or short of the plan: nothing of it may be kept, also if it had ended.
                self._scheduler.cancel(self._seqs[seq_id], lost=True)
            return None

    def _next_token(self, generation: BatchedGeneration, row) -> None:
        if self.on_logits is not None:
            self.on_logits(generation, row)
        token = self._llm.sample(generation.seq_id)
        now = time.perf_counter()
        if generation.token_at:
            self._busy[1] = max(self._busy[1], now - generation.token_at)
        generation.token_at = now
        if self._llm.is_eog(token):
            return self._finish(generation, "stop")
        generation.completion_tokens += 1
        text, stopped = generation.matcher.feed(generation.decoder.decode(self._llm.piece(token, generation.spelled)))
        if text:
            generation._send(("delta", text))
        if stopped:
            self._finish(generation, "stop")
        elif generation.completion_tokens >= generation.params.max_tokens:
            self._finish(generation, "length")
        else:
            generation.last_token = token
            if generation.hasher is not None:  # the token is decoded in the next step: the cache may keep the reply too
                generation.seq.block_keys.extend(generation.hasher.feed([token]))

    def _finish(self, generation: BatchedGeneration, reason: str) -> None:
        if tail := generation.matcher.flush():  # text held back as a possible stop sequence; none after a real one
            generation._send(("delta", tail))
        cached = generation.seq.cached_tokens if self._cache is not None else None
        generation._send(("done", GenResult(len(generation.prompt), generation.completion_tokens, reason, cached)))
        generation._send(None)
        generation.ended = True
        self._scheduler.finish(generation)  # False when max_tokens ended it: the scheduler counted that itself
