"""Engine interface, the llama.cpp and mock implementations, and the
thread-to-event-loop bridge the API consumes.

An engine's generate_stream() is a BLOCKING generator: it yields
("delta", text) events and finishes with one ("done", GenResult).
"""

import abc
import asyncio
import codecs
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import closing
from dataclasses import dataclass

from .config import Config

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


async def astream(
    engine: EngineBase, messages: list[Message], params: GenParams
) -> AsyncIterator[Event]:
    """Run engine.generate_stream() in a worker thread and yield its events on
    the event loop.

    Closing this generator early (aclose() or task cancellation) stops
    generation after the token in flight and waits for the worker to exit, so
    the engine is idle by the time control returns to the caller.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    cancel = threading.Event()

    def worker() -> None:
        try:
            with closing(engine.generate_stream(messages, params)) as events:
                for event in events:
                    if cancel.is_set():
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, event)
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    done = loop.run_in_executor(None, worker)
    try:
        while (event := await queue.get()) is not None:
            if event[0] == "error":
                raise event[1]
            yield event
    finally:
        cancel.set()
        await done
