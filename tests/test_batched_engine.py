"""The batched engine: scheduler steps turned into decodes on a toy model,
static and continuous batching through the API on the mock, and the tiny
real model against the sequential engine."""

import asyncio
import ctypes
import time
from contextlib import asynccontextmanager, closing
from dataclasses import replace

import llama_cpp
import numpy as np
import pytest

from bench.loadgen import WORDS
from server.api import create_app
from server.config import Config
from server.engine import (
    N_BATCH,
    BatchedEngine,
    BatchedLlama,
    GenParams,
    GenResult,
    LlamaEngine,
    MockBatched,
    MockEngine,
    build_engine,
    generate_static,
)
from server.scheduler import Scheduler, Seq
from test_api import MESSAGES, PROMPT_TOKENS, chat, client_for, parse_sse, stream_until_disconnect
from test_batching import CONVERSATIONS, MAX_NEW, TINY_CONFIG, FakeLlama, needs_tiny_model, prompts_of

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def until(condition, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting"
        await asyncio.sleep(0.001)


async def reply(generation) -> tuple[str, GenResult | None]:
    text, result = [], None
    async for kind, payload in generation.events():
        if kind == "delta":
            text.append(payload)
        else:
            result = payload
    return "".join(text), result


# --- hand-stepped, on a toy model that notices any mix-up between sequences ---


class Toy(FakeLlama):
    """FakeLlama with the rest of what BatchedEngine asks of a model. A
    request's "messages" are its prompt tokens and a token's text is its
    number, so a reply reads back as token ids."""

    def __init__(self, n_seq_max, n_ctx_seq=256, ends=lambda held: False):
        super().__init__(n_seq_max, n_ctx_seq, ends)
        self.n_ctx = n_ctx_seq * n_seq_max
        self.before_decode = lambda feed: None

    def load(self):
        pass

    def close(self):
        pass

    def tokenize(self, messages):
        return list(messages)

    def set_sampler(self, seq, temperature, top_p, seed):
        pass

    def decode(self, feed):
        self.before_decode(feed)
        self.logits = super().decode(feed)
        return self.logits

    def sample(self, seq):
        return int(self.logits[seq].argmax())

    def piece(self, token, special=False):
        return f"{token} ".encode()


def tokens_of(text: str) -> list[int]:
    return [int(t) for t in text.split()]


def manual_engine(llm, static: bool = False, prefill_chunk: int = 0) -> BatchedEngine:
    engine = BatchedEngine(llm, "toy", llm.n_ctx_seq, static=static, manual=True, prefill_chunk=prefill_chunk)
    engine.load()
    return engine


def start_all(engine, prompts, max_new):
    return [engine.start(p, GenParams(max_tokens=m, temperature=0.0)) for p, m in zip(prompts, max_new)]


async def drive(engine, *generations, limit: int = 2000) -> None:
    """Tick until every generation has left the engine."""
    for _ in range(limit):
        if all(g.finished.done() for g in generations):
            return
        engine.tick()
        await asyncio.sleep(0)
    raise AssertionError("the engine did not finish")


def model_calls(llm, since: int) -> list:
    """What the engine has asked of the model since; a decode is shown by its seq ids."""
    return [(call[0], sorted(call[1])) if call[0] == "decode" else call for call in llm.calls[since:]]


@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("max_new, slots", [([5, 3, 8], 2), ([100, 5, 5, 5], 2), ([2, 9, 3, 1, 7, 7, 2], 3), ([4], 2)])
async def test_each_tick_does_what_the_scheduler_plans_for_that_step(static, max_new, slots):
    prompts = prompts_of(*range(2, 2 + len(max_new)))
    plan = Scheduler(slots, static=static)
    for i, (prompt, n) in enumerate(zip(prompts, max_new)):
        plan.submit(Seq(i, len(prompt), n))

    llm = Toy(slots)
    engine = manual_engine(llm, static)
    generations = start_all(engine, prompts, max_new)
    ids: list[int] = []  # the request under each seq id: the running ones always hold 0..n-1
    for step in plan.run():
        seen = len(llm.calls)
        engine.tick()
        expected = []
        for i, _ in step.retired:
            gap = ids.index(i)
            expected.append(("clear", gap))
            last = ids.pop()
            if last != i:  # the request with the highest id takes the place of the retired one
                expected.append(("move", len(ids), gap))
                ids[gap] = last
        for i, _ in step.admitted:  # each prompt in a llama_decode() of its own, under the next id
            expected.append(("decode", {len(ids): prompts[i]}))
            ids.append(i)
        joined = {i for i, _ in step.admitted}
        together = sorted(ids.index(i) for i, _ in step.advanced if i not in joined)
        assert together == list(range(len(together)))  # so llama.cpp computes them in one pass
        calls = llm.calls[seen:]
        assert calls[: len(expected)] == expected
        # then one llama_decode() for everything that was already running
        assert model_calls(llm, seen + len(expected)) == ([("decode", together)] if together else [])

    seen = len(llm.calls)
    engine.tick()
    assert llm.calls[seen:] == []  # idle
    replies = [await reply(g) for g in generations]
    assert [len(tokens_of(text)) for text, _ in replies] == max_new
    assert [result for _, result in replies] == [GenResult(len(p), n, "length") for p, n in zip(prompts, max_new)]


@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("slots", [1, 2, 3, 5])
async def test_a_request_generates_the_same_tokens_alone_and_in_any_company(static, slots):
    prompts = prompts_of(3, 5, 2, 4, 6, 3, 2)
    max_new = [6, 8, 9, 4, 7, 1, 12]

    def ends(held):  # the second prompt's turn ends after two tokens, the fifth's after three
        return (held[0], len(held)) in {(prompts[1][0], len(prompts[1]) + 2), (prompts[4][0], len(prompts[4]) + 3)}

    alone = generate_static(FakeLlama(1, ends=ends), prompts, max_new, 1)
    engine = manual_engine(Toy(slots, ends=ends), static)
    generations = start_all(engine, prompts, max_new)
    await drive(engine, *generations)
    replies = [await reply(g) for g in generations]
    assert [tokens_of(text) for text, _ in replies] == alone.outputs
    assert [result.finish_reason for _, result in replies] == alone.finish_reasons
    assert [result.completion_tokens for _, result in replies] == [len(output) for output in alone.outputs]
    assert alone.finish_reasons.count("stop") == 2


async def test_a_retired_request_is_replaced_by_the_one_with_the_highest_seq_id():
    prompts = prompts_of(2, 3, 4, 5)
    max_new = [2, 9, 9, 9]
    alone = generate_static(FakeLlama(1), prompts, max_new, 1).outputs
    llm = Toy(3)
    engine = manual_engine(llm)
    a, b, c, d = start_all(engine, prompts, max_new)
    engine.tick()  # a, b and c take ids 0, 1 and 2
    engine.tick()  # a has its two tokens
    seen = len(llm.calls)
    engine.tick()
    # a is retired and c moves from id 2 into its place; d, which was waiting, takes id 2; b and c go on together
    assert model_calls(llm, seen) == [("clear", 0), ("move", 2, 0), ("decode", [2]), ("decode", [0, 1])]
    assert llm.calls[seen + 2] == ("decode", {2: prompts[3]})
    await drive(engine, a, b, c, d)
    assert [tokens_of((await reply(g))[0]) for g in (a, b, c, d)] == alone


async def test_end_of_turn_frees_the_slot_for_the_next_request_at_the_next_step():
    prompts = prompts_of(3, 3, 3)
    llm = Toy(2, ends=lambda held: held[0] == prompts[1][0] and len(held) == 5)  # the second ends after two tokens
    engine = manual_engine(llm)
    a, b, c = start_all(engine, prompts, [10, 10, 2])
    engine.tick()  # a and b join
    engine.tick()
    engine.tick()  # b samples its end-of-turn token
    await asyncio.sleep(0)
    assert not b.finished.done()  # it keeps its slot until the next step
    seen = len(llm.calls)
    engine.tick()
    assert model_calls(llm, seen) == [("clear", 1), ("decode", [1]), ("decode", [0])]
    assert llm.calls[seen + 1] == ("decode", {1: prompts[2]})
    await drive(engine, a, b, c)
    assert (await reply(b))[1] == GenResult(3, 2, "stop")
    assert (await reply(c))[1] == GenResult(3, 2, "length")


@pytest.mark.parametrize("static", [False, True])
async def test_cancelling_a_running_request_drops_its_kv_and_leaves_the_others_alone(static):
    prompts = prompts_of(3, 4, 5)
    max_new = [8, 8, 8]
    alone = generate_static(FakeLlama(1), prompts, max_new, 1).outputs
    llm = Toy(2)
    engine = manual_engine(llm, static)
    a, b, c = start_all(engine, prompts, max_new)
    for _ in range(3):
        engine.tick()
    b.cancel()
    seen = len(llm.calls)
    engine.tick()
    await asyncio.sleep(0)
    assert b.finished.done()
    if static:  # the slot is free, but the batch is not over
        assert model_calls(llm, seen) == [("clear", 1), ("decode", [0])]
    else:  # the waiting request takes the slot in the same step
        assert model_calls(llm, seen) == [("clear", 1), ("decode", [1]), ("decode", [0])]
    await drive(engine, a, c)
    text, result = await reply(b)
    assert (len(tokens_of(text)), result) == (3, None)  # what it had produced; no "done"
    assert tokens_of((await reply(a))[0]) == alone[0]
    assert tokens_of((await reply(c))[0]) == alone[2]


async def test_cancelling_a_waiting_request_never_reaches_the_model():
    prompts = prompts_of(3, 4, 5)
    llm = Toy(1)
    engine = manual_engine(llm)
    a, b, c = start_all(engine, prompts, [3, 3, 3])
    engine.tick()
    b.cancel()
    engine.tick()
    await asyncio.sleep(0)
    assert b.finished.done() and b.admitted.done()
    await drive(engine, a, c)
    assert await reply(b) == ("", None)
    assert all(feed != {0: prompts[1]} for kind, feed in llm.calls if kind == "decode")
    assert len(tokens_of((await reply(c))[0])) == 3


async def test_a_request_cancelled_during_its_prefill_stops_at_the_next_llama_decode():
    long = list(range(1, 2 * N_BATCH + 10))  # three llama_decode()s
    llm = Toy(2, n_ctx_seq=4096)
    engine = manual_engine(llm)
    (a,) = start_all(engine, [long], [4])
    llm.before_decode = lambda feed: a.cancel()  # the client goes away while the first part is being decoded
    engine.tick()
    assert [len(feed[0]) for kind, feed in llm.calls if kind == "decode"] == [N_BATCH]
    engine.tick()
    await asyncio.sleep(0)
    assert llm.calls[-1] == ("clear", 0) and a.finished.done()
    assert await reply(a) == ("", None)


async def test_a_request_cancelled_while_another_is_prefilled_gets_no_more_tokens():
    long = list(range(100, 100 + N_BATCH + 10))  # two llama_decode()s
    llm = Toy(2, n_ctx_seq=4096)
    engine = manual_engine(llm)
    (a,) = start_all(engine, [[1, 2, 3]], [8])
    engine.tick()
    engine.tick()
    (b,) = start_all(engine, [long], [8])
    llm.before_decode = lambda feed: a.cancel()  # a's client goes away while b's prompt is being decoded
    seen = len(llm.calls)
    engine.tick()
    assert model_calls(llm, seen) == [("decode", [1]), ("decode", [1])]  # b's prompt, and no step for a
    llm.before_decode = lambda feed: None
    engine.tick()
    assert model_calls(llm, seen)[2:] == [("clear", 0), ("move", 1, 0), ("decode", [0])]  # b takes over a's id
    text, result = await reply(a)
    assert (len(tokens_of(text)), result) == (2, None)


async def test_a_refused_batch_fails_its_own_requests_and_the_engine_carries_on():
    prompts = prompts_of(3, 4, 5)
    alone = generate_static(FakeLlama(1), prompts, [6, 6, 6], 1).outputs
    llm = Toy(2)
    engine = manual_engine(llm)
    a, b, c = start_all(engine, prompts, [6, 6, 6])

    def refuse_the_second_prompt(feed):
        if feed == {1: prompts[1]}:
            raise RuntimeError("llama_decode returned 1")

    llm.before_decode = refuse_the_second_prompt
    await drive(engine, a, b, c)
    with pytest.raises(RuntimeError, match="llama_decode returned 1"):
        await reply(b)
    assert tokens_of((await reply(a))[0]) == alone[0]
    assert tokens_of((await reply(c))[0]) == alone[2]
    assert llm.held == [[], []]  # everything was retired, the failed request too


async def test_a_bug_in_a_step_fails_the_running_requests_instead_of_hanging_them():
    llm = Toy(2)
    engine = manual_engine(llm)
    a, b = start_all(engine, prompts_of(3, 3), [5, 5])
    engine.tick()
    llm.sample = lambda seq: 1 // 0
    engine.tick()
    for generation in (a, b):
        with pytest.raises(ZeroDivisionError):
            await reply(generation)
    del llm.sample
    (c,) = start_all(engine, prompts_of(4), [2])
    await drive(engine, a, b, c)
    assert (await reply(c))[1] == GenResult(4, 2, "length")


async def test_after_a_step_that_fails_half_way_the_engine_starts_again_from_an_empty_context():
    prompts = prompts_of(2, 3, 4, 5, 6)
    max_new = [2, 9, 9, 9, 4]
    alone = generate_static(FakeLlama(1), prompts, max_new, 1).outputs
    llm = Toy(3)
    engine = manual_engine(llm)
    a, b, c, d = start_all(engine, prompts[:4], max_new[:4])
    engine.tick()
    engine.tick()
    llm.move = lambda src, dst: 1 // 0
    engine.tick()  # retires a and admits d, but fails while moving c into a's place
    del llm.move
    assert tokens_of((await reply(a))[0]) == alone[0]  # a had finished before
    for generation in (b, c, d):  # d too, which the engine had not yet heard of
        with pytest.raises(ZeroDivisionError):
            await asyncio.wait_for(reply(generation), 5)
    await asyncio.sleep(0)
    assert all(g.admitted.done() and g.finished.done() for g in (a, b, c, d))
    assert llm.held == [[], [], []]
    (e,) = start_all(engine, prompts[4:], max_new[4:])
    await drive(engine, e)
    assert tokens_of((await reply(e))[0]) == alone[4]
    assert llm.calls[-1] == ("clear", 0)


async def test_a_request_too_long_for_a_sequence_is_refused_without_touching_the_model():
    llm = Toy(2, n_ctx_seq=16)
    engine = manual_engine(llm)
    (a,) = start_all(engine, [list(range(1, 11))], [7])  # 10 + 7 tokens in 16 cells
    engine.tick()
    await asyncio.sleep(0)
    assert a.admitted.done() and a.finished.done()
    with pytest.raises(ValueError, match="needs 17 tokens"):
        await reply(a)
    assert llm.calls == []


# --- chunked prefill, hand-stepped on the same toy model ---


@pytest.mark.parametrize("chunk", [1, 3, 8])
@pytest.mark.parametrize("max_new, slots", [([5, 3, 8], 2), ([100, 5, 5, 5], 2), ([2, 9, 3, 1, 7, 7, 2], 3), ([4], 2)])
async def test_with_a_prefill_chunk_each_tick_is_one_decode_of_what_the_scheduler_plans(chunk, max_new, slots):
    prompts = prompts_of(*range(2, 2 + len(max_new)))
    plan = Scheduler(slots, prefill_chunk=chunk)
    for i, (prompt, n) in enumerate(zip(prompts, max_new)):
        plan.submit(Seq(i, len(prompt), n))

    llm = Toy(slots)
    engine = manual_engine(llm, prefill_chunk=chunk)
    generations = start_all(engine, prompts, max_new)
    ids: list[int] = []  # the request under each seq id
    sent = [0] * len(prompts)  # how much of each prompt the model has been given
    for step in plan.run():
        seen = len(llm.calls)
        engine.tick()
        expected = []
        for i, _ in step.retired:
            gap = ids.index(i)
            expected.append(("clear", gap))
            last = ids.pop()
            if last != i:
                expected.append(("move", len(ids), gap))
                ids[gap] = last
        ids += [i for i, _ in step.admitted]
        calls = llm.calls[seen:]
        assert calls[: len(expected)] == expected
        if not ids:
            assert calls[len(expected) :] == []
            continue
        ((kind, feed),) = calls[len(expected) :]  # one llama_decode() for the whole step
        assert kind == "decode"
        assert sorted(feed) == list(range(len(ids)))  # every request that holds a seq id, so no gap between them
        chunks = {i: tokens for i, _, tokens in step.prefilled}
        assert sum(chunks.values()) <= chunk
        for seq_id, i in enumerate(ids):
            if i in chunks:  # the next part of its prompt, in order
                assert feed[seq_id] == prompts[i][sent[i] : sent[i] + chunks[i]]
                sent[i] += chunks[i]
            else:  # the token it was given last step
                assert len(feed[seq_id]) == 1 and sent[i] == len(prompts[i])

    seen = len(llm.calls)
    engine.tick()
    assert llm.calls[seen:] == []  # idle
    assert sent == [len(prompt) for prompt in prompts]
    replies = [await reply(g) for g in generations]
    assert [len(tokens_of(text)) for text, _ in replies] == max_new
    assert [result for _, result in replies] == [GenResult(len(p), n, "length") for p, n in zip(prompts, max_new)]


@pytest.mark.parametrize("chunk", [1, 4, 100])
@pytest.mark.parametrize("slots", [1, 2, 3, 5])
async def test_with_a_prefill_chunk_a_request_generates_the_same_tokens_alone_and_in_any_company(chunk, slots):
    prompts = prompts_of(3, 5, 2, 4, 6, 3, 2)
    max_new = [6, 8, 9, 4, 7, 1, 12]

    def ends(held):  # the second prompt's turn ends after two tokens, the fifth's after three
        return (held[0], len(held)) in {(prompts[1][0], len(prompts[1]) + 2), (prompts[4][0], len(prompts[4]) + 3)}

    alone = generate_static(FakeLlama(1, ends=ends), prompts, max_new, 1)
    engine = manual_engine(Toy(slots, ends=ends), prefill_chunk=chunk)
    generations = start_all(engine, prompts, max_new)
    await drive(engine, *generations)
    replies = [await reply(g) for g in generations]
    assert [tokens_of(text) for text, _ in replies] == alone.outputs
    assert [result.finish_reason for _, result in replies] == alone.finish_reasons
    assert [result.completion_tokens for _, result in replies] == [len(output) for output in alone.outputs]


async def test_a_running_request_gets_a_token_in_every_step_of_a_joiners_chunked_prefill():
    prompts = prompts_of(3, 20)
    alone = generate_static(FakeLlama(1), prompts, [12, 3], 1).outputs
    llm = Toy(2)
    engine = manual_engine(llm, prefill_chunk=6)
    (a,) = start_all(engine, prompts[:1], [12])
    engine.tick()
    (b,) = start_all(engine, prompts[1:], [3])
    seen = len(llm.calls)
    for _ in range(4):
        engine.tick()
    feeds = [feed for _, feed in llm.calls[seen:]]
    assert [len(feed[0]) for feed in feeds] == [1, 1, 1, 1]  # a goes on, one token a step
    assert [feed[1] for feed in feeds] == [prompts[1][0:6], prompts[1][6:12], prompts[1][12:18], prompts[1][18:20]]
    await asyncio.sleep(0)
    assert a._queue.qsize() == 5 and b._queue.qsize() == 1  # b's first token came with the last of its prompt
    await drive(engine, a, b)
    assert [tokens_of((await reply(g))[0]) for g in (a, b)] == alone


async def test_a_request_cancelled_part_way_through_a_chunked_prefill_frees_its_slot_at_the_next_step():
    prompts = prompts_of(3, 40, 5)
    max_new = [30, 4, 4]
    alone = generate_static(FakeLlama(1), prompts, max_new, 1).outputs
    llm = Toy(2)
    engine = manual_engine(llm, prefill_chunk=8)
    a, b, c = start_all(engine, prompts, max_new)  # two slots: c waits
    engine.tick()  # a's prompt and the first 5 tokens of b's
    engine.tick()
    llm.before_decode = lambda feed: b.cancel()  # b's client goes away while its third chunk is being decoded
    engine.tick()
    llm.before_decode = lambda feed: None
    assert [len(feed[1]) for kind, feed in llm.calls if kind == "decode"] == [5, 8, 8]
    await asyncio.sleep(0)
    assert not b.finished.done() and not c.admitted.done()
    seen = len(llm.calls)
    engine.tick()  # the very next step drops b's cells, and c takes the slot and the chunk
    assert llm.calls[seen] == ("clear", 1)
    assert model_calls(llm, seen + 1) == [("decode", [0, 1])] and llm.calls[seen + 1][1][1] == prompts[2]
    await asyncio.sleep(0)
    assert b.finished.done() and c.admitted.done()
    await drive(engine, a, c)
    assert await reply(b) == ("", None)  # 21 of its 40 prompt tokens were decoded, and nothing sampled
    assert all(feed.get(1) != prompts[1][21:29] for kind, feed in llm.calls if kind == "decode")
    assert tokens_of((await reply(a))[0]) == alone[0]
    assert tokens_of((await reply(c))[0]) == alone[2]


async def test_a_refused_step_with_a_prompt_chunk_fails_every_request_in_it_and_the_engine_carries_on():
    prompts = prompts_of(3, 12, 5)
    alone = generate_static(FakeLlama(1), prompts, [9, 9, 6], 1).outputs
    llm = Toy(2)
    engine = manual_engine(llm, prefill_chunk=4)
    a, b = start_all(engine, prompts[:2], [9, 9])
    engine.tick()

    def refuse(feed):
        raise RuntimeError("llama_decode returned 1")

    llm.before_decode = refuse  # the step with a's token and b's next chunk: one llama_decode() for both
    engine.tick()
    llm.before_decode = lambda feed: None
    for generation in (a, b):
        with pytest.raises(RuntimeError, match="llama_decode returned 1"):
            await reply(generation)
    (c,) = start_all(engine, prompts[2:], [6])
    await drive(engine, a, b, c)
    assert tokens_of((await reply(c))[0]) == alone[2]
    assert llm.held == [[], []]


async def test_a_bug_in_a_step_also_fails_the_request_that_is_part_way_through_its_prompt():
    prompts = prompts_of(3, 12, 4)
    alone = generate_static(FakeLlama(1), prompts, [5, 5, 3], 1).outputs
    llm = Toy(2)
    engine = manual_engine(llm, prefill_chunk=4)
    a, b = start_all(engine, prompts[:2], [5, 5])
    engine.tick()
    llm.sample = lambda seq: 1 // 0
    engine.tick()  # b gets a chunk and no token here, so only the plan's `prefilled` names it
    del llm.sample
    for generation in (a, b):
        with pytest.raises(ZeroDivisionError):
            await asyncio.wait_for(reply(generation), 5)
    await asyncio.sleep(0)
    assert all(g.admitted.done() and g.finished.done() for g in (a, b))
    assert llm.held == [[], []]
    (c,) = start_all(engine, prompts[2:], [3])
    await drive(engine, c)
    assert tokens_of((await reply(c))[0]) == alone[2]


async def test_closing_the_engine_fails_what_is_still_running_or_waiting():
    llm = MockBatched(1, token_delay_s=0.01, reply_tokens=10_000)
    engine = BatchedEngine(llm, "mock", llm.n_ctx_seq)
    engine.load()
    running = engine.start(MESSAGES, GenParams(max_tokens=4000))
    waiting = engine.start(MESSAGES, GenParams(max_tokens=10))
    await running.admitted
    await asyncio.to_thread(engine.close)
    for generation in (running, waiting):
        with pytest.raises(RuntimeError, match="engine was closed"):
            await reply(generation)
        await asyncio.wait_for(generation.finished, 1)


# --- through the API, on the mock ---


class Recording(MockBatched):
    """MockBatched that writes down what the engine asks of it."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = []

    def decode(self, feed):
        self.calls.append(("decode", {slot: len(tokens) for slot, tokens in feed.items()}))
        return super().decode(feed)

    def clear(self, seq):
        self.calls.append(("clear", seq))
        super().clear(seq)

    @property
    def prefills(self) -> int:
        return sum(1 for kind, arg in self.calls if kind == "decode" and PROMPT_TOKENS in arg.values())

    @property
    def clears(self) -> list[int]:
        return [arg for kind, arg in self.calls if kind == "clear"]


@asynccontextmanager
async def serving(static: bool = False, max_seqs: int = 2, manual: bool = False, prefill_chunk: int = 0, **mock_kwargs):
    llm = Recording(max_seqs, **mock_kwargs)
    name = "mock-static" if static else "mock-continuous"
    engine = BatchedEngine(
        llm, "mock", llm.n_ctx_seq, static=static, name=name, manual=manual, prefill_chunk=prefill_chunk
    )
    engine.load()  # ASGITransport does not run the app's lifespan
    app = create_app(Config(engine="mock"), engine)
    try:
        async with client_for(app) as client:
            yield app, client, engine, llm
    finally:
        engine.close()


async def metric(client, name: str):
    return (await client.get("/metrics")).json()[name]


def comparable(resp):
    """A response without what differs from one request to the next."""
    if resp.headers["content-type"].startswith("text/event-stream"):
        return [{k: v for k, v in chunk.items() if k not in ("id", "created")} for chunk in parse_sse(resp)]
    return {k: v for k, v in resp.json().items() if k not in ("id", "created")}


BODIES = [
    {},
    {"max_tokens": 5},
    {"max_completion_tokens": 1},
    {"stop": " w5"},
    {"stop": ["zzz", "w6", " w2"]},
    {"stop": "w2 w3"},
    {"stop": " w7x"},
    {"stream": True},
    {"stream": True, "stop": "w2 w3"},
    {"stream": True, "max_tokens": 3},
    {"stream": True, "stream_options": {"include_usage": True}},
]


@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("max_seqs", [1, 2, 16])
async def test_batched_engine_answers_like_the_sequential_one(static, max_seqs):
    async with client_for(create_app(Config(engine="mock"), MockEngine(reply_tokens=8))) as sequential:
        want = [comparable(await chat(sequential, **body)) for body in BODIES]
    async with serving(static, max_seqs, reply_tokens=8) as (app, client, engine, llm):
        got = [comparable(resp) for resp in await asyncio.gather(*[chat(client, **body) for body in BODIES])]
        assert got == want
        await until(lambda: len(llm.clears) == len(BODIES))  # every sequence's KV was dropped
        assert await metric(client, "tokens_generated_total") == 8 + 5 + 1 + 6 + 3 + 4 + 8 + 8 + 4 + 3 + 8
        assert await metric(client, "engine") == ("mock-static" if static else "mock-continuous")


@pytest.mark.parametrize("prefill_chunk", [2, 4, 256])
@pytest.mark.parametrize("max_seqs", [1, 2, 16])
async def test_with_a_prefill_chunk_the_batched_engine_answers_like_the_sequential_one(max_seqs, prefill_chunk):
    async with client_for(create_app(Config(engine="mock"), MockEngine(reply_tokens=8))) as sequential:
        want = [comparable(await chat(sequential, **body)) for body in BODIES]
    async with serving(max_seqs=max_seqs, prefill_chunk=prefill_chunk, reply_tokens=8) as (app, client, engine, llm):
        got = [comparable(resp) for resp in await asyncio.gather(*[chat(client, **body) for body in BODIES])]
        assert got == want
        await until(lambda: len(llm.clears) == len(BODIES))
        assert await metric(client, "tokens_generated_total") == 8 + 5 + 1 + 6 + 3 + 4 + 8 + 8 + 4 + 3 + 8
        prompt_tokens = sum(n for kind, feed in llm.calls if kind == "decode" for n in feed.values() if n > 1)
        if prefill_chunk < PROMPT_TOKENS:  # a 1-token feed can be the end of a prompt; with 256 every prompt is one feed
            assert max(n for kind, feed in llm.calls if kind == "decode" for n in feed.values()) == prefill_chunk
        else:
            assert prompt_tokens == len(BODIES) * PROMPT_TOKENS


async def queue_in_order(client, *bodies) -> list[asyncio.Task]:
    """Send the requests one by one, each only once the one before is in the engine's queue."""
    tasks = []
    for n, body in enumerate(bodies, start=1):
        tasks.append(asyncio.create_task(chat(client, **body)))
        while await metric(client, "queue_depth") < n:
            await asyncio.sleep(0.001)
    return tasks


async def ticks(engine, n: int) -> None:
    for _ in range(n):
        engine.tick()
    await asyncio.sleep(0.05)  # let the responses get out


@pytest.mark.parametrize("ends_early", [{"max_tokens": 2}, {"stop": " w1"}])
async def test_continuous_admits_into_a_freed_slot_and_static_waits_for_the_batch(ends_early):
    bodies = [{"max_tokens": 12}, ends_early, ends_early, ends_early]

    async with serving(static=False, manual=True) as (app, client, engine, llm):
        long, first, second, third = await queue_in_order(client, *bodies)
        assert await metric(client, "queue_depth") == 4
        await ticks(engine, 1)
        assert await metric(client, "queue_depth") == 2  # two slots, two admitted
        await ticks(engine, 1)
        assert first.done() and not second.done()
        await ticks(engine, 2)  # the second takes the first's slot at step 3 and is done at step 4
        assert second.done() and not third.done() and not long.done()
        await ticks(engine, 2)
        assert third.done() and not long.done()
        assert llm.calls[:9] == [
            ("decode", {0: PROMPT_TOKENS}),
            ("decode", {1: PROMPT_TOKENS}),
            ("decode", {0: 1, 1: 1}),
            ("clear", 1),
            ("decode", {1: PROMPT_TOKENS}),
            ("decode", {0: 1}),
            ("decode", {0: 1, 1: 1}),
            ("clear", 1),
            ("decode", {1: PROMPT_TOKENS}),
        ]
        await ticks(engine, 7)
        assert long.result().json()["usage"]["completion_tokens"] == 12
        assert (await metric(client, "queue_depth"), await metric(client, "requests_active")) == (0, 0)
        assert llm.clears == [1, 1, 1, 0]

    async with serving(static=True, manual=True) as (app, client, engine, llm):
        long, first, second, third = await queue_in_order(client, *bodies)
        await ticks(engine, 2)
        assert first.done()
        await ticks(engine, 10)  # 12 steps: the long request has all its tokens
        assert long.done() and not second.done() and not third.done()
        assert await metric(client, "queue_depth") == 2
        assert llm.prefills == 2
        await ticks(engine, 2)  # the next batch: both short requests together
        assert second.done() and third.done()
        assert llm.calls[-3:] == [("decode", {0: PROMPT_TOKENS}), ("decode", {1: PROMPT_TOKENS}), ("decode", {0: 1, 1: 1})]

    for resp in (first.result(), second.result(), third.result()):
        assert resp.json()["choices"][0]["message"]["content"] == ("w0" if "stop" in ends_early else "w0 w1")


async def test_with_a_prefill_chunk_the_running_request_is_decoded_in_every_step_of_a_joiners_prefill():
    async with serving(manual=True, prefill_chunk=4) as (app, client, engine, llm):
        long, short = await queue_in_order(client, {"max_tokens": 12}, {"max_tokens": 2})
        await ticks(engine, 1)
        assert await metric(client, "queue_depth") == 1  # the second waits for a step with room in its chunk
        await ticks(engine, 2)
        assert await metric(client, "queue_depth") == 0
        await ticks(engine, 3)
        assert llm.calls == [
            ("decode", {0: 4}),  # the first prompt, 9 tokens, 4 a step
            ("decode", {0: 4}),
            ("decode", {0: 1, 1: 3}),  # its last token gives its first reply token; what is left of the chunk starts the second
            ("decode", {0: 1, 1: 4}),
            ("decode", {0: 1, 1: 2}),
            ("decode", {0: 1, 1: 1}),
        ]
        assert short.done() and not long.done()
        assert short.result().json()["choices"][0]["message"]["content"] == "w0 w1"
        await ticks(engine, 9)
        assert long.result().json()["usage"] == {"prompt_tokens": 9, "completion_tokens": 12, "total_tokens": 21}
        assert llm.clears == [1, 0]


@pytest.mark.parametrize("stream", [True, False])
async def test_disconnect_during_a_chunked_prefill_frees_the_slot_and_the_neighbour_keeps_going(stream):
    long_prompt = [{"role": "user", "content": " ".join(["word"] * 400)}]  # 401 tokens: 101 steps of 4, a second
    kwargs = {"reply_tokens": 300, "token_delay_s": 0.01, "prefill_chunk": 4}
    async with serving(**kwargs) as (app, client, engine, llm):
        neighbour = asyncio.create_task(chat(client, max_tokens=80))
        await until(lambda: ("decode", {0: 1}) in llm.calls)  # the neighbour is generating
        got = await stream_until_disconnect(app, {"messages": long_prompt, "stream": stream}, disconnect_after_s=0.15)
        assert got.count(b"data: ") == (1 if stream else 0)  # the role chunk at most: no token before the prompt is in
        await until(lambda: llm.clears == [1])  # its KV cells, while the neighbour is still running
        chunks = [feed for kind, feed in llm.calls if kind == "decode" and feed.get(1) == 4]
        assert 0 < len(chunks) < 100  # the prefill had begun and did not run to its end
        assert all(feed[0] == 1 for feed in chunks)  # and the neighbour got a token in each of its steps
        assert not neighbour.done()

        resp = await chat(client, max_tokens=2)  # takes the freed slot
        assert resp.json()["choices"][0]["message"]["content"] == "w0 w1"
        assert (await neighbour).json()["usage"]["completion_tokens"] == 80
        assert await metric(client, "requests_cancelled") == 1
        assert await metric(client, "requests_active") == 0
        assert await metric(client, "tokens_generated_total") == 80 + 2


async def test_the_app_loads_the_engine_at_startup_and_closes_it_at_shutdown():
    llm = Recording(2)
    engine = BatchedEngine(llm, "mock", llm.n_ctx_seq)
    app = create_app(Config(engine="mock"), engine)
    async with app.router.lifespan_context(app):
        assert engine._thread.is_alive()
        async with client_for(app) as client:
            assert (await chat(client, max_tokens=2)).status_code == 200
    assert engine._thread is None


async def test_context_limit_is_per_request_whatever_the_number_of_sequences():
    async with serving(max_seqs=4, n_ctx_seq=32) as (app, client, engine, llm):
        assert (await chat(client, max_tokens=32 - PROMPT_TOKENS)).status_code == 200
        resp = await chat(client, max_tokens=32 - PROMPT_TOKENS + 1)
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "context_length_exceeded"
        assert "maximum context length is 32 tokens" in resp.json()["error"]["message"]


@pytest.mark.parametrize("stream", [True, False])
async def test_disconnect_while_generating_frees_the_slot_and_the_neighbour_keeps_going(stream):
    async with serving(reply_tokens=300, token_delay_s=0.01) as (app, client, engine, llm):  # 3 s if it ran on
        started = time.monotonic()
        neighbour = asyncio.create_task(chat(client, max_tokens=40))
        await until(lambda: llm.prefills == 1)
        body = {"messages": MESSAGES, "stream": stream}
        if stream:
            got = await stream_until_disconnect(app, body, disconnect_after_chunks=4)
            assert b"[DONE]" not in got
        else:
            assert await stream_until_disconnect(app, body, disconnect_after_s=0.1) == b""
        await until(lambda: llm.clears == [1])  # the cancelled request's KV, while the neighbour is still running
        assert not neighbour.done()

        resp = await chat(client, max_tokens=2)  # takes the freed slot
        assert resp.json()["choices"][0]["message"]["content"] == "w0 w1"
        assert (await neighbour).json()["usage"]["completion_tokens"] == 40
        assert time.monotonic() - started < 1.5
        assert await metric(client, "requests_cancelled") == 1
        assert await metric(client, "requests_active") == 0
        assert 40 + 2 < await metric(client, "tokens_generated_total") < 40 + 2 + 30


@pytest.mark.parametrize("stream", [True, False])
async def test_disconnect_while_queued_never_reaches_the_model(stream):
    async with serving(max_seqs=1, reply_tokens=30, token_delay_s=0.01) as (app, client, engine, llm):
        running = asyncio.create_task(chat(client))
        await until(lambda: llm.prefills == 1)
        body = {"messages": MESSAGES, "stream": stream}
        if stream:  # the role chunk is sent while still queued; the client leaves right after it
            got = await stream_until_disconnect(app, body, disconnect_after_chunks=1)
            assert got.count(b"data: ") == 1
        else:
            assert await stream_until_disconnect(app, body, disconnect_after_s=0.05) == b""
        assert await metric(client, "requests_cancelled") == 1
        assert await metric(client, "requests_active") == 1
        assert await metric(client, "queue_depth") == 0

        assert (await running).json()["usage"]["completion_tokens"] == 30
        await until(lambda: llm.clears == [0])
        assert llm.prefills == 1
        assert await metric(client, "tokens_generated_total") == 30


def test_scheduler_and_max_seqs_come_from_the_environment_and_pick_the_engine(monkeypatch):
    assert (Config().scheduler, Config().max_seqs) == ("continuous", 8)
    assert build_engine(Config(engine="mock")).name == "mock-continuous"
    assert build_engine(Config()).name == "llama-continuous"
    assert type(build_engine(Config(engine="mock", scheduler="sequential"))) is MockEngine
    assert type(build_engine(Config(scheduler="sequential"))) is LlamaEngine

    monkeypatch.setenv("SLM_SCHEDULER", "continuous")
    monkeypatch.setenv("SLM_PREFIX_CACHE", "0")
    monkeypatch.setenv("SLM_MAX_SEQS", "16")
    monkeypatch.setenv("SLM_ENGINE", "mock")
    config = Config.from_env()
    assert (config.scheduler, config.max_seqs) == ("continuous", 16)
    engine = build_engine(config)
    assert (type(engine), engine.name, engine.model_id, engine.n_ctx) == (BatchedEngine, "mock-continuous", "mock", 4096)
    assert (engine._llm.n_seq_max, engine._static) == (16, False)

    static = build_engine(replace(config, scheduler="static", engine="llama", max_seqs=4, n_ctx=2048))
    assert (static.name, static.n_ctx, static._static) == ("llama-static", 2048, True)
    assert (static._llm.n_seq_max, static._llm.n_ctx) == (4, 4 * 2048)  # a KV stream of n_ctx cells per sequence

    with pytest.raises(ValueError, match="unknown scheduler"):
        build_engine(replace(config, scheduler="fifo"))
    with pytest.raises(ValueError, match="unknown engine"):
        build_engine(replace(config, engine="vllm"))


def test_prefill_chunk_comes_from_the_environment_and_only_continuous_batching_uses_it(monkeypatch):
    assert Config().prefill_chunk == 0  # off by default: Phase 5.5's gate failed (NOTES.md)
    assert build_engine(Config(engine="mock", scheduler="continuous"))._prefill_chunk == 0

    monkeypatch.setenv("SLM_SCHEDULER", "continuous")
    monkeypatch.setenv("SLM_PREFIX_CACHE", "0")
    monkeypatch.setenv("SLM_ENGINE", "mock")
    monkeypatch.setenv("SLM_PREFILL_CHUNK", "512")
    assert build_engine(Config.from_env())._prefill_chunk == 512
    monkeypatch.setenv("SLM_PREFILL_CHUNK", "0")
    assert build_engine(Config.from_env())._prefill_chunk == 0  # every prompt whole, as before there were chunks
    monkeypatch.setenv("SLM_PREFILL_CHUNK", "128")
    config = Config.from_env()
    assert build_engine(config)._prefill_chunk == 128
    assert build_engine(replace(config, scheduler="static"))._prefill_chunk == 0
    assert type(build_engine(replace(config, scheduler="sequential"))) is MockEngine

    # A step is one llama_decode(): the chunk and a token of every other sequence have to fit n_batch.
    llama = replace(config, engine="llama", max_seqs=16)
    assert build_engine(replace(llama, prefill_chunk=512))._llm.n_batch == 512 + 16
    assert build_engine(replace(llama, prefill_chunk=256))._llm.n_batch == N_BATCH
    assert build_engine(replace(llama, prefill_chunk=0))._llm.n_batch == N_BATCH
    assert build_engine(replace(llama, scheduler="static", prefill_chunk=512))._llm.n_batch == N_BATCH
    with pytest.raises(ValueError, match="prefill_chunk must be >= 0"):
        build_engine(replace(config, prefill_chunk=-1))
    with pytest.raises(ValueError, match="n_batch must be >= 512"):
        BatchedLlama(Config(), 2, n_batch=256)


def test_kv_unified_comes_from_the_environment_and_only_continuous_batching_uses_it(monkeypatch):
    assert Config().kv_unified is False  # off by default
    llama = Config(scheduler="continuous", max_seqs=16)
    assert build_engine(llama)._llm.kv_unified is False

    monkeypatch.setenv("SLM_SCHEDULER", "continuous")
    monkeypatch.setenv("SLM_PREFIX_CACHE", "0")
    monkeypatch.setenv("SLM_MAX_SEQS", "16")
    monkeypatch.setenv("SLM_KV_UNIFIED", "1")
    config = Config.from_env()
    assert config.kv_unified is True
    engine = build_engine(config)
    # One buffer of n_ctx cells per slot between them, and a request's limit is still n_ctx.
    assert (engine._llm.kv_unified, engine._llm.n_seq_max, engine._llm.n_ctx, engine.n_ctx) == (True, 16, 16 * 4096, 4096)
    assert build_engine(replace(config, scheduler="static"))._llm.kv_unified is False
    assert type(build_engine(replace(config, scheduler="sequential"))) is LlamaEngine
    assert type(build_engine(replace(config, engine="mock"))._llm) is MockBatched  # the mock has no KV layout
    monkeypatch.setenv("SLM_KV_UNIFIED", "0")
    assert build_engine(Config.from_env())._llm.kv_unified is False

    # With the shared buffer a pass takes what a llama_decode() takes, so a chunk and the running
    # requests' tokens are one pass; with a stream per sequence the context is the one it always was.
    for prefill_chunk, n_batch in ((0, N_BATCH), (256, N_BATCH), (512, 512 + 16)):
        unified = build_engine(replace(config, prefill_chunk=prefill_chunk))._llm
        streams = build_engine(replace(config, prefill_chunk=prefill_chunk, kv_unified=False))._llm
        assert (unified.n_batch, unified.n_ubatch) == (n_batch, n_batch)
        assert (streams.n_batch, streams.n_ubatch) == (n_batch, N_BATCH)


async def test_the_engine_logs_the_longest_pause_between_two_tokens_of_a_request_when_it_goes_idle(caplog):
    prompts = prompts_of(3, 4)
    llm = Toy(2)
    engine = manual_engine(llm)
    slow = {"left": 0}

    def before_decode(feed):
        if len(feed) == 2 and not slow["left"]:  # one step with both requests running takes 30 ms longer
            slow["left"] = 1
            time.sleep(0.03)

    llm.before_decode = before_decode
    with caplog.at_level("INFO", logger="slm.engine"):
        generations = start_all(engine, prompts, [6, 4])
        await drive(engine, *generations)
        assert engine._busy == [0, 0.0]
        (one,) = start_all(engine, prompts[:1], [1])  # a single token has no pause
        await drive(engine, one)
    lines = [record for record in caplog.records if record.msg.startswith("idle after")]
    assert [record.args[0] for record in lines] == [2, 1]
    assert 30 <= lines[0].args[1] < 500 and lines[1].args[1] == 0


async def test_chunk_zero_prefills_every_prompt_whole_while_the_others_wait():
    engine = build_engine(Config(engine="mock", scheduler="continuous", prefill_chunk=0, max_seqs=2, prefix_cache=False))
    calls = []
    decode = engine._llm.decode
    engine._llm.decode = lambda feed: (calls.append({seq: len(tokens) for seq, tokens in feed.items()}), decode(feed))[1]
    engine.load()
    try:
        first = engine.start(MESSAGES, GenParams(max_tokens=40))
        await first.admitted
        second = engine.start(MESSAGES, GenParams(max_tokens=2))
        assert (await reply(second))[1] == GenResult(PROMPT_TOKENS, 2, "length")
    finally:
        await asyncio.to_thread(engine.close)
    joined = calls.index({1: PROMPT_TOKENS})  # the second prompt in a llama_decode() of its own
    # then the step for the request that was already running, and from the next step both together
    assert calls[0] == {0: PROMPT_TOKENS} and calls[joined + 1 : joined + 3] == [{0: 1}, {0: 1, 1: 1}]
    assert all(set(feed.values()) == {1} for i, feed in enumerate(calls) if i not in (0, joined))


# --- the tiny real model: the batched engine against the sequential one ---


@pytest.fixture(scope="module")
def sequential():
    engine = LlamaEngine(TINY_CONFIG)
    engine.load()
    return engine


def sequential_replies(engine, params):
    replies = []
    for messages, p in zip(CONVERSATIONS, params):
        events = list(engine.generate_stream(messages, p))
        replies.append(("".join(text for kind, text in events if kind == "delta"), events[-1][1]))
    return replies


async def batched_replies(
    params,
    max_seqs: int,
    static: bool = False,
    moved: list | None = None,
    prefill_chunk: int = 0,
    kv_unified: bool = False,
    prefix_cache: bool = False,
):
    """The replies to CONVERSATIONS, all sent at once. `moved` collects the (from, to) of every seq id move."""
    config = replace(
        TINY_CONFIG,
        scheduler="static" if static else "continuous",
        max_seqs=max_seqs,
        prefill_chunk=prefill_chunk,
        kv_unified=kv_unified,
        prefix_cache=prefix_cache,
    )
    engine = build_engine(config)
    await asyncio.to_thread(engine.load)
    if moved is not None:
        move = engine._llm.move
        engine._llm.move = lambda src, dst: (moved.append((src, dst)), move(src, dst))[1]
    try:
        return await asyncio.gather(*[reply(engine.start(m, p)) for m, p in zip(CONVERSATIONS, params)])
    finally:
        await asyncio.to_thread(engine.close)


GREEDY = [GenParams(max_tokens=n, temperature=0.0) for n in MAX_NEW]
SEEDED = [GenParams(max_tokens=n, temperature=0.8, top_p=0.9, seed=1234 + i) for i, n in enumerate(MAX_NEW)]


@needs_tiny_model
@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("max_seqs", [1, 2, 4])
async def test_greedy_replies_match_the_sequential_engine(sequential, static, max_seqs):
    moved = []
    assert await batched_replies(GREEDY, max_seqs, static, moved) == sequential_replies(sequential, GREEDY)
    # With 4 slots the 6-token reply ends first and the request on id 3 moves into its place. With 2
    # slots that only happens in continuous batching, where a request joins before the long one is done.
    assert bool(moved) == (max_seqs == 4 or (max_seqs == 2 and not static))


@needs_tiny_model
@pytest.mark.parametrize("max_seqs", [1, 2, 4])
async def test_greedy_replies_with_the_prefix_cache_match_the_sequential_engine(sequential, max_seqs):
    # The server's default. Only `cached_tokens` may tell the two apart: the sequential engine does not report any.
    got = await batched_replies(GREEDY, max_seqs, prefix_cache=True)
    assert all(result.cached_tokens is not None for _, result in got)
    assert [(text, replace(result, cached_tokens=None)) for text, result in got] == sequential_replies(sequential, GREEDY)


@needs_tiny_model
@pytest.mark.parametrize("max_seqs", [1, 2])
async def test_seeded_sampling_matches_the_sequential_engine(sequential, max_seqs):
    # Same sampler chain and same random stream. At 4 sequences a reply can
    # differ: another matmul kernel moves the logits a little, and a draw that
    # lands next to a boundary picks the neighbouring token. So can it with a
    # prefill chunk, which changes the passes a prompt is computed in; this
    # test prefills every prompt whole.
    want = sequential_replies(sequential, SEEDED)
    assert await batched_replies(SEEDED, max_seqs) == want
    assert want != sequential_replies(sequential, GREEDY)  # the samplers did something


@needs_tiny_model
@pytest.mark.parametrize("prefill_chunk", [4, 256])
@pytest.mark.parametrize("max_seqs", [1, 2, 4])
async def test_greedy_replies_with_a_prefill_chunk_match_the_sequential_engine(sequential, max_seqs, prefill_chunk):
    # With 4 the prompts (11 to 37 tokens) take 3 to 10 steps each, the later ones beside requests that are generating.
    got = await batched_replies(GREEDY, max_seqs, prefill_chunk=prefill_chunk)
    assert got == sequential_replies(sequential, GREEDY)


@needs_tiny_model
@pytest.mark.parametrize("prefill_chunk", [0, 4, 256])
@pytest.mark.parametrize("max_seqs", [1, 2, 4])
async def test_greedy_replies_with_the_shared_kv_buffer_match_the_sequential_engine(sequential, max_seqs, prefill_chunk):
    moved = []
    got = await batched_replies(GREEDY, max_seqs, moved=moved, prefill_chunk=prefill_chunk, kv_unified=True)
    assert got == sequential_replies(sequential, GREEDY)
    assert bool(moved) == (max_seqs > 1)  # requests still change seq ids; with one buffer that copies nothing


@needs_tiny_model
async def test_with_the_shared_kv_buffer_a_request_is_still_limited_to_n_ctx_tokens():
    config = replace(TINY_CONFIG, scheduler="continuous", max_seqs=2, n_ctx=512, kv_unified=True, prefix_cache=False)
    engine = build_engine(config)
    await asyncio.to_thread(engine.load)
    try:
        llm = engine._llm
        assert (llm.n_ctx, llm.n_ctx_seq, engine.n_ctx) == (1024, 1024, 512)  # llama.cpp: a sequence may fill the buffer
        assert engine._scheduler.budget.capacity == 1024  # two requests at their limit fit it together
        prompt_tokens = engine.count_tokens(CONVERSATIONS[1])
        too_long = engine.start(CONVERSATIONS[1], GenParams(max_tokens=513 - prompt_tokens, temperature=0.0))
        with pytest.raises(ValueError, match="needs 513 tokens but a sequence has 512"):
            await reply(too_long)
        fits = engine.start(CONVERSATIONS[1], GenParams(max_tokens=8, temperature=0.0))
        assert (await reply(fits))[1].completion_tokens > 0
    finally:
        await asyncio.to_thread(engine.close)


@needs_tiny_model
@pytest.mark.parametrize(
    ("original_ctx", "kv_unified", "kept"),
    [
        (512, True, 512),  # one request fits the original context, the buffer of two does not
        (512, False, 0),  # a stream per sequence: llama.cpp compares the stream, which is right already
        (256, True, 0),  # one request may pass the original context: the long factors are the right ones
        (1024, True, 0),  # the whole buffer fits the original context
        (None, True, 0),  # the file names no original context
    ],
)
def test_the_shared_kv_buffer_does_not_switch_a_model_to_its_long_context_rope_factors(monkeypatch, original_ctx, kv_unified, kept):
    """Phi-4-mini has two sets of RoPE factors and llama.cpp picks by the context of one sequence, which
    with the shared buffer is the whole buffer. The tiny model has one set, so here only the loading is
    checked: bench.kv_unified_check compares logits on Phi-4-mini."""
    key = "qwen3.rope.scaling.original_context_length"
    meta, load_model = BatchedLlama._meta, BatchedLlama._load_model
    loads = []
    monkeypatch.setattr(BatchedLlama, "_meta", lambda self, k: (original_ctx and str(original_ctx)) if k == key else meta(self, k))
    monkeypatch.setattr(BatchedLlama, "_load_model", lambda self, overrides=None: (loads.append(overrides), load_model(self, overrides))[1])

    plain = BatchedLlama(replace(TINY_CONFIG, n_ctx=2 * 512), n_seq_max=2)
    plain.load()
    with closing(plain):
        prompt = plain.tokenize(CONVERSATIONS[0])
        expected = plain.decode({0: prompt})[0].copy()

    loads.clear()
    llm = BatchedLlama(replace(TINY_CONFIG, n_ctx=2 * 512), n_seq_max=2, kv_unified=kv_unified)
    llm.load()
    with closing(llm):
        assert loads == ([None, {key: 1024}] if kept else [None])
        assert llm.rope_original_ctx == kept
        assert np.abs(llm.decode({0: prompt})[0] - expected).max() < 1e-3  # the model still computes what it did


@needs_tiny_model
@pytest.mark.parametrize("kv_unified", [False, True])
def test_a_chunk_and_a_running_token_over_512_tokens_together_are_one_llama_decode(kv_unified):
    llm = BatchedLlama(replace(TINY_CONFIG, n_ctx=2 * 1024), n_seq_max=2, kv_unified=kv_unified, n_batch=N_BATCH + 2)
    llm.load()
    with closing(llm):
        # A pass over the model takes 512 tokens with a stream per sequence, the whole llama_decode() with one buffer.
        assert llama_cpp.llama_n_ubatch(llm._ctx) == (N_BATCH + 2 if kv_unified else N_BATCH)
        short = llm.tokenize(CONVERSATIONS[1])
        long = llm.tokenize([{"role": "user", "content": " ".join(WORDS * 4)}])[:N_BATCH]
        assert len(long) == N_BATCH
        for seq in (0, 1):
            llm.set_sampler(seq, 0.0, 1.0, None)

        first = int(llm.decode({0: short})[0].argmax())
        alone = {0: llm.decode({0: [first]})[0].copy()}
        alone[1] = llm.decode({1: long})[1].copy()
        llm.clear(0)
        llm.clear(1)

        for seq in (0, 1):
            llm.set_sampler(seq, 0.0, 1.0, None)
        assert int(llm.decode({0: short})[0].argmax()) == first
        rows = llm.decode({0: [first], 1: long})  # 513 tokens: a running sequence's token and a full chunk
        for seq in (0, 1):  # both sampled from this llama_decode(), which two calls would not allow
            assert llm.sample(seq) == int(rows[seq].argmax()) == int(alone[seq].argmax())
            assert float(np.abs(rows[seq] - alone[seq]).max()) < 0.5


def chain_keeps(chain, logits: list[float]) -> list[int]:
    """The token ids a llama.cpp sampler chain leaves as candidates, given one logit per token id."""
    data = (llama_cpp.llama_token_data * len(logits))(*[(i, logit, 0.0) for i, logit in enumerate(logits)])
    candidates = llama_cpp.llama_token_data_array(data, len(logits), -1, False)
    llama_cpp.llama_sampler_apply(chain, ctypes.byref(candidates))
    return sorted(candidates.data[i].id for i in range(candidates.size))


@needs_tiny_model
def test_the_sampler_chain_keeps_the_candidates_the_sequential_engine_keeps(sequential):
    flat = [0.0] * 100  # top_k decides: 40 of 100 equally likely tokens
    slope = [-0.2 * i for i in range(100)]  # min_p decides: the 15 tokens within a factor 20 of the likeliest
    steep = [-1.0 * i for i in range(100)]
    llm = BatchedLlama(replace(TINY_CONFIG, n_ctx=512), n_seq_max=1)
    llm.load()
    with closing(llm):
        sizes = []
        for temperature, top_p in [(0.8, 1.0), (0.8, 0.5), (0.0, 1.0)]:
            params = GenParams(max_tokens=1, temperature=temperature, top_p=top_p, seed=3)
            list(sequential.generate_stream(CONVERSATIONS[0], params))
            theirs = sequential._llm._sampler.sampler  # the chain llama-cpp-python built for that request
            llm.set_sampler(0, temperature, top_p, 3)
            kept = [chain_keeps(llm._samplers[0], logits) for logits in (flat, slope, steep)]
            assert kept == [chain_keeps(theirs, logits) for logits in (flat, slope, steep)]
            sizes.append([len(ids) for ids in kept])
        assert sizes[0] == [40, 15, 3]
        assert sizes[1][1:] == [4, 1]  # top_p decides: the fewest tokens that make up half the probability
        assert sizes[2] == [100, 100, 100]  # greedy drops nothing; it takes the best


@needs_tiny_model
def test_sample_needs_logits_from_the_last_decode_and_clear_drops_the_sampler():
    llm = BatchedLlama(replace(TINY_CONFIG, n_ctx=512), n_seq_max=2)
    llm.load()
    with closing(llm):
        prompt = llm.tokenize(CONVERSATIONS[1])
        llm.set_sampler(0, 0.0, 1.0, None)
        llm.set_sampler(1, 0.8, 0.9, 7)
        with pytest.raises(ValueError, match="no logits"):
            llm.sample(0)
        rows = llm.decode({0: prompt, 1: prompt})
        assert llm.sample(0) == int(rows[0].argmax())
        llm.sample(1)
        llm.decode({1: prompt[:1]})
        with pytest.raises(ValueError, match="no logits"):
            llm.sample(0)  # seq 0 was not in that llama_decode()
        llm.clear(1)
        assert 1 not in llm._samplers and 0 in llm._samplers
