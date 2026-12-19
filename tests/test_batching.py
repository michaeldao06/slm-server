"""The batched path: the llama_batch layout, generate_static()'s step
semantics on a toy model, and both on the tiny real model."""

from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from bench.loadgen import WORDS
from server.config import Config
from server.engine import N_BATCH, BatchedLlama, GenParams, LlamaEngine, _layout, generate_static
from server.scheduler import Seq, run_static_batching

VOCAB = 97
EOG = 0


class FakeLlama:
    """BatchedLlama's interface over a toy model. The token that follows a
    sequence is a hash of everything the sequence holds, so a token fed to
    the wrong slot, or a slot reused without being cleared, changes every
    token after it. `ends(held)` says when the model ends its turn instead."""

    def __init__(self, n_seq_max, n_ctx_seq=256, ends=lambda held: False):
        self.n_seq_max = n_seq_max
        self.n_ctx_seq = n_ctx_seq
        self.ends = ends
        self.held = [[] for _ in range(n_seq_max)]
        self.calls = []

    def decode(self, feed):
        self.calls.append(("decode", {slot: list(tokens) for slot, tokens in feed.items()}))
        logits = {}
        for slot, tokens in feed.items():
            held = self.held[slot] = self.held[slot] + list(tokens)
            token = EOG if self.ends(held) else 1 + sum((i + 1) * t for i, t in enumerate(held)) % (VOCAB - 1)
            logits[slot] = np.zeros(VOCAB, dtype=np.float32)
            logits[slot][token] = 1.0
        return logits

    def clear(self, slot):
        self.calls.append(("clear", slot))
        self.held[slot] = []

    def move(self, src, dst):
        self.calls.append(("move", src, dst))
        assert not self.held[dst], "the target of a move must be empty"
        self.held[dst], self.held[src] = self.held[src], []

    def is_eog(self, token):
        return token == EOG


def prompts_of(*lengths):
    """One prompt per length; no token appears twice anywhere."""
    prompts, token = [], 1
    for n in lengths:
        prompts.append(list(range(token, token + n)))
        token += n
    return prompts


def decodes(llm):
    return [feed for kind, feed in llm.calls if kind == "decode"]


def test_after_an_exception_the_slots_are_empty_and_the_next_run_starts_clean():
    prompts = prompts_of(3, 4, 5)
    max_new = [2, 6, 6]
    clean = generate_static(FakeLlama(3), prompts, max_new, 3)
    llm = FakeLlama(3)
    decode = llm.decode

    def refuse_the_fourth(feed):
        if len(decodes(llm)) == 3:
            assert sorted(feed) == [1, 2]  # the first sequence has finished and idles in slot 0
            raise RuntimeError("llama_decode returned 1")
        return decode(feed)

    llm.decode = refuse_the_fourth
    with pytest.raises(RuntimeError, match="llama_decode returned 1"):
        generate_static(llm, prompts, max_new, 3)
    assert llm.held == [[], [], []]
    llm.decode = decode
    assert generate_static(llm, prompts, max_new, 3).outputs == clean.outputs


def test_layout_orders_by_seq_id_continues_positions_and_wants_logits_after_last_tokens():
    assert _layout({2: [7], 0: [5, 6]}, [3, 0, 9]) == [(0, 3, 5, False), (0, 4, 6, True), (2, 9, 7, True)]


@pytest.mark.parametrize(
    "max_new, batch_size",
    [([5, 3, 8], 2), ([100, 5, 5, 5], 4), ([1, 1, 1], 1), ([4, 4, 4, 4, 4], 2), ([2, 9, 3, 1, 7, 7, 2], 3), ([3], 16)],
)
def test_steps_match_the_scheduler_reference(max_new, batch_size):
    prompts = prompts_of(*range(2, 2 + len(max_new)))
    run = generate_static(FakeLlama(16), prompts, max_new, batch_size)
    reference = run_static_batching([Seq(i, len(p), m) for i, (p, m) in enumerate(zip(prompts, max_new))], batch_size)
    assert [step.result for step in run.steps] == reference
    assert run.finish_reasons == ["length"] * len(prompts)
    assert [len(output) for output in run.outputs] == max_new


def test_a_sequence_generates_the_same_tokens_alone_and_in_any_batch():
    prompts = prompts_of(3, 5, 2, 4, 6)
    max_new = [6, 2, 9, 4, 7]
    alone = generate_static(FakeLlama(1), prompts, max_new, 1).outputs
    assert len({tuple(output[:2]) for output in alone}) == len(prompts)  # the toy model tells the prompts apart
    for batch_size in (2, 3, 5):
        assert generate_static(FakeLlama(8), prompts, max_new, batch_size).outputs == alone


def test_admission_feeds_whole_prompts_and_later_steps_one_token_per_unfinished_sequence():
    prompts = prompts_of(3, 5, 2)
    llm = FakeLlama(4)
    run = generate_static(llm, prompts, [3, 1, 2], batch_size=3)
    assert decodes(llm) == [
        {0: prompts[0], 1: prompts[1], 2: prompts[2]},
        {0: [run.outputs[0][0]], 2: [run.outputs[2][0]]},
        {0: [run.outputs[0][1]]},
    ]
    assert [step.tokens_in for step in run.steps] == [10, 2, 1, 0]  # the last step only retires the batch
    assert run.steps[-1].decode_s == run.steps[-1].sample_s == 0.0


def test_a_batch_is_cleared_once_all_of_it_has_finished_and_before_its_slots_are_reused():
    llm = FakeLlama(2)
    generate_static(llm, prompts_of(2, 2, 2), [1, 3, 1], batch_size=2)
    assert [(kind, sorted(arg) if kind == "decode" else arg) for kind, arg in llm.calls] == [
        ("decode", [0, 1]),
        ("decode", [1]),
        ("decode", [1]),
        ("clear", 0),
        ("clear", 1),
        ("decode", [0]),
        ("clear", 0),
    ]


def test_end_of_turn_finishes_a_sequence_and_stays_out_of_its_output():
    prompts = prompts_of(3, 3)
    llm = FakeLlama(2, ends=lambda held: held[0] == prompts[0][0] and len(held) == 5)
    run = generate_static(llm, prompts, [8, 4], batch_size=2)
    assert run.finish_reasons == ["stop", "length"]
    assert [len(output) for output in run.outputs] == [2, 4]
    assert EOG not in run.outputs[0]
    assert [sorted(feed) for feed in decodes(llm)] == [[0, 1], [0, 1], [0, 1], [1]]
    assert [step.result.finished for step in run.steps] == [(), (), (0,), (1,), ()]


@pytest.mark.parametrize("held_at_end, output_length", [(3, 0), (5, 2)])
def test_end_of_turn_as_the_first_or_the_last_allowed_token_is_a_stop(held_at_end, output_length):
    llm = FakeLlama(1, ends=lambda held: len(held) == held_at_end)
    run = generate_static(llm, prompts_of(3), [3], batch_size=1)
    assert run.finish_reasons == ["stop"]
    assert len(run.outputs[0]) == output_length
    assert len(decodes(llm)) == output_length + 1


def test_on_logits_sees_each_row_with_its_prompt_index():
    seen = []
    run = generate_static(
        FakeLlama(2), prompts_of(2, 3), [3, 2], 2, on_logits=lambda i, row: seen.append((i, int(row.argmax())))
    )
    assert [token for i, token in seen if i == 0] == run.outputs[0]
    assert [token for i, token in seen if i == 1] == run.outputs[1]


@pytest.mark.parametrize(
    "prompts, max_new, batch_size",
    [
        ([[1, 2]], [4], 0),
        ([[1, 2]], [4], 3),  # the context has 2 sequences
        ([[1, 2]], [4, 4], 1),
        ([[]], [4], 1),
        ([[1, 2]], [0], 1),
        ([[1, 2], [3] * 10], [4, 7], 2),  # 17 tokens in a sequence of 16 cells
    ],
)
def test_bad_requests_are_refused_before_anything_is_decoded(prompts, max_new, batch_size):
    llm = FakeLlama(2, n_ctx_seq=16)
    with pytest.raises(ValueError):
        generate_static(llm, prompts, max_new, batch_size)
    assert llm.calls == []


# From here on: the tiny real model. Batched and solo runs are compared token
# for token, which holds on the hardware this was written on (M3 Pro, Metal)
# at these batch sizes but is not something llama.cpp promises: different
# batch shapes can pick different matmul kernels. A failure where the outputs
# agree for a while and then fork is that; garbage, or another prompt's
# text, from the first tokens on is a bookkeeping bug.

TINY = Path(__file__).parent.parent / "models" / "qwen3-0.6b-q8.gguf"
TINY_CONFIG = Config(model_path=str(TINY))
needs_tiny_model = pytest.mark.skipif(not TINY.exists(), reason=f"models/{TINY.name} is missing")

CONVERSATIONS = [
    [{"role": "user", "content": "Write three sentences about a lighthouse."}],
    [{"role": "user", "content": "List five fruits."}],
    [
        {"role": "system", "content": "You are a terse assistant."},
        {"role": "user", "content": "Explain what a glacier is, how it forms, and why it moves, in one paragraph."},
    ],
    [{"role": "user", "content": "Count from one to twenty in words."}],
]
# In a batch of all four, slot 1 finishes first and leaves a gap between the seq ids still running.
MAX_NEW = [24, 6, 24, 12]


@pytest.fixture(scope="module")
def tiny():
    llm = BatchedLlama(TINY_CONFIG, n_seq_max=4)
    llm.load()
    with closing(llm):
        yield llm


@pytest.fixture(scope="module")
def prompts(tiny):
    return [tiny.tokenize(messages) for messages in CONVERSATIONS]


@pytest.fixture(scope="module")
def alone(tiny, prompts):
    """What each prompt generates by itself."""
    return generate_static(tiny, prompts, MAX_NEW, batch_size=1).outputs


@needs_tiny_model
def test_the_context_is_divided_between_the_sequences(tiny, prompts):
    assert (tiny.n_ctx, tiny.n_ctx_seq) == (4096, 1024)
    assert len({len(prompt) for prompt in prompts}) > 1  # the tests below rely on prompts of different lengths


@needs_tiny_model
def test_one_sequence_at_a_time_matches_the_sequential_engine(tiny, prompts, alone):
    sequential = LlamaEngine(TINY_CONFIG)
    sequential.load()
    for messages, prompt, output, max_new in zip(CONVERSATIONS, prompts, alone, MAX_NEW):
        events = sequential.generate_stream(messages, GenParams(max_tokens=max_new, temperature=0.0))
        assert tiny.detokenize(output) == "".join(text for kind, text in events if kind == "delta")
        assert len(prompt) == sequential.count_tokens(messages)


@needs_tiny_model
@pytest.mark.parametrize("batch_size", [2, 3, 4])
def test_sequences_generate_in_a_batch_what_they_generate_alone(tiny, prompts, alone, batch_size):
    assert generate_static(tiny, prompts, MAX_NEW, batch_size).outputs == alone


@needs_tiny_model
def test_a_feed_too_long_for_one_llama_decode_is_split_and_each_sequence_keeps_its_own_logits(tiny, prompts):
    long = tiny.tokenize([{"role": "user", "content": " ".join(WORDS * 4) + "\n\nName three of the words above."}])
    assert N_BATCH < len(long) < tiny.n_ctx_seq
    three = [prompts[0], long, prompts[1]]  # together, slot 0 gets its logits from the first of two llama_decode()s

    def first_logits(batch_size):
        rows = {}
        run = generate_static(tiny, three, [1, 1, 1], batch_size, on_logits=lambda i, row: rows.update({i: row.copy()}))
        return [rows[i] for i in range(3)], run.steps[0].tokens_in

    alone, _ = first_logits(1)
    together, tokens_in = first_logits(3)
    assert tokens_in == sum(len(prompt) for prompt in three)
    # This model opens every reply with the same token, so whole rows are compared.
    # Measured: a prompt split differently moves its logits by 0.03; two prompts' rows are over 3 apart.
    assert np.abs(alone[0] - alone[1]).max() > 1
    for batched, solo in zip(together, alone):
        assert np.abs(batched - solo).max() < 0.5


@needs_tiny_model
def test_decode_refuses_bad_feeds_and_the_context_stays_usable(tiny, prompts):
    for feed in ({4: prompts[0]}, {-1: prompts[0]}, {0: []}, {0: [1] * (tiny.n_ctx_seq + 1)}):
        with pytest.raises(ValueError):
            tiny.decode(feed)
    with pytest.raises(ValueError):
        tiny.clear(-1)  # to llama.cpp, -1 means every sequence

    first = tiny.decode({0: prompts[0]})[0].copy()
    with pytest.raises(RuntimeError):
        tiny.decode({0: [10**9]})  # not a token id: llama.cpp rejects the batch
    # The refusal cleared seq 0, so the same prompt lands on an empty sequence again.
    again = tiny.decode({0: prompts[0]})[0].copy()
    tiny.clear(0)
    assert np.array_equal(again, first)


@needs_tiny_model
def test_one_kv_buffer_shared_by_all_sequences_gives_the_same_tokens(prompts, alone):
    llm = BatchedLlama(TINY_CONFIG, n_seq_max=4, kv_unified=True)
    llm.load()
    with closing(llm):
        assert llm.n_ctx_seq == llm.n_ctx == 4096
        assert generate_static(llm, prompts, MAX_NEW, batch_size=4).outputs == alone
        with pytest.raises(ValueError):
            llm.decode({0: [1] * 3000, 1: [1] * 3000})  # each fits a sequence; together they overflow the buffer
    with pytest.raises(AttributeError):
        llm.is_eog(0)  # closed: an error, not a freed pointer handed to llama.cpp


@needs_tiny_model
@pytest.mark.parametrize("kv_unified", [False, True])
def test_a_moved_sequence_continues_as_if_it_had_stayed(prompts, alone, kv_unified):
    llm = BatchedLlama(TINY_CONFIG, n_seq_max=4, kv_unified=kv_unified)
    llm.load()
    with closing(llm):
        ids = {1: 0, 3: 2}  # seq id -> prompt index
        for seq in ids:
            llm.set_sampler(seq, 0.0, 1.0, None)
        llm.decode({seq: prompts[i] for seq, i in ids.items()})
        outputs = {i: [llm.sample(seq)] for seq, i in ids.items()}
        for step in range(1, 12):
            if step == 5:
                llm.move(3, 0)  # with per-sequence streams, the copy happens inside the next llama_decode()
                ids = {1: 0, 0: 2}
                assert llm.sample(0) == outputs[2][-1]  # its logits and its sampler came along
            llm.decode({seq: outputs[i][-1:] for seq, i in ids.items()})
            for seq, i in ids.items():
                outputs[i].append(llm.sample(seq))
        assert outputs[0] == alone[0][:12]
        assert outputs[2] == alone[2][:12]
        for src, dst in ((0, 1), (0, 0), (0, 4)):  # in use, itself, not a seq id
            with pytest.raises(ValueError):
                llm.move(src, dst)
