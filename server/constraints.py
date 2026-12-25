"""Grammar-constrained sampling for one request, as a llama.cpp sampler.

A Constraint says what a request's reply may look like. constraint_sampler()
turns it into a sampler that goes first in a llama.cpp chain, before greedy or
top_k, so both engines apply it the same way.

llama.cpp's own grammar sampler does the work, but it is slow when it is
handed the whole vocabulary: tens of milliseconds per token for Phi-4-mini's
200,000 tokens, during which a batched engine serves nobody. So the grammar
first sees only the most likely tokens, and the whole vocabulary only when
those do not settle what the rest of the chain would choose.

llama.cpp ends the process when a grammar is fed a token it does not allow.
Every token is therefore checked before the grammar is told about it.
"""

import ctypes
import itertools
import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("slm.constraints")


@dataclass(frozen=True)
class Constraint:
    grammar: str | None = None  # GBNF with a rule called root
    # Text of the token that puts the grammar in force; it is the first token the grammar sees. None: from the start.
    trigger: str | None = None
    markers: tuple[str, ...] = ()  # control tokens the reply may contain. The others are never sampled.
    banned: tuple[str, ...] = ()  # further tokens that are never sampled
    spelled: bool = False  # the engine passes the markers on as their text, not as no text


SHORTLIST = 1024  # tokens the grammar is asked about first
ENOUGH = 40  # the chains' top_k: with this many allowed tokens on the shortlist, no other token can matter
# Nor can a token this far below the best allowed one (e^-12 of its probability): min_p drops it.
MARGIN = 12.0

TOKEN_DATA = np.dtype([("id", np.int32), ("logit", np.float32), ("p", np.float32)])


def check_grammar(grammar: str) -> bool:
    """Whether llama.cpp accepts the grammar. It must not name tokens: there is no vocabulary to look them up in."""
    import llama_cpp

    sampler = llama_cpp.llama_sampler_init_grammar(None, grammar.encode(), b"root")
    if not sampler:
        return False
    llama_cpp.llama_sampler_free(sampler)
    return True


def token_id(lib, vocab, text: str) -> int:
    """The id of the single token with this text."""
    raw = text.encode()
    ids = (lib.llama_token * (len(raw) + 2))()
    n = lib.llama_tokenize(vocab, raw, len(raw), ids, len(ids), False, True)
    if n != 1:
        raise ValueError(f"{text!r} is not a single token of this model")
    return ids[0]


class Vocab:
    """What the constraints of one model's requests have in common."""

    def __init__(self, lib, vocab) -> None:
        self.lib = lib
        self.vocab = vocab
        tokens = range(lib.llama_vocab_n_tokens(vocab))
        self.eog = [t for t in tokens if lib.llama_vocab_is_eog(vocab, t)]
        # They come out as no text, so the client would not see what the grammar took them for.
        self.control = {t for t in tokens if lib.llama_vocab_is_control(vocab, t)} - set(self.eog)

    def sampler(self, constraint: Constraint):
        """A llama.cpp sampler for the constraint. Whoever owns the chain it is added to frees it with the chain."""
        key = next(_keys)
        _live[key] = _Constrained(self, constraint)
        return self.lib.llama_sampler_init(_interface(self.lib), key)


class _Constrained:
    def __init__(self, vocab: Vocab, constraint: Constraint) -> None:
        lib = self.lib = vocab.lib
        self.eog = vocab.eog
        markers = {token_id(lib, vocab.vocab, text) for text in constraint.markers}
        banned = {token_id(lib, vocab.vocab, text) for text in constraint.banned}
        self.never = np.array(sorted(vocab.control - markers | banned), dtype=np.int64)
        self.trigger = None if constraint.trigger is None else token_id(lib, vocab.vocab, constraint.trigger)
        self.active = constraint.grammar is not None and constraint.trigger is None
        self.failed = False
        self.grammar = None
        if constraint.grammar is not None:
            self.grammar = lib.llama_sampler_init_grammar(vocab.vocab, constraint.grammar.encode(), b"root")
            if not self.grammar:
                raise ValueError("llama.cpp does not accept the request's grammar")

    def _allowed(self, tokens: np.ndarray) -> np.ndarray:
        """Which of these TOKEN_DATA entries the grammar allows next."""
        lib = self.lib
        tokens = np.ascontiguousarray(tokens).copy()
        tokens["logit"] = 0.0
        data = tokens.ctypes.data_as(ctypes.POINTER(lib.llama_token_data))
        candidates = lib.llama_token_data_array(data, len(tokens), -1, False)
        lib.llama_sampler_apply(self.grammar, ctypes.byref(candidates))
        return tokens["logit"] == 0.0

    def apply(self, candidates) -> None:
        tokens = np.ctypeslib.as_array(
            ctypes.cast(candidates.data, ctypes.POINTER(ctypes.c_byte)), (candidates.size * TOKEN_DATA.itemsize,)
        ).view(TOKEN_DATA)
        if len(self.never):
            tokens["logit"][np.isin(tokens["id"], self.never)] = -np.inf
        if not self.active:
            return
        kept = None
        if not self.failed:
            kept = self._shortlist(tokens)
            if kept is None:
                kept = tokens[self._allowed(tokens) & (tokens["logit"] > -np.inf)]
        if kept is None or not len(kept):
            # Not reachable with a grammar whose every state has a next character. End the reply, not the process.
            self.failed = True
            log.error("the grammar allows no token; ending the reply")
            kept = tokens[np.isin(tokens["id"], self.eog)]
        tokens[: len(kept)] = kept.copy()
        candidates.size = len(kept)
        candidates.sorted = False

    def _shortlist(self, tokens: np.ndarray) -> np.ndarray | None:
        """The allowed tokens among the most likely ones, or None if a less likely one could matter too."""
        if len(tokens) <= SHORTLIST:
            return None
        likely = tokens[np.argpartition(tokens["logit"], -SHORTLIST)[-SHORTLIST:]]
        floor = likely["logit"].min()
        kept = likely[self._allowed(likely) & (likely["logit"] > -np.inf)]
        if len(kept) >= ENOUGH or (len(kept) and floor <= kept["logit"].max() - MARGIN):
            return kept
        return None

    def accept(self, token: int) -> None:
        if self.grammar is None or self.failed or not (self.active or token == self.trigger):
            return
        self.active = True
        if not self._allowed(np.array([(token, 0, 0)], dtype=TOKEN_DATA))[0]:
            self.failed = True
            log.error("token %d was sampled against the grammar; ending the reply", token)
            return
        self.lib.llama_sampler_accept(self.grammar, token)

    def free(self) -> None:
        if self.grammar:
            self.lib.llama_sampler_free(self.grammar)
            self.grammar = None


# llama.cpp calls back with the key it was given; the callbacks themselves live as long as the process.
_live: dict[int, _Constrained] = {}
_keys = itertools.count(1)
_shared = None


def _interface(lib):
    global _shared
    if _shared is None:
        interface = lib.llama_sampler_i()
        interface.name = lib.llama_sampler_i_name(lambda sampler: b"constraint")
        interface.accept = lib.llama_sampler_i_accept(lambda sampler, token: _live[sampler.contents.ctx].accept(token))
        interface.apply = lib.llama_sampler_i_apply(lambda sampler, c: _live[sampler.contents.ctx].apply(c.contents))
        interface.free = lib.llama_sampler_i_free(lambda sampler: _live.pop(sampler.contents.ctx).free())
        _shared = interface
    return ctypes.byref(_shared)
