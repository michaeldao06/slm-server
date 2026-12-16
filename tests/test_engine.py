"""The sequential engine's text path, over the served model's vocabulary."""

import codecs
import ctypes
from functools import partial
from pathlib import Path

import llama_cpp
import pytest

from server.config import Config
from server.engine import GenParams, LlamaEngine

MODEL = Path(__file__).parent.parent / "models" / "phi-4-mini-q4km.gguf"


@pytest.mark.skipif(not MODEL.exists(), reason=f"models/{MODEL.name} is missing")
def test_no_token_with_text_is_served_as_nothing(monkeypatch):
    monkeypatch.setattr(llama_cpp, "Llama", partial(llama_cpp.Llama, vocab_only=True))
    engine = LlamaEngine(Config(model_path=str(MODEL)))
    engine.load()
    vocab = llama_cpp.llama_model_get_vocab(engine._llm.model)
    tokens = [t for t in range(llama_cpp.llama_vocab_n_tokens(vocab)) if not llama_cpp.llama_vocab_is_eog(vocab, t)]
    monkeypatch.setattr(engine._llm, "generate", lambda prompt, **kwargs: (t for t in tokens))
    served = list(engine._pieces([], GenParams(max_tokens=len(tokens))))

    # What llama.cpp itself says each token is, given room for any piece. The decoder
    # matches the engine's: a token that only starts a character has no text yet.
    buf = ctypes.create_string_buffer(4096)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    expected = []
    for token in tokens:
        n = llama_cpp.llama_token_to_piece(vocab, token, buf, len(buf), 0, False)
        assert n >= 0
        expected.append(decoder.decode(buf.raw[:n]))

    lost = [token for token, got, want in zip(tokens, served, expected, strict=True) if want and not got]
    assert not lost, f"{len(lost)} tokens with text came back empty, first ids {lost[:5]}"
