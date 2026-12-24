"""Messages to prompt tokens, for both engines.

A chat template writes the model's control tokens (<|end|>, <|system|>, ...)
as text, between the messages' own text, and the tokenizer then turns every
such spelling into the token. A message that contains the text "<|end|>"
would so end its own turn and could open another. chat_tokens() keeps the two
apart: only the template's markers become control tokens, and the same
characters in a message are tokenized as the ordinary text they are.
"""

import re
from collections.abc import Iterable
from weakref import WeakKeyDictionary


class Marker(str):
    """A control token's text, written by this server."""


class Marked(str):
    """Message text in which this server wrote markers itself, where the template has no rule for them. The parts that
    are not a Marker are message text like any other."""

    parts: tuple[str, ...]

    def __new__(cls, parts: Iterable[str]) -> "Marked":
        parts = tuple(parts)
        text = super().__new__(cls, "".join(parts))
        text.parts = parts
        return text


_spellings: WeakKeyDictionary = WeakKeyDictionary()  # chat format -> pattern of its model's control tokens


def _spelling(lib, vocab, chat_format) -> re.Pattern:
    """Matches the first character of every control token's text."""
    if (pattern := _spellings.get(chat_format)) is None:
        control = lib.LLAMA_TOKEN_ATTR_CONTROL | lib.LLAMA_TOKEN_ATTR_UNKNOWN
        texts = [
            lib.llama_vocab_get_text(vocab, token).decode("utf-8", errors="ignore")
            for token in range(lib.llama_vocab_n_tokens(vocab))
            if lib.llama_vocab_get_attr(vocab, token) & control
        ]
        options = "|".join(re.escape(text) for text in texts if text) or "(?!)"
        pattern = _spellings[chat_format] = re.compile(f"(?={options}).", re.DOTALL)
    return pattern


def _broken(value, spelling: re.Pattern, mark: str):
    """The message, or part of one, with `mark` inside every control token's text."""
    if isinstance(value, Marked):
        return "".join(p if isinstance(p, Marker) else _broken(p, spelling, mark) for p in value.parts)
    if isinstance(value, str):
        return spelling.sub(lambda first: first[0] + mark, value)
    if isinstance(value, dict):
        return {_broken(k, spelling, mark): _broken(v, spelling, mark) for k, v in value.items()}
    if isinstance(value, list):
        return [_broken(v, spelling, mark) for v in value]
    return value


def chat_tokens(lib, vocab, chat_format, messages: list[dict]) -> list[int]:
    """The chat template applied to the messages, as token ids."""
    formatted = chat_format(messages=messages)
    pieces = [formatted.prompt]
    # A private-use character the conversation does not contain. The prompt is cut wherever it comes out of the
    # template, so no piece holds the whole text of a control token from a message.
    mark = next(c for c in map(chr, range(0xE000, 0x110000)) if c not in formatted.prompt)
    broken = _broken(messages, _spelling(lib, vocab, chat_format), mark)
    if broken != messages:  # rare; otherwise the prompt is tokenized in one go
        pieces = chat_format(messages=broken).prompt.split(mark)

    ids: list[int] = []
    for i, piece in enumerate(pieces):
        text = piece.encode("utf-8")
        tokens = (lib.llama_token * (len(text) + 2))()
        add_bos = i == 0 and not formatted.added_special
        n = lib.llama_tokenize(vocab, text, len(text), tokens, len(tokens), add_bos, True)
        if n < 0:
            raise RuntimeError(f"llama_tokenize failed ({n})")
        ids += tokens[:n]
    return ids
