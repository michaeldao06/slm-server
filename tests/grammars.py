"""For the tests: what a grammar accepts, according to llama.cpp itself, and
whether a value matches a JSON Schema, by code that shares nothing with
server/json_schema.py."""

import ctypes
import datetime
import json
import random
import re
import string
import uuid
from contextlib import closing
from decimal import Decimal
from pathlib import Path

import llama_cpp

TINY = Path(__file__).parent.parent / "models" / "qwen3-0.6b-q8.gguf"
SIMPLE = string.ascii_letters + string.digits + string.punctuation + " \n\té漢😀"


class GrammarTester:
    """A model's vocabulary, without the model: enough to run its tokens through a grammar."""

    def __init__(self, path=TINY) -> None:
        params = llama_cpp.llama_model_default_params()
        params.vocab_only = True
        self.model = llama_cpp.llama_model_load_from_file(str(path).encode(), params)
        self.vocab = llama_cpp.llama_model_get_vocab(self.model)
        self.end = llama_cpp.llama_vocab_eot(self.vocab)
        self.letters = {}
        for letter in SIMPLE:
            if len(ids := self.tokenize(letter)) == 1:
                self.letters[ids[0]] = letter

    def close(self) -> None:
        llama_cpp.llama_model_free(self.model)

    def tokenize(self, text: str) -> list[int]:
        raw = text.encode()
        ids = (llama_cpp.llama_token * (len(raw) + 8))()
        return ids[: llama_cpp.llama_tokenize(self.vocab, raw, len(raw), ids, len(ids), False, True)]

    def _sampler(self, grammar: str):
        sampler = llama_cpp.llama_sampler_init_grammar(self.vocab, grammar.encode(), b"root")
        assert sampler, f"llama.cpp refuses the grammar:\n{grammar}"
        return _Sampler(sampler)

    def accepts(self, grammar: str, text: str) -> bool:
        with closing(self._sampler(grammar)) as sampler:
            for token in self.tokenize(text):
                if not sampler.allowed([token]):
                    return False
                sampler.accept(token)
            return bool(sampler.allowed([self.end]))

    def random_text(self, grammar: str, rng: random.Random, longest: int = 600) -> str | None:
        """A text the grammar accepts, spelled a character at a time, or None if it got too long."""
        text = []
        ids = [*self.letters, self.end]
        closers = [token for token, letter in self.letters.items() if letter in '"}],']
        with closing(self._sampler(grammar)) as sampler:
            while len(text) < longest:
                allowed = sampler.allowed(ids)
                assert allowed, f"dead end after {''.join(text)!r}"
                if self.end in allowed and (len(allowed) == 1 or rng.random() < 0.5):
                    return "".join(text)
                ending = [token for token in closers if token in allowed]
                token = rng.choice(ending if ending and rng.random() < 0.3 else [t for t in allowed if t != self.end])
                text.append(self.letters[token])
                sampler.accept(token)
        return None


class _Sampler:
    def __init__(self, sampler) -> None:
        self._sampler = sampler

    def close(self) -> None:
        llama_cpp.llama_sampler_free(self._sampler)

    def allowed(self, tokens: list[int]) -> list[int]:
        data = (llama_cpp.llama_token_data * len(tokens))(*[(token, 0.0, 0.0) for token in tokens])
        candidates = llama_cpp.llama_token_data_array(data, len(tokens), -1, False)
        llama_cpp.llama_sampler_apply(self._sampler, ctypes.byref(candidates))
        return [entry.id for entry in data if entry.logit == 0.0]

    def accept(self, token: int) -> None:
        llama_cpp.llama_sampler_accept(self._sampler, token)


def _is(value, kind: str) -> bool:
    if kind in ("number", "integer"):
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        return number and (kind == "number" or value == int(value))
    return type(value) is {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}[kind]


def _same(a, b) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


FORMAT_CHECKS = {
    "date": datetime.date.fromisoformat,
    "time": datetime.time.fromisoformat,
    "date-time": datetime.datetime.fromisoformat,
    "uuid": uuid.UUID,
    "ipv4": __import__("ipaddress").IPv4Address,
}


def matches(value, schema, root=None) -> bool:
    """JSON Schema 2020-12, for the keywords the tests use."""
    root = schema if root is None else root
    if isinstance(schema, bool):
        return schema

    def ok(v, s):
        return matches(v, s, root)

    if "$ref" in schema:
        node = root
        for part in schema["$ref"].split("/")[1:]:
            node = node[part]
        if not ok(value, node):
            return False
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is(value, t) for t in types):
            return False
    if "enum" in schema and not any(_same(value, v) for v in schema["enum"]):
        return False
    if "const" in schema and not _same(value, schema["const"]):
        return False
    if "anyOf" in schema and not any(ok(value, s) for s in schema["anyOf"]):
        return False
    if "oneOf" in schema and sum(ok(value, s) for s in schema["oneOf"]) != 1:
        return False
    if "allOf" in schema and not all(ok(value, s) for s in schema["allOf"]):
        return False
    if isinstance(value, str):
        if not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", 10**9):
            return False
        if "format" in schema:
            try:
                FORMAT_CHECKS[schema["format"]](value)
            except ValueError:
                return False
    if _is(value, "number"):
        value = Decimal(str(value))
        tests = {
            "minimum": lambda b: value >= b,
            "maximum": lambda b: value <= b,
            "exclusiveMinimum": lambda b: value > b,
            "exclusiveMaximum": lambda b: value < b,
        }
        if not all(test(Decimal(str(schema[key]))) for key, test in tests.items() if key in schema):
            return False
    if isinstance(value, list):
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", 10**9):
            return False
        first = schema.get("prefixItems", [])
        if not all(ok(v, s) for v, s in zip(value, first)):
            return False
        if not all(ok(v, schema.get("items", True)) for v in value[len(first) :]):
            return False
    if isinstance(value, dict):
        listed = schema.get("properties", {})
        if not all(name in value for name in schema.get("required", [])):
            return False
        for name, v in value.items():
            if not ok(v, listed.get(name, schema.get("additionalProperties", True))):
                return False
    return True


def strict_loads(text: str):
    """json.loads() that also refuses what is not JSON: NaN, Infinity, and text that cannot be sent."""

    def refuse(name):
        raise ValueError(name)

    value = json.loads(text, parse_constant=refuse)
    json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
    assert not re.search(r"\binf\b", str(value))
    return value
