"""server/json_schema.py: what its grammars let through, checked on the tiny model's vocabulary."""

import json
import random
import time
from contextlib import closing

import pytest

from server.constraints import check_grammar
from server.json_schema import MAX_COUNT, Compiler, SchemaError, compile_schema
from server.json_schema import matches as server_matches

from grammars import TINY, GrammarTester, matches, strict_loads

needs_tiny_model = pytest.mark.skipif(not TINY.exists(), reason=f"models/{TINY.name} is missing")


@pytest.fixture(scope="module")
def tester():
    with closing(GrammarTester()) as tester:
        yield tester


def obj(required=None, /, additional=False, **properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else required,
        "additionalProperties": additional,
    }


STR, INT, NUM = {"type": "string"}, {"type": "integer"}, {"type": "number"}
TREE = {
    "$defs": {"node": obj(["value"], value=INT, children={"type": "array", "items": {"$ref": "#/$defs/node"}})},
    "$ref": "#/$defs/node",
}
SHAPES = {
    "anyOf": [
        obj(kind={"const": "circle"}, radius={"type": "number", "exclusiveMinimum": 0}),
        obj(kind={"const": "square"}, side=NUM),
    ]
}
SCHEMAS = {
    "anything": {},
    "object": {"type": "object"},
    "empty object": {"type": "object", "properties": {}},
    "flat": obj(name=STR, age=INT, ok={"type": "boolean"}, none={"type": "null"}),
    "all optional": obj([], a=INT, b=INT, c=INT),
    "some optional": obj(["b"], a=INT, b=INT, c=INT),
    "nullable": obj(x={"type": ["string", "null"]}, y={"anyOf": [INT, {"type": "null"}]}),
    "map": {"type": "object", "additionalProperties": INT},
    "listed and other properties": obj(["name"], additional=INT, name=STR, nam={"type": "boolean"}, note=STR),
    "required but not listed": {"type": "object", "required": ["id"], "additionalProperties": INT},
    "forbidden property": obj([], a=INT, b=False),
    "enum": {"enum": ["a", 1, 1.5, None, True, {"k": [1, "é"]}, 'quo"te\\ \n']},
    "enum of a type": {"type": "string", "enum": ["a", 1, "b"]},
    "const": {"const": {"a": [1, 2]}},
    "lengths": {"type": "string", "minLength": 2, "maxLength": 5},
    "long minimum": {"type": "string", "minLength": 120, "maxLength": 260},
    "items": {"type": "array", "items": INT, "minItems": 1, "maxItems": 3},
    "no items": {"type": "array", "items": INT, "maxItems": 0},
    "at least two": {"type": "array", "items": {"type": "boolean"}, "minItems": 2},
    "tuple": {"type": "array", "prefixItems": [STR, INT], "minItems": 2, "maxItems": 2},
    "tuple and more": {"type": "array", "prefixItems": [STR], "items": INT, "minItems": 2, "maxItems": 4},
    "tuple, any more": {"type": "array", "prefixItems": [STR], "minItems": 3},
    "percent": {"type": "integer", "minimum": 0, "maximum": 100},
    "signed": {"type": "integer", "minimum": -37, "exclusiveMaximum": 215},
    "negative": {"type": "integer", "maximum": -5},
    "probability": {"type": "number", "minimum": 0, "maximum": 1},
    "open interval": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
    "decimals": {"type": "number", "minimum": -1.25, "maximum": 13.705},
    "narrow": {"type": "number", "exclusiveMinimum": 3.14, "exclusiveMaximum": 3.15},
    "below zero": {"type": "number", "minimum": -2.5, "exclusiveMaximum": -0.5},
    "price": {"type": "number", "minimum": 0},
    "recursive": TREE,
    "union": SHAPES,
    "discriminated": {"oneOf": SHAPES["anyOf"], "discriminator": {"propertyName": "kind"}},
    "one of types": {"oneOf": [STR, INT, {"type": "array", "items": STR}]},
    "allOf of one": obj(x={"allOf": [{"$ref": "#/$defs/s"}], "description": "d"}) | {"$defs": {"s": STR}},
    **{name: {"type": "string", "format": name} for name in ("date", "time", "date-time", "uuid", "ipv4")},
}


@needs_tiny_model
@pytest.mark.parametrize("name", SCHEMAS)
def test_every_text_the_grammar_generates_matches_the_schema(tester, name):
    schema = SCHEMAS[name]
    grammar = compile_schema(schema)
    assert check_grammar(grammar)
    rng = random.Random(name)
    texts = [tester.random_text(grammar, rng) for _ in range(60)]
    done = [text for text in texts if text is not None]
    assert len(done) >= 10
    for text in done:
        assert matches(strict_loads(text), schema), text
        assert server_matches(strict_loads(text), schema), text  # so a forced call is never dropped


YES_NO = [
    ("flat", '{"name": "x", "age": 3, "ok": true, "none": null}', True),
    ("flat", '{\n  "name": "x",\n  "age": 3,\n  "ok": true,\n  "none": null\n}', True),
    ("flat", '{"name": "x", "age": 3, "ok": true}', False),
    ("flat", '{"name": "x", "age": 3.5, "ok": true, "none": null}', False),
    ("flat", '{"name": "x", "age": 3, "ok": true, "none": null, "more": 1}', False),
    ("flat", '{"name": "x", "age": 3, "ok": true, "none": null} ', False),
    ("all optional", "{}", True),
    ("all optional", '{"b": 1}', True),
    ("all optional", '{"a": 1, "c": 2}', True),
    ("all optional", '{, "c": 2}', False),
    ("listed and other properties", '{"name": "x", "other": 1, "names": 2, "na": 3}', True),
    ("listed and other properties", '{"name": "x", "other": "y"}', False),
    ("listed and other properties", '{"name": "x", "note": 1}', False),  # listed, so not one of the others
    ("listed and other properties", '{"name": "x", "n\\u006fte": 1}', False),
    ("lengths", '"ab"', True),
    ("lengths", '"a"', False),
    ("lengths", '"é漢😀\\n\\u00e9"', True),  # length counts characters, not bytes or escapes
    ("lengths", '"abcdef"', False),
    ("percent", "100", True),
    ("percent", "101", False),
    ("percent", "007", False),
    ("probability", "0.25", True),
    ("probability", "1.0", True),
    ("probability", "1.01", False),
    ("probability", "-0.1", False),
    ("open interval", "0.0", False),
    ("open interval", "0.001", True),
    ("decimals", "-1.25", True),
    ("decimals", "-1.26", False),
    ("decimals", "13.7049", True),
    ("decimals", "13.71", False),
    ("date", '"2028-02-29"', True),
    ("date", '"2027-02-29"', False),
    ("date", '"2000-02-29"', True),
    ("date", '"1900-02-29"', False),
    ("recursive", '{"value": 1, "children": [{"value": 2}, {"value": 3, "children": []}]}', True),
    ("recursive", '{"value": 1, "children": [{"children": []}]}', False),
    ("object", '{"a": {"b": [1, "x", {}]}}', True),
    ("object", "[]", False),
    ("anything", '"\\ud83d"', False),  # half a surrogate pair is not text
]


@needs_tiny_model
@pytest.mark.parametrize("name, text, accepted", YES_NO)
def test_the_grammar_accepts(tester, name, text, accepted):
    assert tester.accepts(compile_schema(SCHEMAS[name]), text) is accepted


@needs_tiny_model
@pytest.mark.parametrize("longest", [99, 100, 101, 1999, 2000, 5000, 12345])
def test_a_long_limit_is_a_limit(tester, longest):
    """llama.cpp reads x{0,5000} as "any number of x"."""
    grammar = compile_schema({"type": "string", "maxLength": longest})
    assert tester.accepts(grammar, f'"{"ab" * (longest // 2)}{"c" * (longest % 2)}"')
    assert not tester.accepts(grammar, f'"{"ab" * (longest // 2)}{"c" * (longest % 2)}d"')


@needs_tiny_model
def test_integer_bounds_exactly(tester):
    rng = random.Random(1)
    for _ in range(40):
        low, high = sorted(rng.randint(-1200, 1200) for _ in range(2))
        grammar = compile_schema({"type": "integer", "minimum": low, "maximum": high})
        around = {low - 1, low, low + 1, high - 1, high, high + 1, 0, *(rng.randint(-1300, 1300) for _ in range(20))}
        for n in around:
            assert tester.accepts(grammar, str(n)) == (low <= n <= high), (n, low, high)


@needs_tiny_model
def test_decimal_bounds_exactly(tester):
    rng = random.Random(2)
    for _ in range(40):
        low, high = sorted(rng.randint(-3000, 3000) for _ in range(2))
        if low == high:
            continue
        open_low, open_high = rng.random() < 0.5, rng.random() < 0.5
        schema = {
            "type": "number",
            "exclusiveMinimum" if open_low else "minimum": low / 100,
            "exclusiveMaximum" if open_high else "maximum": high / 100,
        }
        grammar = compile_schema(schema)
        for n in {low - 1, low, low + 1, high - 1, high, high + 1, *(rng.randint(-3100, 3100) for _ in range(20))}:
            text = f"{'-' if n < 0 else ''}{abs(n) // 100}.{abs(n) % 100:02d}"
            inside = (low < n if open_low else low <= n) and (n < high if open_high else n <= high)
            assert tester.accepts(grammar, text) == inside, (text, schema)


REFUSED = [
    ({"type": "string", "pattern": "^a+$"}, "pattern"),
    ({"type": "string", "format": "email"}, "format"),
    ({"type": "string", "format": "date", "maxLength": 3}, "format"),
    ({"type": "integer", "multipleOf": 5}, "multipleOf"),
    ({"type": "array", "uniqueItems": True}, "uniqueItems"),
    ({"type": "array", "contains": INT}, "contains"),
    ({"type": "object", "minProperties": 1}, "minProperties"),
    ({"type": "object", "patternProperties": {"^x": INT}}, "patternProperties"),
    ({"type": "object", "propertyNames": STR}, "propertyNames"),
    ({"not": STR}, "not"),
    ({"if": {}, "then": {}}, "if"),
    ({"type": "string", "minlength": 3}, "minlength"),
    ({"allOf": [obj(a=INT), obj(b=INT)]}, "allOf"),
    ({"oneOf": [INT, NUM]}, "oneOf"),
    ({"oneOf": [obj([], a=INT), obj([], b=INT)]}, "oneOf"),
    ({"anyOf": [INT], "minimum": 3}, "anyOf"),
    ({"type": "string", "enum": ["abc"], "maxLength": 2}, "enum"),
    ({"type": "string", "enum": [1]}, "enum"),
    ({"enum": []}, "enum"),
    ({"enum": [float("nan")]}, "enum"),
    ({"enum": ["\ud800"]}, "enum"),
    ({"$ref": "#/$defs/missing"}, "points at nothing"),
    ({"$ref": "https://example.com/s.json"}, "$ref"),
    ({"$ref": "#"}, "refers to itself"),
    ({"$defs": {"a": {"anyOf": [{"$ref": "#/$defs/a"}, INT]}}, "$ref": "#/$defs/a"}, "refers to itself"),
    ({"$defs": {"a": obj(a={"$ref": "#/$defs/a"})}, "$ref": "#/$defs/a"}, "no finite JSON"),
    ({"type": "text"}, "type"),
    ({"type": []}, "type"),
    ({"type": "string", "minLength": 3, "maxLength": 2}, "minLength"),
    ({"type": "string", "maxLength": MAX_COUNT + 1}, "maxLength"),
    ({"type": "string", "maxLength": -1}, "maxLength"),
    ({"type": "array", "prefixItems": [INT], "items": False, "minItems": 2}, "minItems"),
    ({"type": "integer", "minimum": 5, "maximum": 4}, "bounds"),
    ({"type": "integer", "exclusiveMinimum": 1, "exclusiveMaximum": 2}, "bounds"),
    ({"type": "number", "minimum": 0.0000001}, "minimum"),
    ({"type": "integer", "minimum": True}, "minimum"),
    (obj(a=False), "a"),
    ({"type": "object", "properties": []}, "properties"),
    ({"type": "object", "required": 5}, "required"),
    ({"oneOf": [{"type": 5}, {"type": "object", "required": 5}]}, "oneOf"),
    ([], "schema root"),
    ("string", "schema root"),
]


@pytest.mark.parametrize("schema, word", REFUSED)
def test_what_cannot_be_enforced_is_refused_by_name(schema, word):
    with pytest.raises(SchemaError, match=word.replace("$", r"\$")):
        compile_schema(schema)


def test_the_error_says_where():
    schema = obj(user=obj(mail={"type": "string", "format": "email"}))
    with pytest.raises(SchemaError, match="^/properties/user/properties/mail/format: this server cannot enforce 'email'"):
        compile_schema(schema)


def test_deep_nesting_is_an_error_not_a_crash():
    schema = {"type": "string"}
    for _ in range(5000):
        schema = {"type": "array", "items": schema}
    with pytest.raises(SchemaError, match="nested too deeply"):
        compile_schema(schema)


def nested(depth: int, wrap) -> dict:
    schema = STR
    for _ in range(depth):
        schema = wrap(schema)
    return schema


# Schemas that fail only after the ones inside them were compiled, which lenient mode then tries again without what failed.
FAILS_LATE = {
    "options that overlap": lambda s: {"oneOf": [s, {}]},
    "a name without a JSON text": lambda s: {"type": "object", "properties": {"\ud800": s}},
    "both": lambda s: {"oneOf": [{"type": "object", "properties": {"\ud800": s}}, {}]},
}


@pytest.mark.parametrize("wrap", FAILS_LATE.values(), ids=FAILS_LATE)
def test_a_level_of_nesting_adds_work_and_does_not_multiply_it(monkeypatch, wrap):
    compiled = []
    strict = Compiler._strict
    monkeypatch.setattr(Compiler, "_strict", lambda self, *args: compiled.append(1) or strict(self, *args))

    def work(depth: int) -> int:
        compiled.clear()
        Compiler().compile(nested(depth, wrap), lenient=True)
        return len(compiled)

    assert work(10) - work(9) == work(5) - work(4)


def test_a_malformed_schema_is_refused_in_lenient_mode_too():
    with pytest.raises(SchemaError, match="is not a valid JSON Schema"):
        Compiler().compile({"oneOf": [STR, {"type": None, "minimum": 0}]}, lenient=True)


LINKS = {f"d{i}": obj(next={"$ref": f"#/$defs/d{i + 1}"}, **{f"p{j}": STR for j in range(200)}) for i in range(80)}
TOO_MUCH = {
    "oneOf of constants": {"oneOf": [{"const": i} for i in range(3000)]},
    "oneOf of enums": {"oneOf": [{"enum": [f"{c}{i}" for i in range(2000)]} for c in "abcd"]},
    "properties": obj([], **{f"p{i}": {"type": "number", "minimum": -1.234567, "maximum": i} for i in range(20000)}),
    # Whether the first of a chain of definitions can end is only known after as many rounds as the chain is long.
    "a chain of references": {"$defs": {**LINKS, "d80": STR}, "$ref": "#/$defs/d0"},
}


@pytest.mark.parametrize("lenient", [False, True])
@pytest.mark.parametrize("name", TOO_MUCH)
def test_a_schema_that_takes_too_long_is_refused(name, lenient):
    start = time.perf_counter()
    with pytest.raises(SchemaError, match="too much work"):
        Compiler().compile(TOO_MUCH[name], lenient)
    assert time.perf_counter() - start < 3  # a tenth of that on an idle machine


def test_the_limit_is_on_all_schemas_of_a_request():
    compiler = Compiler()
    options = {"oneOf": [{"const": i} for i in range(300)]}
    with pytest.raises(SchemaError, match="too much work"):
        for _ in range(128):
            compiler.compile(options)


def test_large_schemas_of_an_honest_shape_are_not_refused():
    models = {
        f"M{i}": obj(**{f"f{j}": {"$ref": f"#/$defs/M{i + 1}"} if i < 59 and not j else STR for j in range(15)}) for i in range(60)
    }
    union = {"oneOf": [obj(kind={"const": f"k{i}"}, a=STR, b=INT) for i in range(100)]}
    compiler = Compiler()
    compiler.compile({"$defs": models, "$ref": "#/$defs/M0"})
    compiler.compile(union)
    compiler.compile({"enum": [f"v{i}" for i in range(5000)]})
    for i in range(128):  # as many tools as a request may have
        compiler.compile(obj([], **{f"p{i}_{j}": {"type": "integer", "minimum": 0, "maximum": 100} for j in range(10)}), lenient=True)


@needs_tiny_model
def test_lenient_loosens_only_what_it_cannot_enforce(tester):
    schema = obj(
        code={"type": "string", "pattern": "^[A-Z]{3}$"},
        mail={"type": "string", "format": "email"},
        step={"type": "integer", "multipleOf": 5, "minimum": 0},
        both={"allOf": [INT, NUM]},
        tags={"type": "array", "items": INT, "uniqueItems": True},
    )
    compiler = Compiler()
    grammar = compiler.text(compiler.compile(schema, lenient=True))
    good = {"code": "x", "mail": "y", "step": 3, "both": "z", "tags": [1, 1]}
    assert tester.accepts(grammar, json.dumps(good))
    assert not tester.accepts(grammar, json.dumps({**good, "step": -5}))
    assert not tester.accepts(grammar, json.dumps({**good, "tags": ["a"]}))
    assert not tester.accepts(grammar, json.dumps({**good, "code": 1}))


VALUES = [
    None, True, False, 0, 1, -1, 3, 7.0, 0.5, -1.25, 3.145, 100, 101, 1e300, "", "a", "ab", "abcdef", "x" * 200, "1", "é漢😀",
    "circle", "square",
    [], [1], [1, 2], ["a"], ["a", 1], ["a", 1, 2, 3, 4], [True, False], [None], {}, {"k": [1, "é"]}, {"a": [1, 2]},
]  # fmt: skip


def test_matches_agrees_with_the_reference():
    """On fixed values, on objects made of the schemas' property names, and on nestings of both."""
    rng = random.Random(1)
    names = ["name", "age", "ok", "none", "a", "b", "c", "x", "y", "nam", "id", "value", "children", "kind", "radius", "side"]
    values = list(VALUES)
    for size in (600, 600):
        values += [{n: rng.choice(values) for n in rng.sample(names, rng.randint(0, 5))} for _ in range(size)]
        values += [rng.choices(values, k=rng.randint(0, 4)) for _ in range(size // 3)]
    for name, schema in SCHEMAS.items():
        found = [server_matches(value, schema) for value in values]
        assert found == [matches(value, schema) for value in values], name


@pytest.mark.parametrize(
    "name, right, wrong",
    [
        ("date", ["2028-02-29", "0999-12-31"], ["2027-02-29", "20280229", "2028-2-9", "2028-02-29 ", "２028-02-29"]),
        ("time", ["10:00:00Z", "23:59:59.123+05:30"], ["10:00:00", "24:00:00Z", "10:00Z", "10:60:00Z"]),
        ("date-time", ["2028-02-29T10:00:00Z", "2028-02-29t10:00:00z"], ["2028-02-29", "2028-02-29 10:00:00Z", "2027-02-29T10:00:00Z"]),
        ("uuid", ["123e4567-e89b-12d3-A456-426614174000"], ["123e4567e89b12d3a456426614174000", "x"]),
        ("ipv4", ["10.0.0.1", "255.255.255.255"], ["10.0.0.256", "10.0.1", "10.0.0.01"]),
    ],
)
def test_matches_knows_the_formats(name, right, wrong):
    schema = {"type": "string", "format": name}
    assert [server_matches(text, schema) for text in right + wrong] == [True] * len(right) + [False] * len(wrong)


@pytest.mark.parametrize(
    "schema, value, fits",
    [
        # Keywords the grammar cannot combine are still checked one by one.
        ({"type": "string", "enum": ["abc", "ab"], "maxLength": 2}, "ab", True),
        ({"type": "string", "enum": ["abc", "ab"], "maxLength": 2}, "abc", False),
        (obj([], a=INT, b=INT) | {"anyOf": [{"required": ["a"]}, {"required": ["b"]}]}, {}, False),
        ({"type": "number", "minimum": 0.0000001}, 0, False),
        ({"type": "string", "maxLength": MAX_COUNT + 1}, "x" * (MAX_COUNT + 2), False),
        ({"enum": [1]}, True, False),
        ({"enum": [{"a": [0]}]}, {"a": [False]}, False),
        ({"const": 1}, 1.0, True),
        ({"minLength": 3}, 5, True),
        # What the client guide says cannot be enforced is not.
        ({"type": "string", "pattern": "^a+$"}, "b", True),
        ({"type": "string", "format": "email"}, "b", True),
        ({"type": "integer", "multipleOf": 5}, 3, True),
        ({"not": STR}, "b", True),
        ({"allOf": [INT, NUM]}, "b", True),
        ({"oneOf": [INT, NUM]}, 1, True),
        ({"oneOf": [INT, NUM]}, "b", True),
        ({"oneOf": [INT, STR]}, None, False),
        ({"$defs": {"a": {"anyOf": [{"$ref": "#/$defs/a"}, INT]}}, "$ref": "#/$defs/a"}, "b", False),
        ({"$ref": "https://example.com/s.json"}, 1, True),
        ({"$ref": "#/$defs/missing"}, 1, True),
        ({"type": "object", "patternProperties": {"^x": INT}, "additionalProperties": False}, {"x1": 1}, True),
        # Nor is what makes no sense; a strict tool with such a schema is a 400.
        ({"type": "text"}, 1, True),
        ({"type": 5, "required": 5, "properties": [], "enum": 3, "items": 7}, {}, True),
        ({"type": "integer", "minimum": True, "maximum": "x"}, 0, True),
        ({"anyOf": []}, 0, True),
        ([], 0, True),
    ],
)
def test_what_matches_checks_and_what_it_leaves(schema, value, fits):
    assert server_matches(value, schema) is fits


def test_matching_does_not_double_with_every_level():
    schema = {"$defs": {f"d{i}": {"anyOf": [{"$ref": f"#/$defs/d{i + 1}"}] * 2} for i in range(60)}, "$ref": "#/$defs/d0"}
    schema["$defs"]["d60"] = INT
    assert server_matches(1, schema) and not server_matches("x", schema)


@needs_tiny_model
def test_schemas_compiled_together_keep_their_own_refs(tester):
    compiler = Compiler()
    a = compiler.compile({"$defs": {"x": INT}, "type": "array", "items": {"$ref": "#/$defs/x"}})
    b = compiler.compile({"$defs": {"x": STR}, "type": "array", "items": {"$ref": "#/$defs/x"}})
    grammar = compiler.text(f'"a" {a} | "b" {b}')
    assert tester.accepts(grammar, "a[1]") and tester.accepts(grammar, 'b["1"]')
    assert not tester.accepts(grammar, 'a["1"]') and not tester.accepts(grammar, "b[1]")
