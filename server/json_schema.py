"""JSON Schema to a llama.cpp grammar (GBNF), refusing what it cannot enforce.

Every text the compiled grammar accepts is JSON that matches the schema. The
reverse does not hold: where a schema leaves something open the grammar may
pick one form of it. Properties come in the order the schema lists them, and
properties a schema neither lists nor asks for with additionalProperties are
not generated.

A keyword this module does not know is an error (SchemaError), not something
to skip: the caller would otherwise be promised a match nobody checks. With
lenient=True the part of the schema that cannot be enforced is loosened
instead, down to "any value of that type"; that is for tool parameters, where
OpenAI does not promise a match either unless the tool is strict.

matches() checks a finished value against a schema, for tool calls that the
grammar did not hold to it.

llama-cpp-python has a converter of its own; it silently ignores keywords it
does not support, so it cannot be used for this.
"""

import datetime
import json
import math
import re
from decimal import Decimal
from urllib.parse import unquote

MAX_GRAMMAR_CHARS = 200_000
MAX_COUNT = 100_000  # the largest minLength, maxLength, minItems or maxItems
# Work that the schemas of one request may take, in steps of about 0.2 microseconds. compile() has a thread of the pool
# that every request needs, matches() the event loop.
MAX_STEPS = 1_000_000
MAX_MATCH_STEPS = 500_000

# They say nothing about which values are valid.
ANNOTATIONS = {
    "title", "description", "default", "example", "examples", "deprecated", "readOnly", "writeOnly",
    "$comment", "$schema", "$id", "$defs", "definitions", "discriminator",
}  # fmt: skip
OBJECT = {"properties", "required", "additionalProperties"}
ARRAY = {"items", "prefixItems", "additionalItems", "minItems", "maxItems"}
STRING = {"minLength", "maxLength", "format"}
NUMBER = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}
COMBINING = ("$ref", "anyOf", "oneOf", "allOf", "enum", "const")
KNOWN = {"type", *OBJECT, *ARRAY, *STRING, *NUMBER, *COMBINING}
TYPES = ("object", "array", "string", "number", "integer", "boolean", "null")

# Whitespace is bounded so that a model cannot fill its max_tokens with it. A \u escape cannot be half of a
# surrogate pair: such a string parses but is not text. Numbers have a bounded number of digits, so none
# overflows a double.
BASE = r'''
ws ::= (" " | "\n" [ \t]{0,20})?
hex ::= [0-9a-fA-F]
char ::= [^"\\\x00-\x1F\x7F] | "\\" (["\\/bfnrt] | "u" ([0-9a-cA-CeEfF] hex{3} | [dD] [0-7] hex{2}))
plain ::= [^"\\\x00-\x1F\x7F]
string ::= "\"" char* "\""
integer ::= "-"? ("0" | [1-9] [0-9]{0,14})
number ::= integer ("." [0-9]{1,15})? ([eE] [-+]? [0-9]{1,2})?
boolean ::= "true" | "false"
null ::= "null"
value ::= object | array | string | number | boolean | null
object ::= "{" ws (string ":" ws value ("," ws string ":" ws value)*)? ws "}"
array ::= "[" ws (value ("," ws value)*)? ws "]"
'''

_LEAP = '[1-9] [0-9] ("0" [48] | [2468] [048] | [13579] [26]) | ([2468] [048] | [13579] [26]) "00"'
_DATE = (
    '([1-9] [0-9]{3} "-" (("0" [13578] | "1" [02]) "-" ("0" [1-9] | [12] [0-9] | "3" [01])'
    ' | ("0" [469] | "11") "-" ("0" [1-9] | [12] [0-9] | "30")'
    ' | "02-" ("0" [1-9] | "1" [0-9] | "2" [0-8]))'
    f' | ({_LEAP}) "-02-29")'
)
_CLOCK = '([01] [0-9] | "2" [0-3]) ":" [0-5] [0-9]'
_TIME = f'{_CLOCK} ":" [0-5] [0-9] ("." [0-9]{{1,6}})? ("Z" | [-+] {_CLOCK})'
_BYTE = '("25" [0-5] | "2" [0-4] [0-9] | "1" [0-9]{2} | [1-9]? [0-9])'
FORMATS = {
    "date": _DATE,
    "time": _TIME,
    "date-time": f'{_DATE} "T" {_TIME}',
    "uuid": 'hex{8} "-" hex{4} "-" hex{4} "-" hex{4} "-" hex{12}',
    "ipv4": f'{_BYTE} ("." {_BYTE}){{3}}',
}


class SchemaError(ValueError):
    """A schema that is not valid, or that this server cannot enforce. `path` says where in it."""

    def __init__(self, path: str, problem: str) -> None:
        super().__init__(f"{path or 'the schema root'}: {problem}")


class TooMuchWork(SchemaError):
    """A schema that would take too long. Also an error where a schema that cannot be enforced is loosened."""

    def __init__(self) -> None:
        super().__init__("", "takes too much work to enforce; make it smaller or simpler")


def literal(text: str) -> str:
    """GBNF for exactly this text."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def json_literal(value, path: str) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, allow_nan=False)
        text.encode()
    except ValueError:
        raise SchemaError(path, f"{value!r} has no JSON text") from None
    return literal(text)


# --- numbers within bounds, as digits ---


def _digits(n: int) -> str:
    return "[0-9]" if n == 1 else f"[0-9]{{{n}}}"


def _same_length(low: str, high: str) -> str:
    """The digit strings from low to high, which have the same length."""
    if low == high:
        return literal(low)
    if set(low) == {"0"} and set(high) == {"9"}:
        return _digits(len(low))
    if low[0] == high[0]:
        return f"{literal(low[0])} ({_same_length(low[1:], high[1:])})"
    if len(low) == 1:
        return f"[{low}-{high}]"
    rest = len(low) - 1
    first, last = int(low[0]), int(high[0])
    options = []
    if set(low[1:]) != {"0"}:
        options.append(f"{literal(low[0])} ({_same_length(low[1:], '9' * rest)})")
        first += 1
    if set(high[1:]) != {"9"}:
        options.append(f"{literal(high[0])} ({_same_length('0' * rest, high[1:])})")
        last -= 1
    if first <= last:
        options.append(f"[{first}-{last}] {_digits(rest)}")
    return " | ".join(options)


def _whole(low: int, high: int) -> str | None:
    """The integers low..high, neither negative, without leading zeros."""
    options = []
    for length in range(len(str(low)), len(str(high)) + 1):
        start = max(low, 10 ** (length - 1) if length > 1 else 0)
        stop = min(high, 10**length - 1)
        if start <= stop:
            options.append(_same_length(str(start), str(stop)))
    return " | ".join(options) or None


FRACTION = 6  # decimals generated for a number with bounds
_BIG = {"integer": 10**15 - 1, "number": 10**9 - 1}  # with FRACTION decimals, 15 digits: exact in a double


def _fraction(low: str, low_open: bool, high: str | None, high_open: bool, room: int) -> tuple[str | None, bool]:
    """Decimals t with 0.low <= 0.t <= 0.high (< where open; high None is no bound), trailing zeros of the bounds
    stripped. Returns the grammar for one or more decimals, at most `room`, and whether none at all will do."""
    none = (not low and not low_open) and (high is None or high != "" or not high_open)
    if room == 0:
        return None, none
    if not low and not low_open and high is None:
        return f"[0-9]{{1,{room}}}", none
    options = []
    for digit in "0123456789":
        first_low, first_high = low[:1] or "0", (high[:1] or "0") if high is not None else "9"
        if not first_low <= digit <= first_high:
            continue
        next_low, next_low_open = (low[1:], low_open) if digit == first_low else ("", False)
        next_high, next_high_open = (high[1:], high_open) if high is not None and digit == first_high else (None, False)
        more, enough = _fraction(next_low, next_low_open, next_high, next_high_open, room - 1)
        if more and enough:
            options.append(f"{literal(digit)} ({more})?")
        elif more or enough:
            options.append(literal(digit) + (f" ({more})" if more else ""))
    return " | ".join(options) or None, none


def _positive(low: Decimal, low_open: bool, high: Decimal, high_open: bool, whole_only: bool) -> list[str]:
    """Numbers from low to high, neither negative: alternatives, each an integer part and its decimals."""
    if low > high or (low == high and (low_open or high_open)):
        return []
    first, last = int(low), int(high)
    if whole_only:
        first += 1 if low > first or low_open else 0
        last -= 1 if high == last and high_open else 0
        return [text] if first <= last and (text := _whole(first, last)) else []

    def decimals(n: Decimal) -> str:
        return format(n - int(n), "f").partition(".")[2].rstrip("0")

    options = []

    def add(start: int, stop: int, fraction: tuple[str | None, bool]) -> None:
        whole = _whole(start, stop) if start <= stop else None
        some, none = fraction
        if whole and (some or none):
            options.append(f'({whole})' + (f' ("." ({some}))' + ("?" if none else "") if some else ""))

    if first == last:
        add(first, first, _fraction(decimals(low), low_open, decimals(high), high_open, FRACTION))
    else:
        add(first, first, _fraction(decimals(low), low_open, None, False, FRACTION))
        add(first + 1, last - 1, _fraction("", False, None, False, FRACTION))
        add(last, last, _fraction("", False, decimals(high), high_open, FRACTION))
    return options


def _type_of(value) -> str:
    if isinstance(value, bool):
        return "boolean"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return "integer" if isinstance(value, int) or value.is_integer() else "number"
    return {str: "string", list: "array", dict: "object"}[type(value)]


def _count(schema: dict, key: str, path: str) -> int | None:
    value = schema.get(key)
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SchemaError(f"{path}/{key}", "must be a non-negative integer")
    if value > MAX_COUNT:
        raise SchemaError(f"{path}/{key}", f"this server can only enforce values up to {MAX_COUNT}")
    return value


class Compiler:
    """Compiles schemas into one set of rules, which text() returns. compile() may be called for several schemas;
    their rules do not collide. All of them together may take max_steps of work."""

    def __init__(self, max_steps: int = MAX_STEPS) -> None:
        self._steps_left = max_steps
        self._rules: dict[str, str] = {}  # body -> name
        self._root: object = None
        self._lenient = False
        self._refs: dict[str, str] = {}  # $ref of the current schema -> rule name
        self._ref_rules: dict[str, str] = {}  # rule name -> body
        self._finite: dict[str, bool] = {}
        self._open: list[str] = []  # the $refs being compiled since the last character the grammar consumed
        self._visited: dict[tuple, str] = {}  # (id of a part of the current schema, _open) -> what it compiled to

    def compile(self, schema, lenient: bool = False) -> str:
        """The name of a rule for JSON that matches the schema."""
        self._root, self._lenient, self._refs, self._finite, self._open = schema, lenient, {}, {}, []
        self._visited = {}
        try:
            name = self._visit(schema, "")
            while True:  # least fixpoint: a $ref counts as finite once it is shown to be
                before = dict(self._finite)
                if self._ends(schema):
                    return name
                for ref in list(self._finite):
                    self._finite[ref] = self._ends(self._resolve(ref, ""))
                if self._finite == before:
                    raise SchemaError("", "no finite JSON matches it: it requires itself")
        except RecursionError:
            raise SchemaError("", "is nested too deeply") from None
        except (AttributeError, KeyError, TypeError) as exc:
            raise SchemaError("", "is not a valid JSON Schema") from exc

    def text(self, root: str) -> str:
        """The whole grammar, with `root` as its root rule's body."""
        rules = [f"root ::= {root}", BASE.strip()]
        rules += [f"{name} ::= {body}" for body, name in self._rules.items()]
        rules += [f"{name} ::= {body}" for name, body in self._ref_rules.items()]
        return "\n".join(rules) + "\n"

    def _spend(self, steps: int) -> None:
        self._steps_left -= steps
        if self._steps_left < 0:
            raise TooMuchWork()

    def rule(self, body: str) -> str:
        return self._rules.setdefault(body, f"r{len(self._rules)}")

    def _repeat(self, item: str, low: int, high: int | None) -> str:
        """The rule `item`, low to high times. llama.cpp silently reads a maximum above 2000 as no maximum at all, so
        long repetitions are built from blocks."""
        size = 100
        block = self.rule(f"{item}{{{size}}}") if max(low, high or 0) >= size else ""
        parts = []
        if low >= size:
            parts.append(f"{block}{{{low // size}}}")
        if low % size:
            parts.append(f"{item}{{{low % size}}}")
        if high is None:
            parts.append(f"{item}*")
        elif high > low:
            blocks, rest = divmod(high - low, size)
            last = f"{item}{{0,{rest}}}" if rest else '""'
            fewer = f"{block}{{0,{blocks - 1}}} {item}{{0,{size - 1}}}"
            parts.append(f"({fewer} | {block}{{{blocks}}} {last})" if blocks else last)
        return " ".join(parts) or '""'

    def _resolve(self, ref, path: str):
        if not isinstance(ref, str) or not (ref == "#" or ref.startswith("#/")):
            raise SchemaError(f"{path}/$ref", f"{ref!r} does not point into the schema itself (#/...)")
        self._spend(ref.count("/"))
        node = self._root
        for part in ref.split("/")[1:]:
            part = unquote(part).replace("~1", "/").replace("~0", "~")
            if isinstance(node, dict) and part in node:
                node = node[part]
            elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
                node = node[int(part)]
            else:
                raise SchemaError(f"{path}/$ref", f"{ref!r} points at nothing")
        return node

    def _ends(self, schema) -> bool:
        """Whether some finite JSON matches, given what self._finite says about $refs so far."""
        self._spend(1)
        if not isinstance(schema, dict) or "enum" in schema or "const" in schema:
            return True
        if "$ref" in schema:
            return self._finite.setdefault(schema["$ref"], False)
        for key in ("anyOf", "oneOf", "allOf"):
            if key in schema:
                return any([self._ends(option) for option in schema[key]])
        types = schema.get("type", [])
        if any(t not in ("object", "array") for t in (types if isinstance(types, list) else [types])):
            return True
        properties = schema.get("properties", {})
        needed = [properties[name] for name in schema.get("required", []) if name in properties]
        if (_count(schema, "minItems", "") or 0) > 0 and isinstance(schema.get("items"), dict):
            needed.append(schema["items"])
        needed += schema.get("prefixItems", [])
        return all([self._ends(child) for child in needed])

    # --- one schema: each of these returns a rule name or a single grammar atom ---

    def _visit(self, schema, path: str) -> str:
        """Lenient mode compiles a schema again when a part of it fails. What is inside it is only compiled once, or
        every level of nesting would multiply the work."""
        self._spend(10)
        key = id(schema), *self._open
        if key not in self._visited:
            self._visited[key] = self._loosened(schema, path) if self._lenient else self._checked(schema, path)
        return self._visited[key]

    def _checked(self, schema, path: str) -> str:
        try:
            return self._strict(schema, path)
        except (AttributeError, KeyError, TypeError) as exc:
            raise SchemaError(path, "is not a valid JSON Schema") from exc

    def _loosened(self, schema, path: str) -> str:
        try:
            return self._checked(schema, path)
        except TooMuchWork:
            raise
        except SchemaError:
            pass
        if isinstance(schema, dict):
            kept = {k: v for k, v in schema.items() if k in KNOWN}
            for attempt in (kept, {k: v for k, v in kept.items() if k in ("type", *OBJECT, "items")}):
                try:
                    return self._checked(attempt, path)
                except TooMuchWork:
                    raise
                except SchemaError:
                    pass
            if schema.get("type") in TYPES:
                return schema["type"]
        return "value"

    def _strict(self, schema, path: str) -> str:
        if schema is True or schema == {}:
            return "value"
        if schema is False:
            raise SchemaError(path, "nothing matches it")
        if not isinstance(schema, dict):
            raise SchemaError(path, "must be an object or a boolean")
        unknown = [k for k in schema if k not in KNOWN and k not in ANNOTATIONS and not k.startswith("x-")]
        if unknown:
            raise SchemaError(f"{path}/{unknown[0]}", "this server cannot enforce this keyword")
        used = {k: v for k, v in schema.items() if k in KNOWN}
        for key in COMBINING:
            if key in used:
                allowed = {key, "type"} if key in ("enum", "const") else {key}
                if others := sorted(set(used) - allowed):
                    raise SchemaError(f"{path}/{key}", f"this server cannot enforce it together with {others[0]!r}")
                return getattr(self, "_" + key.lstrip("$").lower())(used, path)

        types = used.get("type")
        if types is None:
            kinds = [kind for kind, keys in (("object", OBJECT), ("array", ARRAY), ("string", STRING), ("number", NUMBER)) if keys & set(used)]
            if len(kinds) > 1:
                raise SchemaError(path, "needs a 'type'")
            types = kinds or [None]
        elif not isinstance(types, list):
            types = [types]
        if not types or any(t is not None and t not in TYPES for t in types):
            raise SchemaError(f"{path}/type", f"must be one of {', '.join(TYPES)}, or a list of them")
        options = [getattr(self, f"_{t}")(used, path) if t else "value" for t in types]
        return self._any(options)

    def _any(self, options: list[str]) -> str:
        options = list(dict.fromkeys(options))
        return options[0] if len(options) == 1 else self.rule(" | ".join(options))

    def _inside(self, schema, path: str) -> str:
        """_visit() for a value the grammar only reaches after consuming a character."""
        outer, self._open = self._open, []
        try:
            return self._visit(schema, path)
        finally:
            self._open = outer

    def _ref(self, schema: dict, path: str) -> str:
        ref = schema["$ref"]
        target = self._resolve(ref, path)
        if ref in self._open:
            raise SchemaError(f"{path}/$ref", f"{ref!r} refers to itself without anything in between")
        if ref not in self._refs:
            name = self._refs[ref] = f"d{len(self._ref_rules)}"
            self._ref_rules[name] = "value"  # reserves the name while the body is compiled
            self._finite[ref] = False
            self._open.append(ref)
            try:
                self._ref_rules[name] = self._visit(target, ref)
            finally:
                self._open.pop()
        return self._refs[ref]

    def _options(self, schema: dict, key: str, path: str) -> list:
        options = schema[key]
        if not isinstance(options, list) or not options:
            raise SchemaError(f"{path}/{key}", "must be a non-empty list")
        self._spend(3 * len(options))
        return options

    def _anyof(self, schema: dict, path: str) -> str:
        return self._any(
            [self._visit(option, f"{path}/anyOf/{i}") for i, option in enumerate(self._options(schema, "anyOf", path))]
        )

    def _oneof(self, schema: dict, path: str) -> str:
        options = self._options(schema, "oneOf", path)
        rules = [self._visit(option, f"{path}/oneOf/{i}") for i, option in enumerate(options)]
        for i, a in enumerate(options):
            for b in options[:i]:
                if not self._disjoint(a, b, path):
                    raise SchemaError(
                        f"{path}/oneOf", "a value could match two of its options; use anyOf, or give each a different const"
                    )
        return self._any(rules)

    def _allof(self, schema: dict, path: str) -> str:
        options = self._options(schema, "allOf", path)
        if len(options) > 1:
            raise SchemaError(f"{path}/allOf", "this server can only enforce allOf with a single schema")
        return self._visit(options[0], f"{path}/allOf/0")

    def _disjoint(self, a, b, path: str) -> bool:
        """Whether it is certain that no value matches both."""

        def plain(schema):
            for _ in range(20):
                if not (isinstance(schema, dict) and "$ref" in schema):
                    break
                schema = self._resolve(schema["$ref"], path)
            return schema if isinstance(schema, dict) else {}

        def values(schema):
            found = schema.get("enum", [schema["const"]] if "const" in schema else None)
            self._spend(len(found) if isinstance(found, list) else 1)
            return found if isinstance(found, list) else None

        def apart(some, others):
            self._spend(len(some) * len(others))
            return not any(x == y for x in some for y in others)

        def types(schema):
            if (known := values(schema)) is not None:
                return {_type_of(value) for value in known}
            declared = schema.get("type", TYPES)
            declared = {declared} if isinstance(declared, str) else set(declared)
            return declared | {"integer"} if "number" in declared else declared

        a, b = plain(a), plain(b)
        if not types(a) & types(b):
            return True
        if (some := values(a)) is not None and (others := values(b)) is not None:
            return apart(some, others)
        if types(a) & types(b) == {"object"}:
            needed = a.get("required", []), b.get("required", [])
            self._spend(sum(map(len, needed)))
            for name in set(needed[0]) & set(needed[1]):
                some, others = (values(plain(s.get("properties", {}).get(name))) for s in (a, b))
                if some is not None and others is not None and apart(some, others):
                    return True
        return False

    def _enum(self, schema: dict, path: str) -> str:
        values = self._options(schema, "enum", path)
        if "type" in schema:
            types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
            types = [*types, "integer"] if "number" in types else types
            values = [value for value in values if _type_of(value) in types]
            if not values:
                raise SchemaError(f"{path}/enum", "none of its values has the schema's type")
        return self._any([json_literal(value, f"{path}/enum") for value in values])

    def _const(self, schema: dict, path: str) -> str:
        return self._enum({**schema, "enum": [schema["const"]]}, path)

    def _boolean(self, schema: dict, path: str) -> str:
        return "boolean"

    def _null(self, schema: dict, path: str) -> str:
        return "null"

    def _integer(self, schema: dict, path: str) -> str:
        return self._bounded(schema, "integer", path)

    def _number(self, schema: dict, path: str) -> str:
        return self._bounded(schema, "number", path)

    def _bounded(self, schema: dict, kind: str, path: str) -> str:
        bounds = {}
        for key in NUMBER & set(schema):
            value = schema[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise SchemaError(f"{path}/{key}", "must be a number")
            bounds[key] = value = Decimal(str(value))
            if abs(value) > _BIG[kind] or (kind == "number" and value != round(value, FRACTION)):
                raise SchemaError(
                    f"{path}/{key}",
                    f"this server can only enforce bounds up to {_BIG[kind]}"
                    + (f" with at most {FRACTION} decimals" if kind == "number" else ""),
                )
        if not bounds:
            return kind
        self._spend(250)
        big = Decimal(_BIG[kind])
        # The tighter of the two forms of each bound; at the same value the open one is tighter.
        low, low_open = max((bounds.get("minimum", -big), False), (bounds.get("exclusiveMinimum", -big), "exclusiveMinimum" in bounds))
        high, not_high_open = min((bounds.get("maximum", big), True), (bounds.get("exclusiveMaximum", big), "exclusiveMaximum" not in bounds))
        high_open = not not_high_open
        options = []
        if high >= 0:
            options += _positive(max(low, Decimal(0)), low_open and low >= 0, high, high_open, kind == "integer")
        if low < 0:
            below = _positive(max(-high, Decimal(0)), high_open if high < 0 else True, -low, low_open, kind == "integer")
            options += [f'"-" ({option})' for option in below]
        if not options:
            raise SchemaError(path, "no number is within its bounds")
        return self.rule(" | ".join(options))

    def _string(self, schema: dict, path: str) -> str:
        low, high = _count(schema, "minLength", path) or 0, _count(schema, "maxLength", path)
        if "format" in schema:
            body = FORMATS.get(schema["format"]) if isinstance(schema["format"], str) else None
            if body is None:
                raise SchemaError(
                    f"{path}/format", f"this server cannot enforce {schema['format']!r}, only {', '.join(FORMATS)}"
                )
            if low or high is not None:
                raise SchemaError(f"{path}/format", "this server cannot enforce it together with a length")
            return self.rule(f'"\\"" ({body}) "\\""')
        if not low and high is None:
            return "string"
        if high is not None and low > high:
            raise SchemaError(path, "minLength is greater than maxLength")
        return self.rule(f'"\\"" {self._repeat("char", low, high)} "\\""')

    def _array(self, schema: dict, path: str) -> str:
        first, items = schema.get("prefixItems", []), schema.get("items", True)
        if isinstance(items, list):  # the older spelling of prefixItems
            first, items = items, schema.get("additionalItems", True)
        elif "additionalItems" in schema:
            raise SchemaError(f"{path}/additionalItems", "only means something when items is a list")
        if not isinstance(first, list):
            raise SchemaError(f"{path}/prefixItems", "must be a list")
        low, high = _count(schema, "minItems", path) or 0, _count(schema, "maxItems", path)
        if items is False:
            high = len(first) if high is None else min(high, len(first))
        if high is not None and low > high:
            raise SchemaError(path, "minItems is greater than the number of items allowed")
        if high == 0:
            return self.rule('"[" ws "]"')
        if not first:
            item = self._inside(items, f"{path}/items")
            more = self.rule(f'"," ws {item}')
            body = f"{item} {self._repeat(more, max(low - 1, 0), None if high is None else high - 1)}"
            return self.rule(f'"[" ws ({body}){"" if low else "?"} ws "]"')
        first = first if high is None else first[:high]
        parts = [self._inside(item, f"{path}/prefixItems/{i}") for i, item in enumerate(first)]
        body = ' "," ws '.join(parts)
        # Items after the listed ones only if the schema describes or needs them.
        low, high = max(low - len(first), 0), None if high is None else high - len(first)
        if items is True or items == {}:
            high = low
        if high != 0:
            more = self.rule(f'"," ws {self._inside(items, f"{path}/items")}')
            body += " " + self._repeat(more, low, high)
        return self.rule(f'"[" ws {body} ws "]"')

    def _object(self, schema: dict, path: str) -> str:
        properties, required = schema.get("properties", {}), schema.get("required", [])
        extra = schema.get("additionalProperties", "properties" not in schema)
        if not isinstance(properties, dict):
            raise SchemaError(f"{path}/properties", "must be an object")
        if not isinstance(required, list) or not all(isinstance(name, str) for name in required):
            raise SchemaError(f"{path}/required", "must be a list of property names")
        properties = dict(properties)
        for name in required:
            if name not in properties:  # then additionalProperties describes it
                properties[name] = schema.get("additionalProperties", True)
        needed = set(required)
        # What may still come at the end: any number of properties that are not listed.
        after_none, after_some = '""', '""'
        if extra is not False:
            value = self._inside(extra, f"{path}/additionalProperties")
            one = self.rule(f'{self._other_name(list(properties))} ":" ws {value}')
            after_some = self.rule(f'("," ws {one})*')
            after_none = self.rule(f"({one} {after_some})?")
        for name in reversed(properties):
            where = f"{path}/properties/{name}"
            if properties[name] is False and name not in needed:
                continue  # it must not be there
            value = self._inside(properties[name], where)
            one = self.rule(f'{json_literal(name, where)} ":" ws {value}')
            if name in needed:
                after_none = self.rule(f"{one} {after_some}")
                after_some = self.rule(f'"," ws {one} {after_some}')
            else:
                after_none = self.rule(f"{one} {after_some} | {after_none}")
                after_some = self.rule(f'("," ws {one})? {after_some}')
        return self.rule(f'"{{" ws {after_none} ws "}}"')

    def _other_name(self, names: list[str]) -> str:
        """A property name that is none of these. Without escapes, so that a listed name cannot come back spelled
        differently."""
        if not names:
            return "string"

        def differs(rests: list[str]) -> str:
            """The rest of a name, when `rests` are what the listed names that start the same way go on with."""
            self._spend(len(rests))
            letters: dict[str, list[str]] = {}
            for rest in filter(None, rests):
                letters.setdefault(rest[0], []).append(rest[1:])
            options = [f"{literal(c)} {differs(more)}" for c, more in letters.items()]
            others = "".join(f"\\U{ord(c):08X}" for c in letters)
            options.append(f'[^"\\\\\\x00-\\x1F\\x7F{others}] plain*')
            return self.rule(" | ".join(options)) + ("" if "" in rests else "?")

        plain = [name for name in names if not any(c in '"\\\x7f' or c < " " for c in name)]
        return self.rule(f'"\\"" {differs(plain or [""])} "\\""') if plain else self.rule('"\\"" plain* "\\""')


# --- values no grammar has checked ---

_CLOCK_TEXT = r"([01]\d|2[0-3]):[0-5]\d"
_BYTE_TEXT = r"(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_TEXTS = {
    "date": r"\d{4}-\d\d-\d\d",
    "time": rf"{_CLOCK_TEXT}:[0-5]\d(\.\d+)?([Zz]|[-+]{_CLOCK_TEXT})",
    "uuid": r"[\da-fA-F]{8}(-[\da-fA-F]{4}){3}-[\da-fA-F]{12}",
    "ipv4": rf"{_BYTE_TEXT}(\.{_BYTE_TEXT}){{3}}",
}


def _has_format(text: str, name: str) -> bool:
    """For the names in FORMATS."""
    if name == "date-time":
        return text[10:11] in ("T", "t") and _has_format(text[:10], "date") and _has_format(text[11:], "time")
    if not re.fullmatch(_TEXTS[name], text, re.ASCII):
        return False
    if name == "date":
        try:
            datetime.date.fromisoformat(text)
        except ValueError:
            return False
    return True


def _same(a, b) -> bool:
    """Equality as JSON has it: 1 is 1.0 and not true."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return a == b


class _Matcher:
    """matches() for one schema. Keywords whose value makes no sense are skipped: with a strict tool they are a 400."""

    def __init__(self, schema) -> None:
        self._compiler = Compiler(MAX_MATCH_STEPS)
        self._compiler._root = schema
        self._spend = self._compiler._spend
        self._known: dict[tuple[int, int], bool] = {}  # (id of a value, id of a schema) -> whether they match

    def fits(self, value, schema) -> bool:
        if not isinstance(schema, dict):
            return schema is not False
        pair = id(value), id(schema)
        if pair not in self._known:
            self._known[pair] = False  # the answer to a $ref that comes back here without going into the value
            self._known[pair] = self._check(value, schema)
        return self._known[pair]

    def _check(self, value, schema: dict) -> bool:
        def options(key: str) -> list:
            found = schema.get(key)
            self._spend(len(found) if isinstance(found, list) else 0)
            return found if isinstance(found, list) else []

        self._spend(10)
        if "$ref" in schema:
            try:
                target = self._compiler._resolve(schema["$ref"], "")
            except TooMuchWork:
                raise
            except SchemaError:
                target = True  # it leads out of the schema
            if not self.fits(value, target):
                return False
        if (allowed := options("enum")) and not any(_same(value, v) for v in allowed):
            return False
        if "const" in schema and not _same(value, schema["const"]):
            return False
        types = schema.get("type")
        types = types if isinstance(types, list) else [types]
        if types and all(isinstance(t, str) and t in TYPES for t in types):
            kind = _type_of(value)
            if kind not in types and not (kind == "integer" and "number" in types):
                return False
        if (any_of := options("anyOf")) and not any(self.fits(value, option) for option in any_of):
            return False
        if (one_of := options("oneOf")) and not any(self.fits(value, option) for option in one_of):
            if self._exclusive(one_of):
                return False
        if len(all_of := options("allOf")) == 1 and not self.fits(value, all_of[0]):
            return False
        if isinstance(value, str):
            known = isinstance(name := schema.get("format"), str) and name in FORMATS
            return self._within(len(value), schema, "minLength", "maxLength") and (not known or _has_format(value, name))
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return self._within(value, schema, "minimum", "maximum") and self._between(value, schema)
        if isinstance(value, list):
            return self._within(len(value), schema, "minItems", "maxItems") and self._items(value, schema)
        return self._properties(value, schema) if isinstance(value, dict) else True

    def _exclusive(self, options: list) -> bool:
        """Whether no value matches two of a oneOf's options. If one could, the oneOf is not enforced."""
        try:
            return all(self._compiler._disjoint(a, b, "") for i, a in enumerate(options) for b in options[:i])
        except TooMuchWork:
            raise
        except (SchemaError, AttributeError, KeyError, TypeError):
            return False

    @staticmethod
    def _limit(schema: dict, key: str) -> float | None:
        limit = schema.get(key)
        return limit if isinstance(limit, (int, float)) and not isinstance(limit, bool) else None

    def _within(self, n: float, schema: dict, least: str, most: str) -> bool:
        low, high = self._limit(schema, least), self._limit(schema, most)
        return (low is None or n >= low) and (high is None or n <= high)

    def _between(self, n: float, schema: dict) -> bool:
        low, high = self._limit(schema, "exclusiveMinimum"), self._limit(schema, "exclusiveMaximum")
        return (low is None or n > low) and (high is None or n < high)

    def _items(self, value: list, schema: dict) -> bool:
        first, rest = schema.get("prefixItems"), schema.get("items", True)
        if isinstance(rest, list):  # the older spelling of prefixItems
            first, rest = rest, schema.get("additionalItems", True)
        first = first if isinstance(first, list) else []
        return all(map(self.fits, value, first)) and all(self.fits(item, rest) for item in value[len(first) :])

    def _properties(self, value: dict, schema: dict) -> bool:
        listed, required = schema.get("properties"), schema.get("required")
        listed = listed if isinstance(listed, dict) else {}
        if isinstance(required, list) and any(isinstance(name, str) and name not in value for name in required):
            return False
        # patternProperties cannot be enforced, and which properties are additional depends on it.
        other = True if "patternProperties" in schema else schema.get("additionalProperties", True)
        return all(self.fits(item, listed.get(name, other)) for name, item in value.items())


def matches(value, schema) -> bool:
    """Whether the JSON value matches the schema, as far as docs/client-guide.md promises it: a keyword this server
    cannot enforce is passed over, and so is an allOf of several schemas and a oneOf whose options overlap. Raises
    TooMuchWork if finding out takes more than MAX_MATCH_STEPS."""
    return _Matcher(schema).fits(value, schema)


def compile_schema(schema) -> str:
    """The grammar for JSON that matches the schema. Raises SchemaError if the schema cannot be enforced."""
    compiler = Compiler()
    return compiler.text(compiler.compile(schema))
