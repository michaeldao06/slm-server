"""How often does the served model pick the right tool, with the right arguments?

    python -m bench.tool_check --out <name>              # against http://127.0.0.1:8000
    python -m bench.tool_check --temperature 1 --runs 3

Thirty prompts, each offering several tools with tool_choice "auto": 18 that
need one call, 5 that need several, and 7 that need none. A reply passes
"tool" if it calls exactly the expected functions, each the expected number of
times, and "arguments" if every call also has the expected arguments. This
measures quality, not speed: nothing here is timed.

The prompts and what counts as right were written before the first run on
Phi-4-mini. They are fixed: a change to them starts a new series.
"""

import argparse
import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import openai

RESULTS = Path(__file__).parent / "results"


def _tool(name: str, description: str, required: list[str], /, **properties) -> dict:
    parameters = {"type": "object", "properties": properties, "required": required}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


def _s(description: str, /, **more) -> dict:
    return {"type": "string", "description": description, **more}


TOOLS = {
    tool["function"]["name"]: tool
    for tool in [
        _tool(
            "get_weather",
            "Get the current weather in a city.",
            ["city"],
            city=_s("City name, e.g. Paris"),
            unit=_s("Temperature unit", enum=["celsius", "fahrenheit"]),
        ),
        _tool(
            "send_email",
            "Send an email to one recipient.",
            ["to", "subject", "body"],
            to=_s("Email address"),
            subject=_s("Subject line"),
            body=_s("Text of the email"),
        ),
        _tool(
            "create_event",
            "Add an event to the user's calendar.",
            ["title", "date", "start_time"],
            title=_s("Title of the event"),
            date=_s("Date as YYYY-MM-DD"),
            start_time=_s("Start time as HH:MM, 24-hour clock"),
            duration_minutes={"type": "integer", "description": "Length in minutes"},
            attendees={"type": "array", "items": {"type": "string"}, "description": "Email addresses"},
        ),
        _tool(
            "convert_currency",
            "Convert an amount of money from one currency to another at today's rate.",
            ["amount", "from_currency", "to_currency"],
            amount={"type": "number"},
            from_currency=_s("ISO 4217 code, e.g. USD"),
            to_currency=_s("ISO 4217 code, e.g. EUR"),
        ),
        _tool("search_web", "Search the web for recent information.", ["query"], query=_s("Search query")),
        _tool(
            "set_timer",
            "Start a countdown timer.",
            ["seconds"],
            seconds={"type": "integer", "description": "Length of the timer in seconds"},
            label=_s("Name of the timer"),
        ),
        _tool(
            "set_light",
            "Switch a light on or off, or dim it.",
            ["room", "on"],
            room=_s("Room the light is in", enum=["kitchen", "bedroom", "living_room", "office"]),
            on={"type": "boolean"},
            brightness={"type": "integer", "minimum": 1, "maximum": 100, "description": "Percent"},
        ),
        _tool(
            "find_flights",
            "Find flights between two airports.",
            ["origin", "destination", "date"],
            origin=_s("IATA code of the departure airport"),
            destination=_s("IATA code of the arrival airport"),
            date=_s("Date as YYYY-MM-DD"),
            max_stops={"type": "integer", "description": "Most stops allowed; 0 for direct flights only"},
        ),
        _tool("get_stock_price", "Get the latest price of a stock.", ["ticker"], ticker=_s("Ticker symbol, e.g. MSFT")),
        _tool(
            "create_ticket",
            "Open a ticket in the bug tracker.",
            ["title", "priority"],
            title=_s("Short summary of the problem"),
            priority=_s("How urgent it is", enum=["low", "medium", "high"]),
            labels={"type": "array", "items": {"type": "string"}},
        ),
        _tool(
            "add_contact",
            "Save a person to the address book.",
            ["name"],
            name=_s("Full name"),
            address={
                "type": "object",
                "properties": {"street": _s("Street and number"), "city": _s("City"), "zip": _s("Postal code")},
                "required": ["street", "city"],
            },
            phone=_s("Phone number"),
        ),
        _tool("list_files", "List the files in a folder.", ["path"], path=_s("Path of the folder")),
        _tool("delete_file", "Delete one file for good.", ["path"], path=_s("Path of the file")),
        _tool("get_current_time", "Get the current date and time.", []),
    ]
}


# --- what counts as the right value of an argument ---


def norm(value):
    return re.sub(r"[\s.!?]+$", "", re.sub(r"\s+", " ", value)).strip().lower() if isinstance(value, str) else value


def same(got, want) -> bool:
    if callable(want):
        return bool(want(got))
    if isinstance(want, list):
        return isinstance(got, list) and len(got) == len(want) and all(same(g, w) for g, w in zip(got, want))
    if isinstance(want, bool) or isinstance(got, bool):
        return got is want
    return norm(got) == norm(want)


def one_of(*values) -> Callable:
    return lambda got: any(same(got, value) for value in values)


def says(*words: str) -> Callable:
    """Free text that has to contain these words."""
    return lambda got: isinstance(got, str) and all(word.lower() in got.lower() for word in words)


ANY = lambda got: True  # noqa: E731


@dataclass(frozen=True)
class Call:
    name: str
    args: dict = field(default_factory=dict)  # these, and no others ...
    may: dict = field(default_factory=dict)  # ... except these, which are right if absent or as given

    def matches(self, name: str, args: dict) -> bool:
        return (
            name == self.name
            and set(self.args) <= set(args) <= set(self.args) | set(self.may)
            and all(same(value, self.args.get(key, self.may.get(key))) for key, value in args.items())
        )


@dataclass(frozen=True)
class Case:
    id: str
    tools: str
    ask: str | list[dict]
    expect: list[Call]

    @property
    def kind(self) -> str:
        return ("none", "one")[len(self.expect)] if len(self.expect) < 2 else "several"


UNIT = {"unit": ANY}  # the prompt does not say, and either unit answers it
FILES = "list_files delete_file search_web get_current_time"
HOME = "set_light set_timer get_weather get_current_time"
WORK = "send_email create_event create_ticket search_web get_current_time"
TRAVEL = "find_flights get_weather convert_currency create_event"
MONEY = "get_stock_price convert_currency search_web"

CASES = [
    # one call
    Case("weather", TRAVEL, "What's the weather like in Lisbon right now?", [Call("get_weather", {"city": says("lisbon")}, UNIT)]),
    Case(
        "weather-unit",
        HOME,
        "How warm is it in Chicago? Give me Fahrenheit please.",
        [Call("get_weather", {"city": says("chicago"), "unit": "fahrenheit"})],
    ),
    Case(
        "umbrella",
        HOME,
        "Do I need an umbrella in Seattle at the moment?",
        [Call("get_weather", {"city": says("seattle")}, UNIT)],
    ),
    Case(
        "email",
        WORK,
        "Send an email to dana@example.com with the subject 'Lunch' and tell her I'm running ten minutes late.",
        [Call("send_email", {"to": "dana@example.com", "subject": "Lunch", "body": says("late")})],
    ),
    Case(
        "event",
        WORK,
        "Put a dentist appointment in my calendar for 14 January 2027 at 3:30 in the afternoon.",
        [Call("create_event", {"title": says("dentist"), "date": "2027-01-14", "start_time": "15:30"})],
    ),
    Case(
        "event-attendees",
        WORK,
        "Schedule 'Budget review' on 2027-02-03 at 09:00 for 45 minutes with amy@example.com and raj@example.com.",
        [
            Call(
                "create_event",
                {
                    "title": "Budget review",
                    "date": "2027-02-03",
                    "start_time": "09:00",
                    "duration_minutes": 45,
                    "attendees": ["amy@example.com", "raj@example.com"],
                },
            )
        ],
    ),
    Case(
        "currency",
        MONEY,
        "How much is 250 US dollars in Japanese yen?",
        [Call("convert_currency", {"amount": 250, "from_currency": "USD", "to_currency": "JPY"})],
    ),
    Case(
        "currency-decimal",
        TRAVEL,
        "My hotel costs 89.50 euros a night. What is that in British pounds?",
        [Call("convert_currency", {"amount": 89.5, "from_currency": "EUR", "to_currency": "GBP"})],
    ),
    Case("stock", MONEY, "What is Apple's stock trading at?", [Call("get_stock_price", {"ticker": "AAPL"})]),
    Case(
        "news",
        MONEY,
        "Look up online who won last night's hockey game between Boston and Montreal.",
        [Call("search_web", {"query": says("boston", "montreal")})],
    ),
    Case("timer", HOME, "Set a timer for 12 minutes.", [Call("set_timer", {"seconds": 720})]),
    Case(
        "timer-label",
        HOME,
        "Start a 90 second timer called eggs.",
        [Call("set_timer", {"seconds": 90, "label": "eggs"})],
    ),
    Case("light-off", HOME, "Turn off the lights in the living room.", [Call("set_light", {"room": "living_room", "on": False})]),
    Case(
        "light-dim",
        HOME,
        "Dim the bedroom light to 20 percent.",
        [Call("set_light", {"room": "bedroom", "on": True, "brightness": 20})],
    ),
    Case(
        "flight-direct",
        TRAVEL,
        "Find me a direct flight from San Francisco (SFO) to New York (JFK) on March 5, 2027.",
        [Call("find_flights", {"origin": "SFO", "destination": "JFK", "date": "2027-03-05", "max_stops": 0})],
    ),
    Case(
        "ticket",
        WORK,
        "Open a high priority ticket: the login page crashes on Safari. Label it 'frontend'.",
        [Call("create_ticket", {"title": says("login", "safari"), "priority": "high", "labels": ["frontend"]})],
    ),
    Case(
        "contact-nested",
        "add_contact send_email search_web",
        "Save Maria Lopez to my contacts. She lives at 12 Elm Street, Austin, 78701.",
        [
            Call(
                "add_contact",
                {
                    "name": "Maria Lopez",
                    "address": lambda a: isinstance(a, dict)
                    and same(a.get("street"), "12 Elm Street")
                    and says("austin")(a.get("city"))
                    and same(str(a.get("zip")), "78701"),
                },
            )
        ],
    ),
    Case("no-arguments", FILES, "What time is it?", [Call("get_current_time")]),
    # several calls
    Case(
        "two-cities",
        TRAVEL,
        "Compare the weather in Oslo and Madrid for me.",
        [Call("get_weather", {"city": says("oslo")}, UNIT), Call("get_weather", {"city": says("madrid")}, UNIT)],
    ),
    Case(
        "three-stocks",
        MONEY,
        "Get me the current prices of MSFT, NVDA and TSLA.",
        [Call("get_stock_price", {"ticker": ticker}) for ticker in ("MSFT", "NVDA", "TSLA")],
    ),
    Case(
        "light-and-timer",
        HOME,
        "Switch on the kitchen light and start a timer for 5 minutes.",
        [Call("set_light", {"room": "kitchen", "on": True}), Call("set_timer", {"seconds": 300})],
    ),
    Case(
        "weather-and-money",
        TRAVEL,
        "I'm off to Zurich: what's the weather there, and how many Swiss francs do I get for 500 euros?",
        [
            Call("get_weather", {"city": says("z", "rich")}, UNIT),
            Call("convert_currency", {"amount": 500, "from_currency": "EUR", "to_currency": "CHF"}),
        ],
    ),
    Case(
        "two-lights",
        HOME,
        "Turn off the lights in the office and in the kitchen.",
        [Call("set_light", {"room": "office", "on": False}), Call("set_light", {"room": "kitchen", "on": False})],
    ),
    # no call
    Case("fact", TRAVEL, "What is the capital of Australia?", []),
    Case("sum", HOME, "What is 17 plus 25?", []),
    Case("thanks", WORK, "Thanks, that was all I needed!", []),
    Case("write", MONEY, "Write a two-line poem about autumn.", []),
    Case(
        "translate",
        FILES,
        "How do you say 'good morning' in Spanish?",
        [],
    ),
    # after a result: the answer is in it, and a second call would be wrong ...
    Case(
        "use-result",
        TRAVEL,
        [
            {"role": "user", "content": "What's the weather in Rome?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Rome", "unit": "celsius"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temperature": 11, "sky": "sunny"}'},
        ],
        [],
    ),
    Case("explain", FILES, "Explain in one sentence what a file system is.", []),
]
assert len(CASES) == 30 and len({case.id for case in CASES}) == 30


def score(case: Case, calls: list[tuple[str, dict]]) -> tuple[bool, bool]:
    """(right tools, right tools with right arguments). The order of the calls does not matter."""
    if sorted(name for name, _ in calls) != sorted(call.name for call in case.expect):
        return False, False
    left = list(case.expect)
    for name, args in calls:
        hit = next((call for call in left if call.matches(name, args)), None)
        if hit is None:
            return True, False
        left.remove(hit)
    return True, True


def run(client: openai.OpenAI, model: str, case: Case, temperature: float, seed: int) -> dict:
    messages = [{"role": "user", "content": case.ask}] if isinstance(case.ask, str) else case.ask
    choice = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=[TOOLS[name] for name in case.tools.split()],
        temperature=temperature,
        seed=seed,
        max_tokens=400,
    ).choices[0]
    calls = [(c.function.name, json.loads(c.function.arguments)) for c in choice.message.tool_calls or []]
    tool, arguments = score(case, calls)
    return {
        "case": case.id,
        "kind": case.kind,
        "seed": seed,
        "tool": tool,
        "arguments": arguments,
        "calls": calls,
        "content": choice.message.content,
        "finish_reason": choice.finish_reason,
    }


def summary(records: list[dict]) -> str:
    lines = ["| prompts | right tool | right tool and arguments |", "|---|---:|---:|"]
    for title, kind in (("one call", "one"), ("several calls", "several"), ("no call", "none"), ("**all**", None)):
        rows = [r for r in records if kind in (None, r["kind"])]
        if rows:
            shares = [f"{sum(r[key] for r in rows)}/{len(rows)}" for key in ("tool", "arguments")]
            lines.append(f"| {title} | {shares[0]} | {shares[1]} |")
    return "\n".join(lines)


def report(records: list[dict], settings: dict) -> str:
    lines = ["# Tool calls: " + settings["model"], "", ", ".join(f"{k} {v}" for k, v in settings.items()), "", summary(records)]
    wrong = [r for r in records if not r["arguments"]]
    lines += ["", f"## Wrong ({len(wrong)})", ""]
    for r in wrong:
        got = ", ".join(f"{name}({json.dumps(args, ensure_ascii=False)})" for name, args in r["calls"]) or "no call"
        text = f"; said {r['content'][:160]!r}" if r["content"] else ""
        lines.append(f"- {r['case']} (seed {r['seed']}): {got}{text}; {r['finish_reason']}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--runs", type=int, default=1, help="passes over the prompts, with seeds 1, 2, ...")
    parser.add_argument("--out", help="write bench/results/<out>.md and .json")
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    paths = [RESULTS / f"{args.out}{suffix}" for suffix in (".json", ".md")] if args.out else []
    if any(path.exists() for path in paths):
        sys.exit(f"bench/results/{args.out} exists; results are never overwritten")

    with openai.OpenAI(base_url=args.url, api_key="unused", max_retries=0, timeout=300) as client:
        model = client.models.list().data[0].id
        records = []
        for seed in range(1, args.runs + 1):
            for case in CASES:
                records.append(run(client, model, case, args.temperature, seed))
                r = records[-1]
                print(f"{'ok  ' if r['arguments'] else 'args' if r['tool'] else 'TOOL'} {case.id}", flush=True)
    settings = {"model": model, "temperature": args.temperature, "runs": args.runs}
    if args.note:
        settings["note"] = args.note
    if paths:
        paths[0].write_text(json.dumps({"settings": settings, "records": records}, indent=1, ensure_ascii=False) + "\n")
        paths[1].write_text(report(records, settings))
    print("\n" + summary(records))


if __name__ == "__main__":
    main()
