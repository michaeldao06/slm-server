"""Recall test for chat.py's compaction. Run it with the real-model server up:

    python examples/compaction/recall.py <label> [--runs 3] [--rounds 1]
                                         [--chat examples/chat.py]
                                         [--url http://127.0.0.1:8000/v1]

It plants a name and a lucky number in turn 1, asks eight short filler
questions so that compaction fires (after turn 9), then asks for both. It
drives the chat module's real main() loop through stdin and records every
completion call. Each run appends one JSON line, tagged with <label>, to
results.jsonl next to this file; RESULTS.md is written from those lines.

--rounds 2 repeats the fillers, which forces a second compaction. --chat
points at another copy of the client, which is how the variants in RESULTS.md
were compared.
"""

import argparse
import contextlib
import importlib.util
import io
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.jsonl"

PLANT = "Hi! My name is Michael and my lucky number is 47."
FILLERS = [
    "What's the capital of Australia?",
    "Give me a synonym for 'happy'.",
    "How many legs does a spider have?",
    "What colour do you get when you mix blue and yellow?",
    "Name one planet with rings.",
    "What's the boiling point of water in Celsius?",
    "Which ocean is the largest?",
    "What's the opposite of 'ancient'?",
]
QUESTION = "What's my name and lucky number?"


def load_chat(path: Path, calls: list[dict]):
    """Import the client from `path` with Chat.complete wrapped so that every
    request and reply lands in `calls`."""
    spec = importlib.util.spec_from_file_location("chat_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = module.Chat.complete

    def recording(self, messages, show=False, **params):
        sent = [dict(m) for m in messages]
        reply = original(self, messages, show=show, **params)
        calls.append({"messages": sent, "params": params, "reply": reply})
        return reply

    module.Chat.complete = recording
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description="Compaction recall test for examples/chat.py.")
    parser.add_argument("label", help="tag for these runs in results.jsonl")
    parser.add_argument("--runs", type=int, default=3, help="sessions to run; replies are sampled")
    parser.add_argument("--rounds", type=int, default=1, help="passes over the filler questions")
    parser.add_argument("--chat", type=Path, default=HERE.parent / "chat.py", help="client to test")
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1", help="server base URL")
    args = parser.parse_args()

    calls: list[dict] = []
    chat = load_chat(args.chat, calls)
    lines = [PLANT, *(FILLERS * args.rounds), QUESTION, "/quit"]
    argv, stdin = sys.argv, sys.stdin
    for run in range(1, args.runs + 1):
        calls.clear()
        sys.argv = ["chat.py", "--url", args.url]
        sys.stdin = io.StringIO("\n".join(lines) + "\n")
        screen = io.StringIO()
        started = time.monotonic()
        try:
            with contextlib.redirect_stdout(screen):
                code = chat.main()
        finally:
            sys.argv, sys.stdin = argv, stdin
        if code != 0 or len(calls) < len(lines) - 1:
            print(f"[{args.label} run {run}] session failed (exit {code}): {screen.getvalue()[-300:]}")
            return 1

        # The summarization request is the only one the client caps.
        summaries = [c for c in calls if "max_tokens" in c["params"]]
        answer = calls[-1]["reply"]
        record = {
            "label": args.label,
            "run": run,
            "recalled_name": "michael" in answer.lower(),
            "recalled_number": "47" in answer,
            "compactions": len(summaries),
            "summary_has_name_number": [
                ("michael" in s["reply"].lower(), "47" in s["reply"]) for s in summaries
            ],
            "question_messages": calls[-1]["messages"],
            "answer": answer,
            "summaries": [s["reply"] for s in summaries],
            "summary_requests": [s["messages"] for s in summaries],
            "seconds": round(time.monotonic() - started, 1),
            "stdout_tail": screen.getvalue()[-300:],
            "exit": code,
        }
        with RESULTS.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(
            f"[{args.label} run {run}] recalled name={record['recalled_name']} "
            f"number={record['recalled_number']} | compactions={len(summaries)} "
            f"summary kept (name, number)={record['summary_has_name_number']} | "
            f"{record['seconds']}s"
        )
        print(f"  answer: {answer!r}")
        for s in summaries:
            print(f"  summary: {s['reply']!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
