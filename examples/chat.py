"""Terminal chat REPL for slm-server, with client-side auto-compaction.

    python examples/chat.py [--url http://127.0.0.1:8000/v1] [--debug] [--no-stream]

The server is stateless: every request carries the whole conversation, and the
history lives only in this process. Compaction is therefore a client feature
by design, never a server one. When the history grows past a budget, the
client asks the same server, with an ordinary completion request, to summarize
the older turns, then replaces them with one system message holding that
summary. It is lossy on purpose: context cost traded against fidelity.
"""

import argparse
import json
import readline  # noqa: F401  (imported for its side effect: line editing in input())
import sys

import httpx
import openai

TOKEN_BUDGET = 1500
MAX_USER_TURNS = 8
KEEP_EXCHANGES = 2  # most recent user+assistant pairs kept verbatim
SUMMARY_MAX_TOKENS = 150
# The summary is written as facts about "the user" and handed to the model as
# what that user told it earlier. A plain third-person narrative of the
# conversation kept the facts, but Phi-4-mini did not connect them to the person
# it was talking to and met "what's my name?" with a privacy refusal.
SUMMARY_HEADER = (
    "You are continuing an earlier conversation with this user. "
    "What they told you earlier:\n"
)
SUMMARIZE_INSTRUCTION = (
    "Write notes on the conversation transcript you are given, in exactly this format:\n\n"
    "Facts about the user:\n"
    "- <one bullet per lasting fact the user stated about themselves, as a short sentence "
    'starting with "The user">\n'
    "Conversation so far: <one sentence naming the topics discussed and any decisions>\n\n"
    "Facts are things like the user's name, numbers, preferences, and decisions. Questions "
    "the user asked are not facts; they belong in the one-sentence conversation line. "
    'Refer to the user only as "the user", never as "you". If the transcript begins with '
    "earlier notes, carry their facts forward. Stay under 100 words. Reply with the notes only."
)
HELP = """\
/compact   summarize older turns now
/history   show the messages array that would be sent
/help      show this help
/quit      exit (Ctrl-D also works)
Ctrl-C     stop the reply in progress"""

# A stream that dies part-way raises httpx errors that openai does not wrap.
REQUEST_ERRORS = (openai.APIError, httpx.HTTPError)


def estimate_tokens(messages: list[dict]) -> int:
    return sum(len(m["content"]) for m in messages) // 4


def user_turns(messages: list[dict]) -> int:
    return sum(m["role"] == "user" for m in messages)


def over_budget(messages: list[dict]) -> bool:
    return estimate_tokens(messages) > TOKEN_BUDGET or user_turns(messages) > MAX_USER_TURNS


def describe(err: Exception, url: str) -> str:
    if isinstance(err, openai.APIStatusError):
        detail = err.body.get("message") if isinstance(err.body, dict) else None
        return f"server returned HTTP {err.status_code}" + (f": {detail}" if detail else "")
    if isinstance(err, openai.APITimeoutError):
        return f"request to {url} timed out"
    if isinstance(err, openai.APIConnectionError):
        return f"cannot reach the server at {url}. Is it running? (python -m server)"
    if isinstance(err, httpx.TransportError):
        return f"the connection to the server at {url} dropped mid-response"
    return str(err)


class Chat:
    def __init__(self, client: openai.OpenAI, model: str, stream: bool, debug: bool) -> None:
        self.client = client
        self.model = model
        self.stream = stream
        self.debug = debug
        # Either [user, assistant]* or one system summary followed by that.
        # A turn that fails or is interrupted is dropped, so this always holds.
        self.history: list[dict] = []

    def complete(self, messages: list[dict], show: bool = False, **params) -> str:
        """One completion. With show, the text is printed as it arrives."""
        parts = []
        try:
            if not self.stream:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages, **params
                )
                parts.append(resp.choices[0].message.content or "")
                if show:
                    print(parts[0], end="", flush=True)
            else:
                # Streaming is the default because the server only cancels a
                # generation when a streaming client disconnects. Leaving this
                # with-block closes the connection, so Ctrl-C frees the engine
                # instead of leaving it generating for nobody.
                with self.client.chat.completions.create(
                    model=self.model, messages=messages, stream=True, **params
                ) as chunks:
                    for chunk in chunks:
                        piece = chunk.choices[0].delta.content if chunk.choices else None
                        if piece:
                            parts.append(piece)
                            if show:
                                print(piece, end="", flush=True)
        finally:
            if show and any(parts):
                print()
        return "".join(parts)

    def send(self, text: str) -> None:
        self.history.append({"role": "user", "content": text})
        try:
            reply = self.complete(self.history, show=True)
        except BaseException:
            self.history.pop()
            raise
        self.history.append({"role": "assistant", "content": reply})

    def compact(self) -> bool:
        """Fold everything but the last KEEP_EXCHANGES exchanges into one
        system summary. Returns False when there is nothing older to fold."""
        keep = 2 * KEEP_EXCHANGES
        old, recent = self.history[:-keep], self.history[-keep:]
        if not any(m["role"] == "user" for m in old):
            return False
        before = estimate_tokens(self.history)
        if self.debug:
            self.dump("messages before compaction")
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in old)
        summary = self.complete(
            [
                {"role": "system", "content": SUMMARIZE_INSTRUCTION},
                {"role": "user", "content": transcript},
            ],
            max_tokens=SUMMARY_MAX_TOKENS,
            temperature=0.2,
        ).strip()
        if not summary:
            raise RuntimeError("the server returned an empty summary")
        self.history = [{"role": "system", "content": SUMMARY_HEADER + summary}, *recent]
        print(f"[compacted: ~{before} -> ~{estimate_tokens(self.history)} tokens]")
        if self.debug:
            self.dump("messages after compaction")
        return True

    def dump(self, label: str) -> None:
        print(f"[debug] {label}:")
        print(json.dumps(self.history, indent=2, ensure_ascii=False))

    def show_history(self) -> None:
        for m in self.history:
            print(f"{m['role']}: {m['content']}")
        print(
            f"[{len(self.history)} messages, {user_turns(self.history)} user turns, "
            f"~{estimate_tokens(self.history)} tokens]"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat REPL for slm-server; history is client-side.")
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1", help="server base URL")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="print the messages array before and after each compaction",
    )
    parser.add_argument(
        "--no-stream", action="store_true", help="wait for whole replies instead of streaming them"
    )
    args = parser.parse_args()

    # No retries: a retried request would queue behind its abandoned first
    # attempt, and an unreachable server should be reported at once.
    client = openai.OpenAI(base_url=args.url, api_key="unused", max_retries=0)
    try:
        model = client.models.list().data[0].id
    except REQUEST_ERRORS as err:
        print(f"error: {describe(err, args.url)}", file=sys.stderr)
        return 1
    chat = Chat(client, model, stream=not args.no_stream, debug=args.debug)
    print(f"connected to {args.url} (model: {model}). /help for commands.")

    def run_compaction(manual: bool) -> None:
        try:
            if not chat.compact() and manual:
                print(f"[nothing to compact: only the last {KEEP_EXCHANGES} exchanges are held]")
        except KeyboardInterrupt:
            print("\n[compaction interrupted: history unchanged]")
        except (*REQUEST_ERRORS, RuntimeError) as err:
            print(f"[compaction failed, history unchanged: {describe(err, args.url)}]")

    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print("\n(/quit or Ctrl-D to exit)")
            continue
        if not line:
            continue
        if line.startswith("/"):
            if line == "/quit":
                return 0
            if line == "/help":
                print(HELP)
            elif line == "/history":
                chat.show_history()
            elif line == "/compact":
                run_compaction(manual=True)
            else:
                print(f"unknown command {line} (/help lists them)")
            continue
        try:
            chat.send(line)
        except KeyboardInterrupt:
            print("\n[interrupted: turn discarded]")
            continue
        except REQUEST_ERRORS as err:
            print(f"error: {describe(err, args.url)}")
            continue
        if over_budget(chat.history):
            run_compaction(manual=False)


if __name__ == "__main__":
    sys.exit(main())
