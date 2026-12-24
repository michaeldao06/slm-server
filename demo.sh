#!/usr/bin/env bash
# Starts the server, opens the live dashboard and keeps a load running against it.
#
#   ./demo.sh               several requests at once (continuous batching)
#   ./demo.sh sequential    one request at a time
#
# While it runs, press s to switch between the two, q or Ctrl-C to stop.
#
# SLM_ENGINE=mock runs without a model. Also read: SLM_PORT (8000), the server's
# other SLM_* settings, DEMO_CLIENTS (12), DEMO_NO_OPEN=1, PYTHON.
set -euo pipefail
cd "$(dirname "$0")"

mode=${1:-continuous}
case $mode in
  sequential | continuous) ;;
  *) echo "usage: $0 [sequential|continuous]" >&2; exit 2 ;;
esac

if [ -z "${PYTHON:-}" ]; then
  PYTHON=python3
  [ -x .venv/bin/python ] && PYTHON=.venv/bin/python
fi
host=${SLM_HOST:-127.0.0.1}
export SLM_PORT=${SLM_PORT:-8000}
url=http://$host:$SLM_PORT
clients=${DEMO_CLIENTS:-12}

# Otherwise the load could land on a server that is not ours, a benchmark's for one.
if "$PYTHON" -c 'import socket, sys; socket.create_connection((sys.argv[1], int(sys.argv[2])), 1)' \
  "$host" "$SLM_PORT" 2>/dev/null; then
  echo "something is already listening on port $SLM_PORT: stop it, or set SLM_PORT" >&2
  exit 1
fi

log=$(mktemp "${TMPDIR:-/tmp}/slm-demo.XXXXXX")
server=""
load=""

end() {
  [ -n "$1" ] || return 0
  kill "$1" 2>/dev/null || true
  for _ in $(seq 100); do
    kill -0 "$1" 2>/dev/null || break
    sleep 0.1
  done
  kill -9 "$1" 2>/dev/null || true
  wait "$1" 2>/dev/null || true
}

stop() {
  end "$load"
  load=""
  end "$server"
  server=""
}

tty=""  # the terminal's settings, to put back on the way out
[ -t 0 ] && tty=$(stty -g)

cleanup() {
  trap "" INT TERM HUP
  stop
  [ -z "$tty" ] || stty "$tty" 2>/dev/null || true
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

start() {
  echo "starting the server: $mode (log: $log)"
  SLM_SCHEDULER=$mode "$PYTHON" -m server >>"$log" 2>&1 &
  server=$!
  until curl -sf -o /dev/null -m 2 "$url/healthz"; do
    if ! kill -0 "$server" 2>/dev/null; then
      tail -n 20 "$log" >&2
      echo "the server did not start (SLM_ENGINE=mock runs without a model)" >&2
      exit 1
    fi
    sleep 0.2
  done
  "$PYTHON" - "$url" "$clients" <<'PY' &
import asyncio, itertools, sys, time

import httpx

url, clients = sys.argv[1], int(sys.argv[2])
# Every request opens the same way, so a prefix cache has something to reuse.
SYSTEM = (
    "You are a patient guide showing a curious visitor around a science museum. Answer in plain words, "
    "without jargon, and give an everyday example. If you are not sure of something, say so. Keep the "
    "tone friendly, and do not repeat the question back to the visitor before you answer it."
)
TOPICS = (
    "how a bridge holds its weight", "why the sky is blue", "how bread rises", "what makes a rainbow",
    "how a fridge stays cold", "why ships float", "how vaccines work", "what causes tides",
)


async def client(http, numbers):
    for n in numbers:
        body = {
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Question {n}: tell me {TOPICS[n % len(TOPICS)]}."},
            ],
            "max_tokens": (16, 48, 128)[n % 3],
        }
        sent = time.monotonic()
        try:
            (await http.post("/v1/chat/completions", json=body)).raise_for_status()
        except httpx.HTTPError as exc:
            print(f"request {n} failed: {exc!r}", flush=True)
            await asyncio.sleep(1)
        else:
            print(f"request {n:4d} answered in {time.monotonic() - sent:5.1f} s", flush=True)


async def main():
    numbers = itertools.count(1)
    async with httpx.AsyncClient(base_url=url, timeout=None) as http:
        await asyncio.gather(*(client(http, numbers) for _ in range(clients)))


asyncio.run(main())
PY
  load=$!
}

start
echo "dashboard: $url/dashboard"
if [ -z "${DEMO_NO_OPEN:-}" ]; then
  opener=open
  command -v xdg-open >/dev/null && opener=xdg-open
  "$opener" "$url/dashboard" || echo "could not open a browser; open the address above"
fi
if [ -n "$tty" ]; then
  # A read of the terminal now gives up after a second without a key.
  stty -echo -icanon min 0 time 10
  echo "press s to switch between sequential and continuous, q to stop"
fi

while true; do
  if ! kill -0 "$server" 2>/dev/null || ! kill -0 "$load" 2>/dev/null; then
    tail -n 20 "$log" >&2
    echo "the server or the load stopped on its own" >&2
    exit 1
  fi
  if [ -z "$tty" ]; then
    sleep 1
    continue
  fi
  # Not read -t: in bash 3.2, the one macOS has, a signal whose trap exits
  # during it can leave the script spinning for ever.
  case $(dd bs=1 count=1 2>/dev/null) in
    s)
      [ "$mode" = continuous ] && mode=sequential || mode=continuous
      echo "switching to $mode"
      stop
      start
      ;;
    q) exit 0 ;;
  esac
done
