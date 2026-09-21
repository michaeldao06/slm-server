"""Phase 0: load a GGUF on Metal, generate text, measure TTFT and decode tok/s.

Throwaway by design (see PLAN.md). The real engine (Phase 4+) drops down to
the low-level llama.cpp API; this script uses the high-level wrapper because
Phase 0 is about verifying the environment and the bandwidth math, nothing else.

Usage:
    python phase0_hello.py models/phi-4-mini-q4km.gguf
"""

import argparse
import os
import sys
import time

from llama_cpp import Llama

M3_PRO_BANDWIDTH_GB_S = 150  # Apple's spec for M3 Pro unified memory

PROMPT = (
    "Explain, in about 150 words, why generating text with a language model "
    "on a laptop is limited by memory bandwidth rather than compute. "
    "Use a concrete analogy."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="path to a .gguf file")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--ctx", type=int, default=4096)
    args = ap.parse_args()

    size_gb = os.path.getsize(args.model) / 1e9
    ceiling = M3_PRO_BANDWIDTH_GB_S / size_gb
    print(f"model: {args.model} ({size_gb:.2f} GB)")
    print(f"bandwidth ceiling @ {M3_PRO_BANDWIDTH_GB_S} GB/s: "
          f"{ceiling:.0f} tok/s (theoretical decode max)")
    print("loading (watch the logs for Metal / offloaded-layer lines)...\n")

    t0 = time.perf_counter()
    llm = Llama(
        model_path=args.model,
        n_ctx=args.ctx,
        n_gpu_layers=-1,  # -1 = offload every layer to the GPU
        verbose=True,     # keep True: the Metal init lines are the point
    )
    print(f"\n[load] {time.perf_counter() - t0:.1f}s", flush=True)

    # Warmup on a DIFFERENT prompt: the first Metal run pays one-time shader
    # costs, and reusing the measured prompt would let the wrapper's internal
    # prefix cache fake a near-zero TTFT on the real run.
    llm.create_chat_completion(
        messages=[{"role": "user", "content": "Say hi."}],
        max_tokens=8,
        temperature=0.0,
    )

    messages = [{"role": "user", "content": PROMPT}]
    t_start = time.perf_counter()
    t_first = None
    t_last = t_start
    n_chunks = 0  # ~1 token per streamed chunk; close enough for Phase 0

    for chunk in llm.create_chat_completion(
        messages=messages,
        max_tokens=args.max_tokens,
        temperature=0.7,
        stream=True,
    ):
        delta = chunk["choices"][0].get("delta", {})
        content = delta.get("content")
        if content:
            t_last = time.perf_counter()
            if t_first is None:
                t_first = t_last
            n_chunks += 1
            print(content, end="", flush=True)

    print("\n")
    if t_first is None or n_chunks < 2:
        sys.exit("no tokens generated — something is wrong; "
                 "send Claude the full output")

    ttft_ms = (t_first - t_start) * 1000
    # Inter-token rate: n tokens define n-1 gaps between first and last.
    decode_tps = (n_chunks - 1) / (t_last - t_first)

    print(f"[ttft]   {ttft_ms:.0f} ms  (prefill + first token)")
    print(f"[decode] {n_chunks} tokens -> {decode_tps:.1f} tok/s  "
          f"(ceiling was {ceiling:.0f})")
    print("\nPaste these into the table in NOTES.md.")


if __name__ == "__main__":
    main()
