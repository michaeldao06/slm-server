#!/usr/bin/env bash
# Phase 0 model downloads. Safe to re-run: finished files are skipped,
# interrupted ones are re-fetched cleanly.
set -euo pipefail

mkdir -p models

get () {
  local out="$1" url="$2"
  if [ -f "$out" ]; then
    echo "skip: $out already exists"
    return
  fi
  echo "fetching $out ..."
  curl -L --progress-bar -o "$out.part" "$url"
  mv "$out.part" "$out"
}

# Primary dev model: Phi-4-mini-instruct 3.8B, Q4_K_M (~2.5 GB)
get models/phi-4-mini-q4km.gguf \
  "https://huggingface.co/bartowski/microsoft_Phi-4-mini-instruct-GGUF/resolve/main/microsoft_Phi-4-mini-instruct-Q4_K_M.gguf"

# Tiny test model: Qwen3-0.6B, Q8_0 (~0.8 GB) — for fast deterministic
# scheduler tests from Phase 5 on; quality is irrelevant, speed is the point
get models/qwen3-0.6b-q8.gguf \
  "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf"

echo
ls -lh models/
