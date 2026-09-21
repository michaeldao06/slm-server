# Phase 0 runbook — environment, models, first tokens

Goal (from PLAN.md): a script generates text on Metal, and NOTES.md has your prediction sitting next to the measured number. That's the whole phase. 1–2 evenings, most of it download time.

## 1. Prerequisites (once)

```bash
xcode-select --install        # fine if it says "already installed"
python3 --version             # want 3.11+
```

## 2. Repo

```bash
mkdir slm-server && cd slm-server
git init
cat > .gitignore <<'EOF'
.venv/
models/
*.gguf
__pycache__/
.DS_Store
EOF
```

Drop the other four kit files into the repo root: `PLAN.md`, `NOTES.md`, `phase0_hello.py`, `download_models.sh`.

## 3. Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install llama-cpp-python
```

On Apple Silicon this compiles from source with Metal support by default — a few minutes of fans is normal. If the build fails, make sure the Xcode tools install actually finished, then retry. If it builds but step 5 shows no Metal lines:

```bash
CMAKE_ARGS="-DGGML_METAL=on" pip install --force-reinstall --no-cache-dir llama-cpp-python
```

## 4. Models (~3.3 GB total — start it and walk away)

```bash
chmod +x download_models.sh
./download_models.sh
```

## 5. First tokens

```bash
python phase0_hello.py models/phi-4-mini-q4km.gguf
```

In the load logs, look for two lines:

- `ggml_metal_init: found device: Apple M3 Pro`
- `offloaded 33/33 layers to GPU` — exact count may differ; what matters is N/N, not N-1/N

If both appear, you're on the GPU. The script prints TTFT and decode tok/s at the end.

Optional second run with the tiny test model (expect much faster, much dumber):

```bash
python phase0_hello.py models/qwen3-0.6b-q8.gguf
```

## 6. Record and commit

1. Copy the measured numbers into the NOTES.md table, next to the prediction. No editing the prediction.
2. Commit:

   ```bash
   git add -A && git commit -m "phase 0: first tokens on Metal, prediction vs measurement"
   ```

3. Create an empty GitHub repo and push. Public from day one — the commit history is part of the portfolio.

## Done when

- [ ] script generates text with all layers on Metal
- [ ] NOTES.md table has measured TTFT + decode tok/s next to the prediction
- [ ] first commit pushed

Then bring Claude the two numbers (TTFT, decode tok/s) plus anything that surprised you, and Phase 1 starts: the FastAPI server around this engine.

## If something breaks

Paste the *full* terminal output into the chat, not a summary. Build errors and Metal init failures are diagnosed from the exact lines.
