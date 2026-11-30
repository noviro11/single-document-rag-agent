#!/usr/bin/env bash
# Serve the vision-language model with vLLM (vllm-metal, native on macOS) — Phase 5.
# Only needed while running ingest/describe_figures.py; stop it afterwards to free memory.
#
#   ./scripts/serve_vllm.sh          start in the BACKGROUND, wait until ready, return the terminal
#   ./scripts/serve_vllm.sh --stop   stop it
#   tail -f logs/vllm.log            watch its output (Ctrl+C stops watching, not vLLM)
#
# vLLM flags:
#   --max-model-len 8192            one image + prompt + answer fits easily; smaller = less memory
#   --gpu-memory-utilization 0.3    cap vLLM at ~30% of unified memory (~7 GB of 24 GB)
#   --port 8000                     must match VLLM_BASE_URL in .env
set -euo pipefail   # stop on errors / unset variables

MODEL="${VLLM_MODEL:-mlx-community/Qwen3-VL-4B-Instruct-4bit}"
PORT=8000
LOG=logs/vllm.log

if [[ "${1:-}" == "--stop" ]]; then
  # pkill -f matches the full command line; `|| true` = don't fail if nothing was running.
  pkill -f "vllm serve" && echo "vLLM stopped." || echo "vLLM was not running."
  exit 0
fi

# Already up? (-s silent, -f fail on HTTP errors, -m 2 = give up after 2 s)
if curl -sf -m 2 "http://localhost:$PORT/v1/models" > /dev/null; then
  echo "vLLM is already running on :$PORT"
  exit 0
fi

mkdir -p logs
# nohup = keep running if this terminal closes; `> $LOG 2>&1` = all output to the log file;
# the final `&` = run in the background so the script (and your terminal) can continue.
nohup vllm serve "$MODEL" --port "$PORT" --max-model-len 8192 --gpu-memory-utilization 0.3 \
  > "$LOG" 2>&1 &
PID=$!   # $! = process id of the command just sent to the background
echo "Starting vLLM ($MODEL) in the background, log: $LOG"

# Wait until the API answers (model loading takes ~30-60 s). Give up after 5 minutes.
for i in $(seq 1 150); do
  if curl -sf -m 2 "http://localhost:$PORT/v1/models" > /dev/null; then
    echo "vLLM ready on http://localhost:$PORT/v1   (stop with: ./scripts/serve_vllm.sh --stop)"
    exit 0
  fi
  # kill -0 only CHECKS whether the process is still alive; if it died, show why.
  if ! kill -0 "$PID" 2> /dev/null; then
    echo "vLLM exited during startup. Last lines of $LOG:"; tail -20 "$LOG"; exit 1
  fi
  sleep 2
done
echo "vLLM did not become ready in 5 minutes; see $LOG"; exit 1
