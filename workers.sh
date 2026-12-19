#!/usr/bin/env bash
# Start N vLLM workers of the same model, for router.py.
# Each worker is pinned to one GPU; they share only if there are fewer GPUs than workers.
#   ./workers.sh                  # 2 workers on ports 8001, 8002
#   N=1 ./workers.sh              # 1-worker baseline
#   GPUS="2 3" MEM=0.9 MAX_SEQS=64 ./workers.sh
#   N=3 MEM=0.25 ./workers.sh     # 3 workers sharing one GPU
# Ctrl+C stops them all. Logs: results/workers/worker-<port>.log
# Workers start one at a time: each profiles free GPU memory at startup.
set -eo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate

N="${N:-2}"
MAX_SEQS="${MAX_SEQS:-16}"              # max requests running at once, per worker
MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
BASE_PORT="${BASE_PORT:-8001}"
LOG_DIR="${LOG_DIR:-results/workers}"
mkdir -p "$LOG_DIR"

# GPUs to use: GPUS, else CUDA_VISIBLE_DEVICES, else every GPU in nvidia-smi.
export CUDA_DEVICE_ORDER=PCI_BUS_ID     # same numbering as nvidia-smi
GPUS="${GPUS:-${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')}}"
read -ra gpus <<< "${GPUS//,/ }"
(( ${#gpus[@]} )) || { echo "no GPU found; set GPUS" >&2; exit 1; }

# MEM: fraction of the whole GPU, per worker.
if (( N > ${#gpus[@]} )); then
  MEM="${MEM:-0.38}"                    # fits 2 workers per GPU
  echo "WARNING: $N workers share ${#gpus[@]} GPU(s); latency comparisons are not valid" >&2
else
  MEM="${MEM:-0.80}"
fi

pids=()
cleanup() { kill "${pids[@]}" 2>/dev/null || true; wait 2>/dev/null || true; }
trap cleanup EXIT

for ((i = 0; i < N; i++)); do
  port=$((BASE_PORT + i))
  log="$LOG_DIR/worker-$port.log"
  gpu="${gpus[i % ${#gpus[@]}]}"
  echo "== starting worker $i on port $port, GPU $gpu (mem $MEM, max-num-seqs $MAX_SEQS)"
  CUDA_VISIBLE_DEVICES="$gpu" vllm serve "$MODEL" --dtype float16 --max-model-len 4096 \
    --gpu-memory-utilization "$MEM" --max-num-seqs "$MAX_SEQS" \
    --enable-prefix-caching --port "$port" > "$log" 2>&1 &
  pids+=($!)
  until curl -s -m 2 "localhost:$port/v1/models" >/dev/null; do
    if ! kill -0 "${pids[-1]}" 2>/dev/null; then
      echo "worker on port $port died; see $log" >&2; exit 1
    fi
    sleep 2
  done
  grep -m1 "GPU KV cache size" "$log" || true
done

echo "== all $N workers up. Ctrl+C to stop."
wait
