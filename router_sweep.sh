#!/usr/bin/env bash
# Compare routing policies on shared-prefix traces.
# Start the workers first, in another terminal:  ./workers.sh
#   ./router_sweep.sh
#   POLICIES="round_robin kv" RATES="2 4" ./router_sweep.sh
#   FAMILIES=docs ZIPF=1.5 ./router_sweep.sh     # hot documents
#   ROUTER_ARGS="--prefill-load-scale 2" POLICIES=kv OUT=results/scale-2 ./router_sweep.sh
#     (use a new OUT for each ROUTER_ARGS; finished runs are skipped by name)
# Then:  python router_summary.py --dir results/router-sweep-v2
# Results per trace: results/router-sweep-v2/<trace>/<policy>.*
# (results/router-sweep holds older runs, where prefix had no minimum match.)
#   .jsonl        per-request results (lab2.py replay)
#   .stats.json   router counters (routed per worker, estimated hit rate)
#   .vllm.json    vLLM prefix-cache counters per worker, before/after the run
#   .route.jsonl  every routing decision
# Finished runs are skipped, so the script can be re-run after a crash.
set -eo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate

POLICIES="${POLICIES:-round_robin random least_loaded prefix threshold kv}"
FAMILIES="${FAMILIES:-multiturn docs}"
RATES="${RATES:-2 4 8}"
N="${N:-120}"
DOC_GROUPS="${DOC_GROUPS:-8}"         # docs: number of documents
ZIPF="${ZIPF:-0}"                     # docs: popularity skew, 0 = uniform
WORKERS="${WORKERS:-http://localhost:8001 http://localhost:8002}"
MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
TOKENIZER="${TOKENIZER:-$MODEL}"
CACHE_BLOCKS="${CACHE_BLOCKS:-auto}"  # router's per-worker cache size; auto = ask vLLM, 0 = unlimited
PORT="${PORT:-8000}"
ROUTER_ARGS="${ROUTER_ARGS:-}"        # extra router.py flags, split on spaces
OUT="${OUT:-results/router-sweep-v2}"
TRACE_DIR="${TRACE_DIR:-traces}"

for w in $WORKERS; do
  curl -s -m 2 "$w/v1/models" >/dev/null || { echo "worker $w is not up; run ./workers.sh first" >&2; exit 1; }
done
if curl -s -m 2 "localhost:$PORT/v1/models" >/dev/null; then
  echo "port $PORT is busy; stop the running router first" >&2; exit 1
fi

# vLLM prefix-cache counters (tokens) per worker, as JSON [[hits, queries], ...]
scrape() {
  python - $WORKERS <<'EOF'
import json, re, sys, urllib.request
out = []
for url in sys.argv[1:]:
    text = urllib.request.urlopen(url + "/metrics", timeout=2).read().decode()
    get = lambda name: sum(float(v) for v in re.findall(rf"^{name}(?:{{[^}}]*}})? (\S+)$", text, re.M))
    out.append([get("vllm:prefix_cache_hits_total"), get("vllm:prefix_cache_queries_total")])
print(json.dumps(out))
EOF
}

if [[ $CACHE_BLOCKS == auto ]]; then
  # Smallest worker's KV cache size in blocks.
  CACHE_BLOCKS=$(python - $WORKERS <<'EOF'
import re, sys, urllib.request
sizes = []
for url in sys.argv[1:]:
    text = urllib.request.urlopen(url + "/metrics", timeout=2).read().decode()
    found = re.search(r'^vllm:cache_config_info\{.*?\bnum_gpu_blocks="(\d+)"', text, re.M)
    if not found:
        sys.exit(f"{url} does not report num_gpu_blocks; set CACHE_BLOCKS")
    sizes.append(int(found[1]))
print(min(sizes))
EOF
)
fi
echo "== router cache size: $CACHE_BLOCKS blocks per worker"

router=""
trap 'kill $router 2>/dev/null || true' EXIT

for fam in $FAMILIES; do
  for rate in $RATES; do
    # Generate the trace once; same trace for every policy.
    if [[ $fam == docs ]]; then
      skew=""; [[ $ZIPF == 0 ]] || skew="-z${ZIPF}"   # uniform traces keep their old names
      name="docs-g${DOC_GROUPS}${skew}-n${N}-rate-${rate}"
      extra=(--groups "$DOC_GROUPS" --zipf "$ZIPF")
    else
      name="${fam}-n${N}-rate-${rate}"; extra=()
    fi
    trace="$TRACE_DIR/$name.jsonl"
    [[ -f $trace ]] || python lab2.py generate --family "$fam" --rate "$rate" --n "$N" "${extra[@]}" --output "$trace"
    out="$OUT/$name"; mkdir -p "$out"

    for policy in $POLICIES; do
      if [[ -f "$out/$policy.jsonl" ]]; then echo "== $name $policy already done, skipping"; continue; fi
      echo "== $name $policy"

      # Fresh router per run, so its cache guesses and counters start empty.
      rm -f "$out/$policy.route.jsonl"
      python router.py --workers $WORKERS --policy "$policy" $ROUTER_ARGS --port "$PORT" \
        --tokenizer "$TOKENIZER" --cache-blocks "$CACHE_BLOCKS" --log "$out/$policy.route.jsonl" > "$out/$policy.router.log" 2>&1 &
      router=$!
      until curl -s -m 1 "localhost:$PORT/router/stats" >/dev/null; do
        kill -0 "$router" 2>/dev/null || { echo "router failed; see $out/$policy.router.log" >&2; exit 1; }
        sleep 0.5
      done

      before=$(scrape)
      # Unique run tag: this run can't reuse cache left over from earlier runs.
      python lab2.py replay --trace "$trace" --output "$out/$policy.jsonl.tmp" \
        --model "$MODEL" --url "http://localhost:$PORT/v1/chat/completions" \
        --run-tag "$name-$policy-$(date +%s)" | grep -v '^Trace'
      after=$(scrape)

      curl -s "localhost:$PORT/router/stats" > "$out/$policy.stats.json"
      echo "{\"before\": $before, \"after\": $after}" > "$out/$policy.vllm.json"
      mv "$out/$policy.jsonl.tmp" "$out/$policy.jsonl"   # mark run as done
      kill "$router"; wait "$router" 2>/dev/null || true; router=""
    done
  done
done

python router_summary.py --dir "$OUT"
echo ALL_DONE
