# Runs on the rented machine: install, start 2 workers, find each workload's limit,
# then compare policies at 80%, 100% and 125% of it.
# Safe to re-run: finished runs are skipped.
exec 9>~/.limits.lock; flock -n 9 || { echo "already running"; exit 0; }
echo $$ > ~/limits.pid
exec > ~/limits.log 2>&1
set -eo pipefail
export MODEL=Qwen/Qwen2.5-7B-Instruct
retry() { local i; for i in 1 2 3 4 5; do "$@" && return; echo "retry $i: $*"; sleep 5; done; echo "FAILED: $*"; exit 1; }
# Stop an earlier run.sh, if any. Its workers are reused below when both are up.
for p in 'bash /root/run\.sh' 'bash /root/full\.sh' 'router_sweep\.sh' 'setup\.sh' 'lab2\.py replay' 'router\.py --workers'; do pkill -f "$p" || true; done
[[ $(nvidia-smi -L | wc -l) -ge 2 ]] || { echo "FAILED: need 2 GPUs"; exit 1; }
cd ~
[[ -d llm-scheduler/.git ]] || { rm -rf llm-scheduler; retry git clone https://github.com/JackQinPSU/vLLM_project-.git llm-scheduler; }
cd llm-scheduler
up() { curl -sf -m 2 localhost:$1/v1/models >/dev/null; }
start() {   # start <number of workers>
  N=$1 MEM=0.9 MAX_SEQS=64 setsid ./workers.sh > ~/workers.log 2>&1 < /dev/null 9>&- &
  pid=$!
  until grep -q "all $1 workers up" ~/workers.log; do
    kill -0 $pid 2>/dev/null || { tail -n 5 ~/workers.log results/workers/*.log; echo "FAILED: workers did not start"; exit 1; }
    sleep 3
  done
}
if up 8001 && up 8002; then echo "== workers already running"; else
  pkill -f 'workers\.sh' && sleep 15 || true
  echo "== $(date +%T) installing"
  command -v rsync >/dev/null || { retry apt-get update -qq; retry apt-get install -y -qq rsync; }
  retry ./setup.sh
  # The first launch ever gets a smaller KV cache, so do one throwaway launch.
  echo "== $(date +%T) warm-up launch"; start 1; kill $pid; wait $pid || true; sleep 10
  echo "== $(date +%T) starting both workers"; start 2
fi
cat ~/workers.log

( while sleep 30; do
    r=$(for p in 8001 8002; do curl -s -m 5 localhost:$p/metrics; done | awk '/^vllm:num_requests_running/{s+=$NF} END{print s+0}')
    echo "   $(date +%T) alive, $r requests running"
  done ) 9>&- & beat=$!
trap 'kill $beat 2>/dev/null' EXIT
sweep() {   # sweep <output dir> <rate>; sets $dir to the trace's result folder
  local out=$1 r=$2 n skew=""
  n=$(( r * ${SEC:-60} )); (( n < ${MIN_N:-300} )) && n=${MIN_N:-300}
  [[ ${ZIPF:-0} == 0 ]] || skew="-z$ZIPF"
  dir=results/cloud/$out/docs-g${DOC_GROUPS:-8}$skew-n$n-rate-$r
  [[ $FAMILIES == docs ]] || dir=results/cloud/$out/$FAMILIES-n$n-rate-$r
  echo "== $(date +%T) $out ${dir##*/}: $(wc -w <<< "$POLICIES") policies, $(( n / r ))+ s each"
  RATES=$r N=$n OUT=results/cloud/$out ./router_sweep.sh > ~/sweep.last 2>&1 || { tail -n 5 ~/sweep.last; echo "!! RUN FAILED"; }
}
# Share of requests (in %) that finished within TTFT 1 s and E2E 6 s.
cat > ~/att.py <<'P'
import json, sys
r = [json.loads(l) for l in open(sys.argv[1])]
print(100 * sum(x["success"] and x["ttft_s"] <= 1 and x["e2e_s"] <= 6 for x in r) // len(r))
P
ok() {   # ok <output dir> <rate>: do at least 90% of requests meet both targets?
  local a; sweep "$@"
  [[ -f $dir/round_robin.jsonl ]] || sweep "$@"
  a=$(.venv/bin/python ~/att.py $dir/round_robin.jsonl) || { echo "FAILED: no result for $dir"; exit 1; }
  echo "   rate $2: $a% of requests on target"
  (( a >= 90 ))
}
find_limit() {   # find_limit <output dir> <start> <max>; sets $limit. Double until it fails, then bisect twice.
  local lo=0 hi=0 r=$2 i
  while (( r <= $3 )); do
    if ok $1 $r; then lo=$r; r=$(( r * 2 )); else hi=$r; break; fi
  done
  for i in 1 2; do
    (( hi - lo > 1 )) || break
    r=$(( (lo + hi) / 2 )); if ok $1 $r; then lo=$r; else hi=$r; fi
  done
  (( lo > 0 )) || { echo "FAILED: even the lowest rate misses the targets"; exit 1; }
  limit=$lo; echo "== LIMIT $1 ${dir##*/}: $lo req/s passes, $( (( hi )) && echo "$hi fails" || echo "never failed" )"
}
export POLICIES=round_robin
WORKERS=http://localhost:8001 FAMILIES=docs find_limit limits-w1 4 64; W1=$limit
FAMILIES=docs find_limit limits 8 64; W2=$limit
FAMILIES=docs ZIPF=2 find_limit limits 8 64; HOT=$limit
FAMILIES=docs DOC_GROUPS=90 MIN_N=900 find_limit limits 4 64; BIG=$limit
FAMILIES=multiturn find_limit limits 8 64; CONV=$limit
echo "######## LIMITS (req/s, round_robin): 1 worker $W1, 2 workers $W2, hot document $HOT, 90 documents $BIG, multiturn (nominal) $CONV"
(( W2 * 2 >= W1 * 3 )) || { echo "FAILED: 2 workers are not at least 1.5x one worker; check the setup before comparing"; exit 1; }

export POLICIES="round_robin prefix threshold kv" SEC=90
compare() { local p r last=0; for p in 80 100 125; do r=$(( ($1 * p + 50) / 100 )); (( r > last )) || r=$(( last + 1 )); last=$r; sweep main $r; done; }
FAMILIES=docs DOC_GROUPS=90 MIN_N=900 compare $BIG
FAMILIES=docs ZIPF=2 compare $HOT
FAMILIES=multiturn compare $CONV
echo "######## SUMMARY"
echo "$(grep '^== LIMIT\|^######## LIMITS' ~/limits.log)"
for d in limits-w1 limits main; do
  echo "#### $d"
  .venv/bin/python router_summary.py --dir results/cloud/$d --ttft-slo 1 --e2e-slo 6
done
echo FULL_DONE
