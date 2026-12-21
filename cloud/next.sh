#!/usr/bin/env bash
# Runs on the rented machine. Waits for limits.sh to finish, then keeps the GPUs busy.
# Start: setsid nohup bash ~/next.sh > ~/next.start 2>&1 < /dev/null &
# Log: ~/next.log. Safe to re-run: finished runs are skipped.
exec 9>~/.next.lock; flock -n 9 || { echo "already running"; exit 0; }
echo $$ > ~/next.pid
exec > ~/next.log 2>&1
set -eo pipefail
echo "== $(date +%T) waiting for limits.sh"
until grep -q '^FULL_DONE' ~/limits.log; do
  if ! kill -0 "$(cat ~/limits.pid)" 2>/dev/null; then
    grep -q '^FULL_DONE' ~/limits.log || { echo "FAILED: limits.sh stopped early"; exit 1; }
  fi
  sleep 5
done
cd ~/llm-scheduler
export MODEL=Qwen/Qwen2.5-7B-Instruct
for p in 8001 8002; do
  curl -sf -m 5 localhost:$p/v1/models > /dev/null || { echo "FAILED: worker $p is down"; exit 1; }
done

# Copy of router_sweep.sh that passes ROUTER_ARGS on to router.py.
sed 's|--policy "$policy" --port|--policy "$policy" $ROUTER_ARGS --port|' router_sweep.sh > sweep_args.sh
grep -q 'ROUTER_ARGS' sweep_args.sh || { echo "FAILED: could not patch router_sweep.sh"; exit 1; }
chmod +x sweep_args.sh

line=$(grep '^######## LIMITS' ~/limits.log | tail -n 1)
num() { sed -nE "s/.*$1 ([0-9]+).*/\1/p" <<< "$line"; }
HOT=$(num 'hot document'); BIG=$(num '90 documents'); CONV=$(num 'multiturn \(nominal\)')
[[ $HOT && $BIG && $CONV ]] || { echo "FAILED: could not read the limits from: $line"; exit 1; }
echo "== limits: hot $HOT, 90 documents $BIG, multiturn $CONV"
T0=$SECONDS SEC=90

run() {   # run <out> <seed> <hot|big|conv> <percent of limit> <policies>
  local out=$1 seed=$2 kind=$3 pct=$4 fam=docs groups=8 zipf=0 min=300 lim r n name
  (( SECONDS - T0 < ${HOURS:-4} * 3600 )) || { echo "== time budget used, skipping $out $kind"; return; }
  case $kind in
    hot) lim=$HOT zipf=2 ;;
    big) lim=$BIG groups=90 min=900 ;;
    conv) lim=$CONV fam=multiturn ;;
  esac
  r=$(( (lim * pct + 50) / 100 )); n=$(( r * SEC )); (( n >= min )) || n=$min
  # Same file name router_sweep.sh uses, but generated with our seed.
  name=$fam
  if [[ $fam == docs ]]; then name+=-g$groups; [[ $zipf == 0 ]] || name+=-z$zipf; fi
  name+=-n$n-rate-$r
  mkdir -p traces-s$seed
  [[ -f traces-s$seed/$name.jsonl ]] || .venv/bin/python lab2.py generate --family $fam --rate $r --n $n \
    --seed $seed --groups $groups --zipf $zipf --output traces-s$seed/$name.jsonl > /dev/null
  echo "== $(date +%T) $out $name: $5 $ROUTER_ARGS"
  FAMILIES=$fam DOC_GROUPS=$groups ZIPF=$zipf RATES=$r N=$n POLICIES=$5 TRACE_DIR=traces-s$seed \
    OUT=results/cloud/$out ./sweep_args.sh > ~/next.last 2>&1 || { tail -n 5 ~/next.last; echo "!! RUN FAILED: $out $name"; }
}
export ROUTER_ARGS=""
A="round_robin random least_loaded prefix threshold kv"
B="kv threshold prefix least_loaded random round_robin"   # reversed order, to expose drift

# 1. All 6 policies at the limit, new trace seed.
for k in big hot conv; do run seed43 43 $k 100 "$A"; done
# 2. Dynamo's prefill weight (1 is the default, already in seed43).
for s in 0.5 2 4; do
  ROUTER_ARGS="--prefill-load-scale $s"
  for k in big hot; do run scale-$s 43 $k 100 kv; done
done
ROUTER_ARGS=""
# 3. Second repeat, then overload.
for k in big hot conv; do run seed44 44 $k 100 "$B"; done
for k in big hot conv; do run seed43-over 43 $k 125 "$A"; done

echo "######## SUMMARY"
for d in seed43 scale-0.5 scale-2 scale-4 seed44 seed43-over; do
  echo "#### $d"
  .venv/bin/python router_summary.py --dir results/cloud/$d --ttft-slo 1 --e2e-slo 6 || true
done
grep -q '^!! RUN FAILED' ~/next.log && echo "NEXT_DONE with failed runs" || echo NEXT_DONE
