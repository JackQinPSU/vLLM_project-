# vLLM scheduling: inside one server, and across servers

This repo has two parts:

1. **Scheduler sweep (done).** How vLLM's scheduler settings change latency and throughput when short chat requests and long-prompt requests arrive together. It serves one model, replays the same request traces at increasing arrival rates, and compares six scheduler configs.
2. **KV-aware routing (in progress).** A Python router (`router.py`) in front of several vLLM workers that reimplements NVIDIA Dynamo's KV-aware routing cost and compares it with simpler policies. See [KV-aware routing](#kv-aware-routing-in-progress).

The scheduler sweep and the first routing runs use one laptop GPU, so their absolute numbers are small; the point is the shape of the curves. The main routing results come from [two rented GPUs](#kv-aware-routing-on-separate-gpus).

## Setup

| | |
|---|---|
| GPU | NVIDIA RTX 4060 Laptop, 8 GB |
| Server | vLLM 0.32.0, continuous batching and chunked prefill (both on by default) |
| Model | Qwen/Qwen2.5-1.5B-Instruct, FP16, pinned revision `989aa79` |
| Server flags | `--max-model-len 4096 --gpu-memory-utilization 0.80` |

Configs swept:

- `--max-num-batched-tokens` (token budget per scheduler step): 512, 1024, 2048
- `--max-num-seqs` (max requests running at once): 8, 16

Each config gets a fresh server.

## Workload

Each trace has 60 requests with Poisson arrivals at 0.5, 1, 2, 4 and 6 requests/s:

- **80% short**: 180–320 prompt tokens, 96 output tokens
- **20% long**: 2200–2900 prompt tokens, 128 output tokens

Traces are generated with a fixed seed, so every config sees exactly the same requests at the same times. Requests use `temperature=0` and `ignore_eos=True`, so every request produces exactly the requested number of tokens.

A few things keep runs fair:

- Every prompt starts with a run tag, so one run can't reuse another run's prefix cache.
- Three warmup requests (one per class) are sent before the measured trace starts.
- The client is open-loop. Requests are sent on schedule whether or not earlier ones have finished, and the client records how late each send was.

## What gets measured

From the client (`lab2.py`), per request:

- **TTFT**: time to first token
- **TPOT**: average time per output token after the first
- **E2E**: total request latency
- **Goodput**: requests per second that meet both SLOs, TTFT ≤ 0.5 s and E2E ≤ 5 s

From the server and GPU (`monitor.py`, sampled during each run): GPU utilization, vLLM process CPU, KV cache usage, queue time, preemptions and token counters from vLLM's `/metrics`.

## Results

![sweep](plots/sweep.png)

**Goodput (req/s) and p95 TTFT at each arrival rate**

| config | 2 req/s | 4 req/s | 6 req/s |
|---|---|---|---|
| tok512-seq8 | 1.85 / 0.40 s | 1.13 / 1.98 s | 0.46 / 4.95 s |
| tok1024-seq8 | 1.85 / 0.37 s | 1.07 / 2.00 s | 0.46 / 5.00 s |
| tok2048-seq8 | 1.85 / 0.37 s | 0.89 / 2.10 s | 0.46 / 5.12 s |
| tok512-seq16 | 1.85 / 0.41 s | 3.22 / 0.53 s | 2.79 / 1.28 s |
| tok1024-seq16 | 1.85 / 0.37 s | 3.34 / 0.42 s | 2.79 / 1.29 s |
| tok2048-seq16 | 1.85 / 0.37 s | 3.34 / 0.46 s | 2.63 / 1.32 s |

**Throughput and server state at 6 req/s**

| config | completed req/s | output tok/s | p95 TPOT | avg queue time | peak KV cache |
|---|---|---|---|---|---|
| tok1024-seq8 | 3.45 | 354 | 23.2 ms | 2672 ms | 10% |
| tok1024-seq16 | 4.78 | 490 | 31.4 ms | 362 ms | 16% |

The full tables for every config and rate are printed by `plot_sweep.py`. Per-run plots over time are in `plots/monitor/`.

### What I found

1. **Up to 2 req/s, the configs perform the same.** The server keeps up, nothing queues, and every request meets the SLO.

2. **`max-num-seqs` is the setting that matters.** At 4 req/s, the seq8 configs hit their concurrency cap. Requests wait in the queue (~800 ms on average), p95 TTFT rises to about 2 s, and goodput falls to about 1 req/s. With seq16, p95 TTFT stays near 0.5 s and goodput is about 3.3 req/s. At 6 req/s, seq8 tops out at ~3.45 completed req/s while seq16 completes ~4.8 req/s.

3. **More concurrency costs decode speed.** With 16 sequences sharing each step, p95 TPOT goes from ~23 ms to ~28–31 ms. For this workload that's a good trade, because the queueing delay it removes is far larger.

4. **The token budget barely matters here.** Between 512, 1024 and 2048 the differences are small. The 512 budget had slightly worse TTFT at 4 req/s (0.53 s vs 0.42 s), probably because each long prompt is split into about 5 prefill chunks instead of 1–2.

5. **Memory was never the bottleneck.** KV cache usage peaked at 16%, and there were zero preemptions in every run. A 1.5B model on 8 GB has plenty of cache room, so the limits here are the concurrency cap and compute. GPU utilization stayed around 74–86% under load.

### Caveats

- 60 requests per run is a small sample. p95 is based on only a few requests, so small differences between configs, like those in finding 4, may be noise.
- TPOT is averaged per request, which hides individual decode stalls. Chunked prefill is supposed to reduce exactly those stalls, so the token budget may matter more than this data shows. Measuring the gap between every pair of tokens is the next thing I want to add.
- At 0.5 req/s, TTFT is slightly higher than at 1 req/s. My guess is the laptop GPU clocking down between sparse requests, but I haven't confirmed it.
- The monitor's vLLM counters were added partway through, so `tok512-seq8` has no queue or preemption data.

## KV cache calculator

`kv_calc.py` predicts how much KV cache a model needs and checks that prediction against vLLM in two ways.

Every token stores one key vector and one value vector in every layer:

```
bytes per token = 2 × layers × kv_heads × head_dim × bytes per element
```

For Qwen2.5-1.5B that's 2 × 28 × 2 × 128 × 2 = **28,672 bytes (28 KiB) per token** in FP16. The model uses grouped-query attention, with 12 query heads sharing 2 KV heads, so the cache is 6x smaller than it would be with full multi-head attention. A full 4,096-token request takes 112 MiB.

### Check 1: capacity at startup

vLLM logs how much memory it gives the KV cache and how many tokens fit in it. Here is the predicted capacity next to vLLM's number for each config:

| config | KV memory | vLLM tokens | predicted range | error |
|---|---|---|---|---|
| tok512-seq8 | 3.24 GiB | 121,344 | 121,136–121,520 | -0.01% |
| tok512-seq16 | 3.19 GiB | 119,376 | 119,264–119,648 | +0.07% |
| tok1024-seq8 | 3.19 GiB | 119,408 | 119,264–119,648 | +0.04% |
| tok1024-seq16 | 3.16 GiB | 118,176 | 118,144–118,512 | +0.14% |
| tok2048-seq8 | 3.13 GiB | 117,232 | 117,024–117,392 | -0.03% |
| tok2048-seq16 | 3.10 GiB | 116,000 | 115,904–116,272 | +0.07% |

The prediction is a range because vLLM rounds the memory it prints to 0.01 GiB. All six token counts fall inside their range.

One thing I didn't expect: the KV cache gets less memory as the scheduler limits grow. Going from `tok512-seq8` to `tok2048-seq16` costs about 0.14 GiB, or roughly 5,300 tokens of cache. My guess is that vLLM sizes its activation memory for a full batch at startup, so a bigger batch leaves less room for the cache. I haven't confirmed that in vLLM's code.

### Check 2: usage over time

From each run's per-request results (first-token time, finish time, prompt and output tokens), the calculator rebuilds which requests were in the cache at each moment and how many blocks each one held. It then compares that with the `kv_cache` gauge the monitor scraped from vLLM.

![kv predicted vs measured](plots/kv_predicted_vs_measured.png)

The model is simple:
- A request's prompt is in the cache from its first token until it finishes.
- Its output grows linearly over that time.
- Each request rounds up to whole 16-token blocks.
- Requests waiting in the queue hold nothing.

The two clocks are lined up using vLLM's cumulative generated-token counter, so the alignment doesn't depend on the KV prediction being tested.

Results:
- In 25 of the 30 runs, the average error is under 1 percentage point. Peaks match to within about 0.5 pp.
- The prediction usually runs about 0.3 pp high at peaks. That's probably prefix caching: every request starts with the same chat-template system prompt, and vLLM stores those blocks once instead of once per request.
- The small bump near the start of every measured curve comes from the warmup requests, which aren't in the results files.
- The worst run is `tok1024-seq8` at 6 req/s, with a 1.4 pp error. Its prediction runs ahead early and behind later, which looks like a time stretch. That could come from the old wall-clock timestamps in its monitor CSV, but I haven't confirmed it.

In these runs, cache usage peaked at 16% and nothing was ever preempted. The bottleneck was `max-num-seqs`, not memory.

## KV-aware routing (in progress)

With several copies of a model, the router decides which copy (worker) gets each request. Sending a request to a worker that already holds its prompt prefix in KV cache skips most of the prefill. Sending it to the least busy worker cuts queueing. Dynamo's KV router weighs the two with one cost per worker, and `router.py` reimplements that cost in Python.

**Status: the router works, and its cache model is accurate. These runs can't say whether KV routing improves latency, for two reasons: both workers share one GPU, and neither was ever busy.**

### Policies

| policy | picks the worker with |
|---|---|
| `round_robin` | next in turn |
| `random` | uniform random |
| `least_loaded` | fewest in-flight requests |
| `prefix` | most cached prefix blocks, ties → fewest in-flight requests (ignores load). A best match under half the prompt (`--min-match-ratio`) counts as a miss → `least_loaded` |
| `threshold` | same as `prefix` while load is even; `least_loaded` once the in-flight gap exceeds `--balance-abs` (5) and the max/min ratio exceeds `--balance-rel` (1.5) |
| `kv` | lowest Dynamo cost: `prefill_load_scale × prefill + decode`, where prefill = active prefill blocks + this request's uncached blocks, and decode = active blocks + this request's blocks not already active |

The router tracks cache state itself: it assumes a worker holds every prompt block it was sent (16-token blocks, as in vLLM). It doesn't see vLLM's own evictions; `router_sweep.sh` reads each worker's cache size from vLLM and caps the router's LRU to match (`CACHE_BLOCKS`). All runs used `--prefill-load-scale 1` and `--temperature 0`.

The results below predate `threshold`, the cache cap and the minimum match in `prefix` (`--min-match-ratio 0` restores the old behavior). New sweeps write to `results/router-sweep-v2/`.

### Setup

| | |
|---|---|
| GPU | the same RTX 4060 Laptop (8 GB), **shared by both workers** |
| Workers | 2 × vLLM 0.32.0, Qwen/Qwen2.5-0.5B-Instruct FP16, `--gpu-memory-utilization 0.38 --max-num-seqs 16 --enable-prefix-caching` |
| KV cache per worker | 145k and 161k tokens |
| Traces | 120 requests each at nominal rates 2, 4 and 8 req/s, 96 output tokens per request |

Two trace families, both built so requests share prefixes:

- **docs**: each request is one of 8 long documents (~2.5k tokens) plus a short question. Documents are picked uniformly at random, and requests arrive as a Poisson process.
- **multiturn**: 24 conversations of 5 turns. Each turn resends the whole history. Between turns the user "thinks" for 2 s plus an exponential delay with a 4 s mean.

Every policy replays the same trace through a fresh router. A unique run tag at the start of each prompt keeps runs from reusing each other's cache. Results are in `results/router-sweep/`, and `router_summary.py` prints the tables.

### Results

TTFT p95 (seconds), vLLM-measured prefix-cache hit rate, and requests routed to each worker:

| trace | round_robin | least_loaded | prefix | kv |
|---|---|---|---|---|
| docs, rate 2 | 0.190 · 84.1% · [61, 60] | 0.194 · 84.1% · [63, 58] | 0.081 · 90.5% · [0, 121] | 0.173 · 86.8% · [57, 64] |
| docs, rate 4 | 0.232 · 84.1% · [61, 60] | 0.233 · 84.1% · [60, 61] | 0.080 · 90.5% · [0, 121] | 0.232 · 84.1% · [55, 66] |
| docs, rate 8 | 0.249 · 84.1% · [61, 60] | 0.251 · 84.1% · [60, 61] | 0.085 · 90.5% · [0, 121] | 0.217 · 87.7% · [61, 60] |
| multiturn, rate 2 | 0.155 · 55.2% · [61, 60] | 0.150 · 51.3% · [66, 55] | 0.083 · 72.3% · [0, 121] | 0.122 · 64.3% · [58, 63] |
| multiturn, rate 4 | 0.131 · 52.6% · [61, 60] | 0.144 · 53.0% · [63, 58] | 0.049 · 72.3% · [0, 121] | 0.143 · 63.6% · [58, 63] |
| multiturn, rate 8 | 0.157 · 53.5% · [61, 60] | 0.149 · 55.7% · [60, 61] | 0.047 · 72.3% · [0, 121] | 0.134 · 61.2% · [56, 65] |

`random` behaved like `round_robin`. The full tables (TTFT mean, E2E p95, goodput, router estimate) are in `results/router-sweep.log`. The 121 routed requests include the replay's warmup request.

### What I found

1. **The router's cache model is accurate.** In every run, the hit rate the router predicted was within 0.5 percentage points of the hit rate vLLM measured. The router never sees vLLM's cache directly, so this result matters for v2 too: it shows that tracking blocks on the router side is good enough when nothing gets evicted.

2. **`kv` is the only policy that both balances load and raises the hit rate.** It split requests roughly evenly and still raised the hit rate over `round_robin`: by 8–11 pp on multiturn (conversations tend to stay on one worker) and by 0–4 pp on docs.

3. **On docs, round-robin already gets 84%, so there's little left to gain.** All 8 documents together come to about 20k tokens. Each worker's cache holds 145k+, so after a short warmup both workers hold every document whichever way requests are routed. KV routing helps when it splits a working set that's too big for one worker's cache, and this trace doesn't have one.

4. **`prefix` was fastest, but its result is an artifact.** It sent every request to the same worker. The first request went to worker 1. After that, worker 1 always had a few matching blocks from the run tag and chat template every prompt shares, so it won every comparison. It's really a 1-worker run, and it won because:
   - two vLLM workers on one GPU compete for the same compute, so one worker running alone is faster ([single-GPU confound](#caveats-1));
   - at these rates there's almost no queueing, so piling everything onto one worker costs nothing.

   With real load, or a hot prefix on separate GPUs, this policy would queue badly.

5. **`kv`'s latency changes are noise.** Against round-robin, TTFT p95 moved −21%, +9% and −15% on multiturn and −9%, 0% and −13% on docs. The direction isn't consistent, the differences are small compared with the single-GPU effect above, and each p95 rests on about 6 requests.

6. **The system was never loaded.** Goodput was identical across all five policies on every trace. On docs it's about equal to the arrival rate. E2E p95 of ~1.5 s for 96 tokens is mostly decode time, with little queueing. On multiturn, goodput was 1.0, 1.4 and 1.7 req/s at nominal rates 2, 4 and 8: think time sets the real arrival rate (see caveats). Load balancing only matters once requests queue, so these runs can't show its benefit.

### Caveats

- **Both workers share one GPU.** Each takes 38% of memory, and they compete for the same compute. Adding a worker adds no capacity, so policies that balance load are penalized and multi-worker latency numbers aren't a fair test of routing. Hit rate, stickiness and router accuracy are still valid.
- **No 1-worker baseline yet.** `prefix` stands in for one, by accident.
- **multiturn's `--rate` is not the real rate.** Conversations start at `rate / turns`, but each later turn waits 2 s + think time. Raising `--rate` alone barely adds load. Adding conversations (`--n`) or lowering `--think-s` does.
- **120 requests per run is a small sample.** At higher rates it's also short: rate 8 on docs is about 15 s of traffic.

### Next steps

Steps 1-4 are done: see [KV-aware routing on separate GPUs](#kv-aware-routing-on-separate-gpus).

1. **Separate GPUs.** Rent a machine with 2 or more GPUs and pin each worker to its own (`CUDA_VISIBLE_DEVICES`) with most of that GPU's memory. Then measure an `N=1` baseline next to `N=2`.
2. **Find capacity, then test near it.** Sweep rate with `round_robin` until goodput falls below the arrival rate. Compare policies at about 50%, 80% and 100% of that capacity, with ~60 s of traffic per run (`N ≈ rate × 60`).
3. **Make cache space scarce.** Raise `DOC_GROUPS` until all documents together are 2–4× one worker's KV cache, so routing decides which worker holds what.
4. **Make prefill expensive.** Use a bigger model (~7B) or longer documents. Then a cache hit saves enough time to show up in TTFT.
5. **Router work.** Add a load term to `prefix`, sweep `--prefill-load-scale`, write a v2 router that reads vLLM's KV events instead of guessing ([design](docs/kv-events-router.md)), and compare against Dynamo itself.

## KV-aware routing on separate GPUs

The laptop runs could not say whether KV routing improves latency, because both workers shared one GPU. These runs give each worker its own GPU and load it up to and past its limit.

### Setup

| | |
|---|---|
| GPUs | 2 × RTX 3090, one worker each |
| Workers | 2 × vLLM 0.32.0, Qwen/Qwen2.5-7B-Instruct FP16, `--gpu-memory-utilization 0.9 --max-num-seqs 64` |
| KV cache per worker | 120,304 tokens |
| Targets | TTFT ≤ 1 s and E2E ≤ 6 s |

A workload's **limit** is the highest tested rate where at least 90% of requests meet both targets under `round_robin`. Policies are then compared at and above it, on the same traces.

| workload | why | limit (req/s) |
|---|---|---|
| 8 documents, 1 worker | baseline | 7 |
| 8 documents, 2 workers | does a second GPU add capacity? | 14 |
| 8 documents, one hot (~66% of requests) | does following the cache overload a worker? | 14 |
| 90 documents | does not fit in one worker's cache | 2 |
| multi-turn chat | history grows every turn | 8 (nominal) |

### Results

At each workload's limit: TTFT p95 (s) · requests meeting both targets · vLLM hit rate. Mean of 3 trace seeds (2 for `random` and `least_loaded`).

| policy | 90 documents | hot document | multi-turn |
|---|---|---|---|
| `round_robin` | 0.74 · 99% · 55% | 0.29 · 98% · 96% | 0.57 · 76% · 54% |
| `random` | 0.93 · 95% · 55% | 0.38 · 98% · 96% | 0.70 · 70% · 54% |
| `least_loaded` | 0.87 · 97% · 55% | 0.26 · 99% · 96% | 0.66 · 76% · 54% |
| `prefix` | 0.61 · 99% · 88% | 1.94 · 68% · 97% | 0.37 · 100% · 73% |
| `threshold` | 0.62 · 99% · 87% | 0.24 · 99% · 97% | 0.42 · 100% · 71% |
| `kv` | 0.70 · 99% · 68% | 0.33 · 97% · 96% | 0.51 · 94% · 61% |

`kv` with different prefill weights (`--prefill-load-scale`), at the limit, one seed:

| weight | 90 documents: TTFT p95 (s) · hit | hot document: TTFT p95 (s) · hit |
|---|---|---|
| 0.5 | 0.71 · 65% | 0.29 · 96% |
| 1 (default) | 0.71 · 68% | 0.30 · 96% |
| 2 | 0.66 · 78% | 0.26 · 96% |
| 4 | 0.61 · 86% | 0.24 · 96% |
| *`threshold`, same trace* | 0.62 · 87% | 0.21 · 96% |

Results per seed and above the limit are in [`results/cloud/REPORT.md`](results/cloud/REPORT.md).

### What I found

1. **Following the cache pays off when a prompt's prefix is not already cached on every worker.** That happens when there are too many documents to fit, or when only one worker has seen a conversation. On 90 documents, `prefix` and `threshold` raise the hit rate from about 55% to 87%. On multi-turn chat, all requests meet the targets, against 65-89% under `round_robin`.
2. **`threshold` was the most reliable policy.** It ties with `prefix` on those two workloads, and has the lowest p95 TTFT on the hot document, where `prefix` sends about two thirds of requests to one worker.
3. **Dynamo's `kv` cost at weight 1 lands in between.** It beats `round_robin` on 90 documents and multi-turn, and ties with it on the hot document.
4. **A higher prefill weight helps here.** At 4, `kv` nearly matches `threshold` on 90 documents. That was the highest value tested, on one seed.
5. **A second GPU doubled capacity**, from 7 to 14 req/s on 8 documents.

### Caveats

- Two workers and one model. More workers may change the ranking.
- Limits come from doubling the rate, then bisecting twice, so they are approximate.
- For multi-turn the rate is nominal, and its limit is set too high: in longer runs `round_robin` met the targets for only 65-89% of requests.
- With 90 documents the router's cache guess is 3-4 points too high for `kv`, because it cannot see vLLM's evictions.

## Running it

Set up a fresh Linux GPU machine (creates `.venv/`, installs `requirements.txt`, downloads the model):

```bash
./setup.sh                                    # or MODEL=Qwen/Qwen2.5-7B-Instruct ./setup.sh
```

Generate a trace (the ones in `traces/` were made this way, seed 42):

```bash
python lab2.py generate --family mixed --rate 1 --n 60 --output traces/mixed-rate-1.jsonl
```

Run the full sweep (starts and stops vLLM for each config, then plots):

```bash
SWEEP_DIR=results/sweep-mon ./sweep.sh
```

Or replay a single trace against a server that's already running:

```bash
python lab2.py replay --trace traces/mixed-rate-2.jsonl --output results/test.jsonl
python lab2.py report --results results/test.jsonl
```

KV cache calculator:

```bash
# bytes per token and capacity for a given amount of KV memory (try --dtype fp8)
python kv_calc.py --kv-mem-gib 3.16

# check capacity against vLLM's startup logs
python kv_calc.py --server-log results/sweep-mon/*/server.log

# predicted vs measured usage over time for a whole sweep
python kv_calc.py --sweep results/sweep-mon
```

Router comparison (two terminals):

```bash
./workers.sh            # terminal 1: 2 vLLM workers on ports 8001, 8002, one GPU each if available
./router_sweep.sh       # terminal 2: every policy × trace; prints the summary at the end
POLICIES="round_robin kv" RATES="2 4" ./router_sweep.sh   # a subset
FAMILIES=docs ZIPF=1.5 ./router_sweep.sh                  # skewed document popularity
ROUTER_ARGS="--prefill-load-scale 2" POLICIES=kv OUT=results/scale-2 ./router_sweep.sh   # extra router.py flags
python router_summary.py --dir results/router-sweep-v2    # re-print the tables
```

## Files

| file | what it does |
|---|---|
| `setup.sh`, `requirements.txt` | environment setup with pinned versions |
| `lab2.py` | trace generator, async replay client, quick report |
| `monitor.py` | samples GPU, CPU and vLLM `/metrics` into a CSV |
| `sweep.sh` | runs every config × rate combination |
| `plot_sweep.py` | summary tables and sweep plots |
| `plot_monitor.py` | per-run metric plots over time |
| `kv_calc.py` | KV cache size calculator, checked against vLLM logs and live usage |
| `router.py` | router in front of vLLM workers: baseline policies and Dynamo's KV cost |
| `workers.sh` | starts N vLLM workers for the router, each pinned to a GPU (`N`, `GPUS`, `MEM`, `MAX_SEQS`) |
| `router_sweep.sh` | runs every routing policy × trace |
| `router_summary.py` | one summary table per trace |
| `traces/` | request traces |
| `results/sweep-mon/` | raw per-request results and monitor CSVs |
| `results/router-sweep/`, `results/router-sweep-v2/` | router runs (old and new `prefix`): per-request results, routing decisions, router and vLLM counters |
| `results/cloud/` | router runs on two rented GPUs, with `REPORT.md` |
| `cloud/` | scripts that ran them |
| `docs/kv-events-router.md` | design for a router that reads vLLM's cache events |
| `plots/` | generated figures |
