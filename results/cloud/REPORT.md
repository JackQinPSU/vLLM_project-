# Cloud routing experiments: report

**Final, 2026-12-20, 1 AM local.**

- **Main finding:** routing by cached prefix beats round robin when a prompt's prefix is not already cached on every worker: too many documents to fit (90 documents), or a history only one worker has seen (multi-turn). `threshold` (follow the cache unless load is uneven) was the most reliable policy: best or tied for best on all three workloads at the limit. Dynamo's `kv` cost at its default weight of 1 beats round robin there, but reuses much less cache. With weight 4 it nearly matches `threshold` on the one trace tested.
- **Failed:** nothing. 115 runs, 0 failed requests, no failed or restarted scripts.
- **Results copied:** all of them, checked by checksum, plus `limits.log`, `next.log` and the vLLM worker logs.
- **The rented machine is idle** since about 1 AM and costs money until it is destroyed. Only the seed 43 and 44 traces were left there; `lab2.py generate` rebuilds them from the seed (commands in `cloud/next.sh`).

Setup: 2x RTX 3090, one Qwen2.5-7B-Instruct worker each, 120,304 tokens of KV cache per worker. Targets: TTFT <= 1 s and E2E <= 6 s. "On target" is the share of requests that met both.

## Limits (round robin, at least 90% on target)

| workload | passes (req/s) | fails |
|---|---|---|
| 8 documents, 1 worker | 7 | 8 |
| 8 documents, 2 workers | 14 | 16 |
| hot document | 14 | 16 |
| 90 documents | 2 | 3 (89.8%) |
| multi-turn (nominal) | 8 | 10 |

Two workers handle 2.0x the rate of one.

## Results at the limit

Each cell is trace seed 42 / 43 / 44. `random` and `least_loaded` were not run on seed 42. Seed 44 ran the policies in reverse order.

### 90 documents, 2 req/s

| policy | on target (%) | TTFT p95 (s) | E2E p95 (s) | vLLM hit (%) |
|---|---|---|---|---|
| `round_robin` | 99 / 98 / 99 | 0.75 / 0.75 / 0.72 | 4.6 / 4.7 / 4.6 | 54 / 55 / 56 |
| `random` | - / 95 / 95 | - / 0.93 / 0.93 | - / 5.0 / 4.8 | - / 56 / 55 |
| `least_loaded` | - / 96 / 98 | - / 0.90 / 0.84 | - / 4.4 / 4.3 | - / 55 / 56 |
| `prefix` | 99 / 99 / 99 | 0.58 / 0.62 / 0.62 | 3.6 / 3.5 / 3.4 | 88 / 88 / 87 |
| `threshold` | 99 / 99 / 99 | 0.59 / 0.62 / 0.63 | 3.6 / 3.5 / 3.3 | 88 / 87 / 87 |
| `kv` | 99 / 99 / 100 | 0.71 / 0.71 / 0.67 | 3.8 / 4.1 / 3.9 | 69 / 68 / 68 |

`prefix` and `threshold` tie, and lead on hit rate and latency. Nearly every request meets the targets at this rate, so the gain shows in latency. At 4 req/s (seed 42) it shows on target too: 72% for `round_robin`, 89% for `kv`, 94% for `prefix` and `threshold`.

### Hot document, 14 req/s

| policy | on target (%) | TTFT p95 (s) | E2E p95 (s) | vLLM hit (%) |
|---|---|---|---|---|
| `round_robin` | 96 / 99 / 99 | 0.36 / 0.23 / 0.27 | 5.9 / 4.4 / 5.0 | 97 / 96 / 96 |
| `random` | - / 98 / 98 | - / 0.32 / 0.44 | - / 5.0 / 5.2 | - / 96 / 96 |
| `least_loaded` | - / 99 / 98 | - / 0.22 / 0.30 | - / 4.2 / 5.0 | - / 96 / 96 |
| `prefix` | 37 / 100 / 66 | 4.53 / 0.27 / 1.03 | 11.3 / 5.4 / 7.4 | 97 / 96 / 97 |
| `threshold` | 99 / 99 / 100 | 0.25 / 0.21 / 0.24 | 4.7 / 3.9 / 4.2 | 97 / 96 / 97 |
| `kv` | 91 / 100 / 100 | 0.41 / 0.30 / 0.27 | 6.7 / 4.8 / 4.6 | 97 / 96 / 96 |

`threshold` had the lowest TTFT p95 on all three seeds, by a small margin. `kv` and `round_robin` change order between seeds: a tie. `prefix` is unpredictable: it sent about two thirds of requests to one worker every time, which was fine on seed 43 and bad on the other two.

### Multi-turn, nominal 8 req/s

| policy | on target (%) | TTFT p95 (s) | E2E p95 (s) | vLLM hit (%) |
|---|---|---|---|---|
| `round_robin` | 74 / 65 / 89 | 0.62 / 0.61 / 0.48 | 9.5 / 10.7 / 6.7 | 54 / 53 / 55 |
| `random` | - / 58 / 82 | - / 0.77 / 0.64 | - / 11.1 / 6.8 | - / 54 / 55 |
| `least_loaded` | - / 66 / 85 | - / 0.69 / 0.64 | - / 9.5 / 6.9 | - / 54 / 54 |
| `prefix` | 100 / 100 / 100 | 0.36 / 0.38 / 0.36 | 4.8 / 4.6 / 4.0 | 72 / 73 / 73 |
| `threshold` | 100 / 100 / 100 | 0.41 / 0.41 / 0.43 | 4.6 / 4.7 / 4.2 | 71 / 71 / 71 |
| `kv` | 96 / 87 / 100 | 0.50 / 0.53 / 0.48 | 5.9 / 6.3 / 5.2 | 61 / 60 / 62 |

`prefix` has a slightly lower TTFT than `threshold` on every seed, but their E2E order changes: a tie overall. `kv` comes next, then the policies that ignore the cache.

## Prefill weight for `kv`

One seed (43), at the limit:

| weight | 90 documents: TTFT p95 (s) · hit | hot document: TTFT p95 (s) · hit |
|---|---|---|
| 0.5 | 0.71 · 65% | 0.29 · 96% |
| 1 (default) | 0.71 · 68% | 0.30 · 96% |
| 2 | 0.66 · 78% | 0.26 · 96% |
| 4 | 0.61 · 86% | 0.24 · 96% |
| *`threshold`, same trace* | 0.62 · 87% | 0.21 · 96% |

Weights 2 and 4 beat the default on both workloads. 4 was the highest value tested, so the best one may be higher. It was not tested on multi-turn, over the limit, or on a second seed.

## Over the limit

Seed 42 / 43.

### 90 documents, 3 req/s

| policy | on target (%) | TTFT p95 (s) | E2E p95 (s) |
|---|---|---|---|
| `round_robin` | 90 / 87 | 0.96 / 1.00 | 6.5 / 7.0 |
| `random` | - / 84 | - / 1.20 | - / 7.0 |
| `least_loaded` | - / 88 | - / 1.07 | - / 6.5 |
| `prefix` | 97 / 96 | 0.69 / 0.70 | 4.2 / 4.7 |
| `threshold` | 97 / 96 | 0.71 / 0.73 | 4.2 / 4.6 |
| `kv` | 96 / 95 | 0.76 / 0.78 | 5.0 / 5.8 |

### Hot document, 18 req/s

| policy | on target (%) | TTFT p95 (s) | E2E p95 (s) |
|---|---|---|---|
| `round_robin` | 1 / 15 | 4.49 / 3.11 | 11.8 / 9.5 |
| `random` | - / 36 | - / 1.60 | - / 8.2 |
| `least_loaded` | - / 71 | - / 0.70 | - / 6.7 |
| `prefix` | 33 / 41 | 30.21 / 12.67 | 36.6 / 18.0 |
| `threshold` | 7 / 81 | 3.63 / 0.70 | 10.8 / 6.9 |
| `kv` | 13 / 76 | 4.12 / 2.28 | 11.6 / 8.1 |

### Multi-turn, nominal 10 req/s

| policy | on target (%) | TTFT p95 (s) | E2E p95 (s) |
|---|---|---|---|
| `round_robin` | 33 / 17 | 1.70 / 5.35 | 13.3 / 17.2 |
| `random` | - / 16 | - / 5.14 | - / 16.5 |
| `least_loaded` | - / 21 | - / 5.35 | - / 17.2 |
| `prefix` | 95 / 85 | 0.43 / 0.54 | 6.0 / 6.5 |
| `threshold` | 93 / 82 | 0.50 / 0.61 | 6.2 / 6.7 |
| `kv` | 79 / 47 | 0.53 / 0.81 | 9.0 / 10.9 |

On multi-turn, `prefix`, `threshold`, `kv`, `round_robin` keep that order on both seeds; the first two are close. On the hot document the two seeds disagree too much to rank `prefix`, `threshold` and `kv`.

## Expectations

| expectation | result |
|---|---|
| 90 documents: `kv` gets a higher hit rate and lower TTFT than `round_robin` | **Held**: 68-69% against 54-56%. But `prefix` and `threshold` reach 86-88%. |
| Hot document: `prefix` overloads one worker | **Held on 2 of 3 seeds** at the limit, and on both seeds over it. |
| Hot document: `threshold` and `kv` spread the load | **Held** at the limit. Only `threshold` was also faster than `round_robin` on every seed. |
| Multi-turn: staying on one worker helps | **Held**, clearly. |
| Is prefill weight 1 the best? | **No**, 4 did better on both workloads tested (one seed). |

## Uncertain

- **The multi-turn limit is too high.** It came from a run with 480 requests; with 720, `round_robin` got only 65-89% on target. The rate is nominal, and more conversations overlap in a longer run. The comparison between policies still holds.
- **The 90-document loads are not 80/100/125%.** The limit is only 2 req/s, so rounding made them 2, 3 and 4 req/s (100%, 150%, 200%).
- **`least_loaded` and `random`** have two seeds at the limit and one over it.
- **The router's cache guess drifts when blocks are evicted.** On 90 documents it reads 3-4 pp too high for `kv` at weight 1, about 1 pp or less for `prefix` and `threshold`, and under 1 pp on the other workloads. Real cache events would fix the guess, but `threshold` already reaches 87% without them.
- Why `kv` reuses less cache at weight 1 was not measured. A likely reason is that load outweighs the cached blocks in its cost.
- One model, two workers, synthetic prompts.

## Suggested next

1. `kv` with weights 4, 8 and 16 on all three workloads, with two seeds, next to `threshold`.
2. Compare with Dynamo itself.

## Code and docs changed, not committed

`router_sweep.sh` (`ROUTER_ARGS`), `README.md` (cloud section), `docs/kv-events-router.md` (design).
