# Design: router v2 with real KV cache events

Status: design only, nothing implemented. Based on vLLM 0.32.0 (installed) and Dynamo `42a422c`.

## Why

`router.py` guesses each worker's cache: it assumes a worker holds every prompt block it was sent, until an LRU cap pushes it out. That matched vLLM within 0.5 pp when nothing was evicted. The guess can drift when:

- **blocks are evicted**: vLLM's eviction order is not exactly our LRU (90 documents is the test for this);
- **blocks hold generated tokens**: vLLM caches full output blocks, the router only remembers prompts;
- **a worker restarts or resets its cache**, or gets traffic that skips the router.

v2 replaces the guess with what vLLM reports. The routing policies and cost do not change.

## How Dynamo does it

1. vLLM publishes events on a ZMQ PUB socket, with an optional replay socket.
2. A Dynamo process beside each worker subscribes, normalizes events and forwards them to the router's event plane (`components/src/dynamo/vllm/main.py`, `lib/llm/src/kv_router/publisher/`). The standalone indexer subscribes to vLLM directly (`lib/router/kv-router/src/services/indexer/listener.rs`). **v2 copies the standalone shape**, which needs no extra process.
3. The indexer rehashes each block from its **token ids**, so it does not depend on vLLM's hash function. vLLM's own hash is kept only to resolve parents and removals (`lib/kv-events/src/zmq_wire/convert.rs`).
4. It counts copies per block (`zmq_wire/dedup.rs`), because vLLM can store the same block twice.
5. It watches sequence numbers and asks for a replay after a gap.
6. Optionally, a second short-lived index holds blocks the router just sent but vLLM has not reported yet (`router_predicted_ttl_secs`, off by default).

## What vLLM sends

Each message has 3 frames: topic, 8-byte big-endian sequence number, msgpack payload. The payload is a `KVEventBatch` (`ts`, `events`, `data_parallel_rank`), published at the end of a scheduler step that has events.

| event | use |
|---|---|
| `BlockStored` | `block_hashes`, `parent_block_hash`, `token_ids`, `block_size`: add blocks |
| `BlockRemoved` | `block_hashes`: drop one copy of each |
| `AllBlocksCleared` | empty the worker's index |

Checked on CPU with vLLM's real `BlockPool` and `ZmqEventPublisher`:

- Two requests with the same prompt produced two stores with equal hashes. Evicting one copy sent `BlockRemoved` while vLLM **could still hit** the other. Copies must be counted.
- Rehashing `token_ids` with the parent chain gave exactly `router.block_hashes()`.
- A late subscriber got every batch, in order, from the replay socket (4 frames on a DEALER socket, end marker `-1`).

## Design

**Worker flag** (one socket pair per worker, so a separate directory per port):

```bash
--kv-events-config '{"enable_kv_cache_events": true, "endpoint": "ipc:///tmp/kv-8001/pub", "replay_endpoint": "ipc:///tmp/kv-8001/replay"}'
```

Use `ipc://` on one machine. `tcp://*:5557` listens on every interface, and events contain the prompt's token ids. `tcp://127.0.0.1:5557` does not work: vLLM *connects* to endpoints without a wildcard instead of binding.

**Router state per worker**

| field | meaning |
|---|---|
| `by_engine_hash` | vLLM hash -> router hash; resolves parents and removals |
| `copies` | router hash -> number of cached copies |
| `pending` | router hash -> expiry; sent by us, not reported yet |
| `next_seq`, `last_ts`, `state` | stream position; `state` is `live`, `recovering` or `guess` |

`overlap()` walks the prompt's hashes as today and stops at the first block in neither `copies` nor `pending`.

**Applying events** (one asyncio task per worker, same event loop as routing, so no locks)

- Stored: look up the parent, rehash each block, add 1 to `copies`, remove it from `pending`. If the parent is unknown, the stream lost something: recover.
- Removed: subtract 1; at 0, drop the block and its `by_engine_hash` entry.
- Cleared: empty everything.

**Pending blocks.** A store arrives only after a scheduler step, so two requests for the same new document, sent milliseconds apart, would both look like misses. On routing, add the prompt's uncached blocks to `pending`, with an expiry (start with 2 s, to be tuned). This is Dynamo's predicted index.

**Startup and gaps**

1. Subscribe first, then replay from 0, then apply live batches. Skip sequence numbers already applied.
2. `seq > next_seq`: replay from `next_seq`.
3. `seq < next_seq` with a newer `ts`: the worker restarted. Clear its index and replay from 0.
4. The replay no longer has the missing batches (vLLM keeps the last 10,000): switch that worker to `guess`, today's LRU, and log it. Do not route on an index with holes.

vLLM numbers batches, not events, so a gap can only be noticed when the next batch arrives.

**Interface.** `--cache-source guess|events`, default `guess`, plus `--event-endpoints`. Both use the same `overlap()`, so every policy works with either.

**Limits.** No LoRA, images, cache salt or data parallelism: hashes cover token ids only. Requests must not use vLLM's `full` report mode: it also sends `BlockStored` for cache *hits*, which would inflate `copies`. The default, `incremental`, does not.

## How to test it

1. **Unit tests, no GPU**: duplicate copies, removal, clear, gap, restart, lost history. Drive vLLM's `BlockPool` and publisher directly, as above.
2. **Shadow mode**: route with `guess`, also track `events`, and log both overlaps for each request. This gives the size of the error without changing routing.
3. **A/B on separate GPUs**: `kv` with `guess` against `kv` with `events`, 90 documents, same seeds. Compare hit rate, `router est` minus `vLLM hit`, and TTFT.

Do step 2 first. In the cloud runs with 90 documents, the guess was 3-4 pp too high for `kv` at weight 1, but within about 1 pp for `threshold`, which already reached an 87% hit rate. So expect a small gain in routing; restarts and outside traffic may be the stronger reason to build v2. The current multi-turn trace cannot show a gain from cached output blocks: its assistant replies are filler text, not what the model generated.

## Open questions

- Publishing cost on vLLM's side at 7B speeds: not measured.
- The right `pending` expiry under queueing, when a prompt may wait longer than 2 s.
