# Phase 6 design: KV accounting, prefix cache, admission

Written 2026-12-21 on branch `kv-budget`, before the code, and revised the same day after a cold review and mutation tests (the last two sections say what changed). This is the bookkeeping of Phase 6 as pure logic, the way `server/scheduler.py` was built before the Phase 5 engine: no llama.cpp, no clock, no randomness, so every decision is a deterministic function of the calls made and can be tested to the step. Nothing here has run against a model. What has to be verified on a real context is listed under "To verify on llama.cpp".

Code: `server/kv.py` (the budget), `server/prefix_cache.py` (hashing, the index of cached blocks, retention, eviction), `server/scheduler.py` (admission, the wait queue). Tests: `tests/test_kv.py`, `tests/test_prefix_cache.py`, `tests/test_scheduler.py`.

## The problem in one paragraph

A request's worst case is `prompt_tokens + max_new_tokens` KV cells. Phase 5 admits whatever has a slot, because the context was sized so that every slot can hold a full request. Phase 6 adds three things that pull against each other: a budget smaller than that (so the server queues and sheds load instead of running out), a prefix cache that keeps the cells of finished requests because the next prompt often starts the same way, and sharing of those cells between requests that run at the same time. The accounting has to say, at every step, how many cells are spoken for, which of them can be given up, and whether the next request's worst case fits.

## Vocabulary

| term | meaning |
|---|---|
| cell | one token's keys and values in the KV cache, all layers. `bytes_per_token` bytes |
| block | `block_tokens` consecutive tokens (default 32) starting at a multiple of `block_tokens`. Only whole blocks are cached or shared |
| key | the hash that names a block. It covers the block's tokens and every token before them, so one key names a whole prefix |
| holder | a sequence whose tokens begin with a block's prefix and whose cells for it are in the context |
| running | a holder that owns a scheduler slot (admitted, not yet retired) |
| entry | a holder that has been retired and kept by the cache: a retained sequence |
| pinned | a block with at least one running holder. It cannot be evicted |
| `used` | cells charged to running sequences. Not evictable |
| `cached` | cells that only entries hold. Evictable, all of them |

## Blocks and keys: how a hit is found

`block_hashes(tokens, block_tokens)` returns one key per whole block of the token list. Key `i` is BLAKE2b-128 over key `i-1` and the tokens of block `i`, so it is a chain: two sequences have the same key `i` exactly when their first `(i+1) * block_tokens` tokens are equal. A trailing part of a block has no key. `BlockHasher` is the same thing for a sequence that grows (generated tokens).

The cache keeps one record per key in a dict: the block, its parent, the ids of its holders, and how many of them are running (`pins`). A lookup walks the request's keys from the first and stops at the first one that is not there. The number of keys found is the hit, in blocks. There is no search over retained sequences and no token comparison: a dict lookup per block.

Two limits on a hit:

- At most `(prompt_tokens - 1) // block_tokens` blocks. The request needs logits to sample its first token, so at least one prompt token is always decoded.
- Whole blocks only. A prompt that shares 100 tokens with a cached one hits 96 at the default block size and decodes the other 4 again. A smaller block wastes less per hit and costs more records; 32 tokens is about 60 ms of prefill on Phi-4-mini (550 tok/s, NOTES.md).

Keys are 128 bits, so two different prefixes get the same key with probability about 2^-128 per pair. A collision would hand a request another prompt's cells; it is treated as impossible, as content-addressed stores do.

## The two KV layouts

llama.cpp can lay the KV cache out in two ways, and Phase 5 chose the first on speed (NOTES.md, 2026-12-16). The other is being measured again for chunked prefill. The bookkeeping has to work with either, and it does with one data structure and one switch (`PrefixCache(layout=...)`).

**One stream per sequence** (`kv_unified` off, `layout="streams"`). Every seq id has a private buffer of `n_ctx_seq` cells. `llama_memory_seq_cp()` from one stream to another copies the whole stream and nothing less (the library says `seq_cp() is only supported for full KV buffers`, and the engine's `move()` already relies on it: about 12 ms for 4096 cells). So cells are never shared: a hit means the new sequence gets its own copy of the prefix.

**Shared buffer** (`kv_unified` on, `layout="unified"`). All sequences live in one buffer of `n_ctx` cells, and every cell carries the set of seq ids that may attend to it. `llama_memory_seq_cp()` over a range of positions adds the new seq id to the existing cells: no data moves, and the cells are freed when the last seq id lets go. That is a reference count per cell, kept by llama.cpp itself; the block refcount here mirrors it at block granularity.

What differs, and where it shows in the code:

| | shared buffer (`unified`) | one stream per sequence (`streams`) |
|---|---|---|
| a block with n holders costs | `block_tokens` cells, once | n x `block_tokens` cells, a copy each |
| a hit of k blocks | adds the new seq id to cells that exist: nothing is charged for them | is a copy: the sequence is charged its whole worst case, hit or not. The hit saves prefill time, not cells |
| charge on admission | `prompt + max_new` minus the hit blocks that a running sequence already pins | `prompt + max_new` |
| what an entry costs | only the blocks no running sequence pins | all of its blocks |
| what an entry occupies | a seq id (cheap: ids have no memory of their own) | a seq id, which is a whole preallocated stream (512 MiB at 4096 cells on Phi-4-mini) |
| two sequences that compute the same block in the same step | two physical copies. The first is indexed; the second sequence's cells stay private, and it publishes nothing while that block is in the index. It tries again at every step, and goes on from its own cells once the other copy is gone | both become holders of the block: each has a copy anyway |
| evicting an entry's last block | frees `block_tokens` cells | frees `block_tokens` cells |
| dropping an entry whose blocks someone else also holds | frees nothing (the cells stay with the other holder) | frees its whole copy |
| capacity | one pool: the budget is at most `n_ctx` | `n_seq_max` streams of `n_ctx_seq`: a budget in total cells is a cap on top, and the per-request limit stays the engine's check |
| how a hit reaches the new sequence (binding) | `share`: `seq_cp(src, dst, 0, tokens)`. `move`: the sequence takes over the entry's seq id | `share`: `seq_cp(src, dst, -1, -1)` then `seq_rm(dst, tokens, -1)`. `move`: the sequence takes over the entry's stream, no copy |

Everything else is the same in both: keys, lookup, what is retained, eviction order, the wait queue.

Not accounting, but it decides which layout the engine will want: with streams a step is one pass only while running seq ids are consecutive (the engine moves sequences to keep them so), with the shared buffer every step is one pass but each token attends over everyone's cells (about 4% slower at 16 sequences, NOTES.md). PLAN.md's TODO guesses that "the prefix cache may want the shared buffer anyway, to share cells between sequences without copying". The accounting agrees on memory and not on time: with streams a hit still works and costs one stream copy (12 ms against 1.8 s of prefill per 1,000 tokens), but eight requests behind one system prompt hold eight copies of it and every entry takes a stream.

## Accounting

State:

- per block: `holders` (ordered ids), `pins` (how many holders are running), `children` (blocks in the index that continue it), `stamp` (when a running sequence last let go of it);
- per running sequence: its `path`, the blocks it holds, in order from the first, and its reservation `prompt_tokens + max_new_tokens`;
- per entry: its path.

A holder always holds a whole path from the first block: holding block `i` means holding blocks `0..i-1` too. So `pins` and the number of holders never increase along a chain, and a block with no holder has no descendants.

Cells, with `B = block_tokens`:

    unified:  used   = sum over running (prompt + max_new - B * len(path))  +  B * (blocks with pins > 0)
              cached = B * (blocks with pins == 0)

    streams:  used   = sum over running (prompt + max_new)
              cached = B * sum over entries len(path)

`used + cached <= capacity` at all times under the `worst_case` policy. It can only grow at an admission, which checks first:

    admit s  iff  used + charge(s) <= capacity
    charge(s) = prompt + max_new                                  (streams)
              = prompt + max_new - B * (hit blocks already pinned) (unified)

Hit blocks that were only cached move from `cached` to `used` (they are pinned now); they were inside the total already. If `used + cached` is over the capacity after the admission, entries are evicted until it is not. That always succeeds, because everything in `cached` can be evicted. So the cache can delay nobody: a request waits only for running sequences.

Why the reservation is the worst case even with a hit: a sequence's private cells are its worst case minus what it shares, and what it shares is counted once in the blocks. When it fills a block of its own and publishes it, `B` cells move from its private part to the blocks and the total does not change. Retiring moves cells from `used` to `cached` or frees them; it never adds. The scheduler's convention that a sampled token counts as held before it is decoded stays, so the real peak is one cell under the reservation.

The `current` policy of Phase 5 (charge what a sequence holds now, and overcommit) is kept for the comparison tests it was written for. It cannot be combined with a cache: Phase 6's rule is that admission is by worst case.

### What a refcount of zero means

A block leaves the index only when it has no holder. With the shared buffer that is the moment llama.cpp frees the cells (no seq id left on them). With streams each holder's copy goes when that holder goes. "No cell freed while referenced" is this rule, and the tests check it against a stand-in for llama.cpp's memory that replays every operation (see Tests).

## What happens at each step

The scheduler's order is unchanged: retire, admit, advance.

**Retire.** The sequence's pins come off its path and every block on it is stamped with the cache's clock. Then:

- If it is to be retained and no one else holds its last block, it becomes an entry holding its path: its whole published blocks. The binding trims the seq id to that many tokens and keeps it.
- Otherwise nothing of it is kept as its own: blocks that still have a holder stay with that holder, the rest leave the index.

What a path contains: the blocks it hit on admission, plus every block it filled since and had a key for. The prompt's keys come with the request. Keys for blocks that generated tokens complete are the engine's to append (`seq.block_keys`, with `BlockHasher`) as tokens are sampled; if it does not, only the prompt is retained. Retaining the reply matters for chat: the next turn's prompt is this prompt plus this reply plus a new message. The part of a block at the end is never retained.

A cancelled sequence is retained like a finished one, with what it had got to. A sequence the engine reports as `lost` is not (see Failures).

**Admit.** For the head of the queue, in this order: look up its keys, check `used + charge <= capacity` (if not, nothing is admitted this step: FCFS is unchanged), pin the hit blocks, take the place of the entry the hit reaches the end of or else free a seq id if there is none, evict until the total fits. The hit is returned to the scheduler as `seq.cached_tokens`; prefill starts there (`seq.prefilled` starts at `cached_tokens`, so a chunked prefill spends its budget only on the tokens that are missing).

**Advance.** After the step's tokens are counted, each running sequence publishes the blocks that the step completes: tokens in KV are `prefilled + max(generated - 1, 0)` (the newest sampled token is not decoded yet), and every whole block below that with a key is published. Publishing a block that is not in the index creates it under the sequence. Publishing one that is there already is the same-step duplicate of the table above. Every block a sequence has decoded and has a key for is on its path after the step, with that one exception.

**Visibility.** A block published in step t can be hit from step t+1. Admissions come before the advance in a step, so two requests admitted in the same step never share what either of them has yet to decode, even with identical prompts: both miss and both prefill. This is deliberate. The scheduler plans a step before the engine runs it, and a block is only safe to hand out once the decode that fills it has happened. The cost is the first wave of a closed loop (every client's first request arrives in the same step); after that each request is admitted alone.

What two requests of one step can share is cells that were there before the step. If the first starts from an entry, the second can start from the first: the source of a `share` may be a sequence admitted a moment earlier, which holds those cells by its own `share` or `move`.

## Entries and redundancy

One rule keeps the cache free of duplicates: **an entry exists only while nobody else holds its last block.** It goes the moment a running sequence pins its last block (a hit that reaches the end of the entry, or with streams a sequence that publishes the same block), and a retiring sequence does not become an entry if a running sequence or an entry already holds its last block.

Consequences:

- Entries correspond one to one to the blocks that have no pins and no children. Counting entries is counting the seq ids the cache needs.
- A hit that reaches the end of an entry is a `move` in both layouts: the new sequence takes the entry's place, seq id and cells, and nothing is copied. This is the next turn of a conversation, the commonest hit there is.
- The price: a request that took an entry's place and then fails takes the prefix with it (the next request misses once). Keeping the entry until the request ends would cost a seq id, and with streams a second copy.

## Eviction

Least recently used, at block granularity, last block first.

- A block's `stamp` is the clock value when a running sequence last let go of it. Each retirement gets its own clock value.
- The victim is the entry whose last block has the lowest stamp. One block is taken off its end. If what is left ends in a block someone else holds, the entry is dropped (with streams that frees the rest of its copy); otherwise it stays, one block shorter.
- Repeat until the total fits.

Because a hit pins the blocks it uses and they are stamped again when the request retires, a prefix that many requests share has the newest stamp of all its continuations. The tails that only one request used go first and the shared prefix goes last, without the cache having to know which is which.

Seq ids are a second resource: `running + entries <= seq_ids` (`PrefixCache(seq_ids=...)`, the context's `n_seq_max`). An admission is one sequence more, so at most one entry has to give up its id, and a whole entry at that: an id cannot be freed a block at a time. Which one is a different question from which block to take:

- The victim is the entry whose own blocks, the ones nobody else holds, were used longest ago. What it shares with others is not lost with it, so it does not count for it; what only it holds is lost whole, so the newest of that counts. An entry with a cold tail behind a system prompt that only it holds is therefore not the first to go, where ranking by last block would take it and the system prompt with it.
- The drop is listed before the admission's `share`, which needs the id.
- If the victim is the entry the hit comes from, there is no drop and no copy: the new sequence takes its place (`move`), keeps the blocks it hit, and the rest of the entry goes.

`evictions` counts blocks that left the index to make room, for cells or for a seq id. With streams the cells freed can be more than that: dropping an entry also frees its copies of blocks that others still hold.

## Admission and the wait queue

- `Scheduler.submit()` refuses what could never run: `prompt + max_new > capacity` raises `ValueError`, as before.
- The queue is bounded: `Scheduler(max_waiting=N)`. A submit that finds N sequences waiting raises `QueueFull` and counts it in `Scheduler.rejected`. The exception is the rejection handed back to the caller; the engine's existing error path already carries an exception from `submit()` to the request, so the HTTP side only has to map `QueueFull` to a status (429 or 503 with `Retry-After`).
- The bound counts the queue as it stands, including sequences that will be admitted at the very next step. A burst larger than `max_waiting` into an idle server is partly rejected even if slots are free, so `max_waiting` should be at least `max_seqs`. I considered counting only the excess over free slots and rejected it: when the budget is what holds requests back, free slots say nothing, and that is the case this phase is about.
- Head-of-line blocking is unchanged: if the head does not fit, nothing behind it is admitted.

No deadlock: `can_ever_admit` guarantees the head fits an empty budget, the cache is fully evictable, and entries can always be dropped to free a seq id, so the head is admitted at the latest when the running sequences have retired.

## Budget in tokens and bytes

`KVBudget.capacity` is in tokens (cells). `bytes_per_token` converts: `kv_bytes_per_token(n_layer, n_embd_k, n_embd_v)` is `n_layer * (n_embd_k + n_embd_v) * 2` for 16-bit keys and values, where `n_embd_k = head_dim * n_head_kv`. For Phi-4-mini that is 32 x (1024 + 1024) x 2 = 131,072 bytes, which matches the 512 MiB per 4096 cells measured in Phase 5.

`KVBudget.for_context(context_tokens, bytes_per_token, budget_mb=None)` is the constructor the engine should use: the capacity is the context's cells, or what `budget_mb` MiB hold if that is fewer. With `budget_mb=None` it reads `SLM_KV_BUDGET_MB`. That is the low-budget mode: `SLM_KV_BUDGET_MB=1024` on Phi-4-mini is 8,192 tokens, so a handful of baseline_mix requests fill it and the queue and rejection paths run on a laptop. A budget under one token is an error. kv.py reads the variable itself because `server/config.py` is not mine to edit in this branch.

`KVBudget.stats()` returns capacity, used, cached and their peaks in tokens and bytes, plus the cache's counters, for `/metrics` in Phase 7.

## Failures

The scheduler plans; the engine executes. If the engine does not get as far as the plan, the bookkeeping must not go on believing in cells that do not exist, or a later hit would share them.

- `Scheduler.cancel(seq_id, lost=True)`: the sequence's cells are gone or are not what the plan says. Nothing of it is retained, and blocks that only it held leave the index at the next step, before any admission can hit them. Lost sequences let go before the others that retire in the same step, so an intact sequence that holds the same blocks is still kept. It marks a sequence that has already finished too. The engine must pass it (1) when `llama_decode()` refuses a batch (BatchedLlama clears those sequences), and (2) when a client disconnect cuts a whole-prompt prefill short, since the plan counted the whole prompt.
- `Scheduler.context_lost()`: the engine emptied the context. Every sequence holding a slot is cancelled as lost and every entry is forgotten. No operation reports the forgotten entries: the engine has cleared their seq ids already.
- A plain cancel between steps needs no flag: the context holds exactly what the plan says.

When in doubt the engine should say `lost`: the cost is a later miss, never a wrong reply.

## What the binding replays

`StepResult.cache` lists the cache's operations of the step, in order. The engine applies them before the step's `llama_decode()`. Entries are named by the id of the sequence that left them. Which llama.cpp seq id a sequence or an entry has is the binding's to keep track of; it is not the scheduler's slot, which the next request reuses while the entry lives on.

| operation | meaning | shared buffer | streams |
|---|---|---|---|
| `("share", seq, source, tokens)` | the admitted sequence starts with a copy of the first `tokens` cells of `source`, a running sequence or an entry, which stays as it is | a free seq id; `seq_cp(src, dst, 0, tokens)` | a free seq id; `seq_cp(src, dst, -1, -1)`, `seq_rm(dst, tokens, -1)` |
| `("move", seq, entry, tokens)` | the admitted sequence takes the entry's place: its seq id and its first `tokens` cells. The entry is gone | the sequence gets the entry's seq id; `seq_rm(id, tokens, -1)` if the entry held more | the same |
| `("retain", seq, tokens)` | the retired sequence stays as an entry with its first `tokens` cells | `seq_rm(id, tokens, -1)`, keep the id | the same |
| `("trim", entry, tokens)` | the entry keeps its first `tokens` cells | `seq_rm(id, tokens, -1)` | the same |
| `("drop", entry)` | the entry is gone | `seq_rm(id, -1, -1)`, the id is free | the same |

A retired sequence with no `retain` is cleared as today, before the list is applied. Done in that order, the list never needs more than `seq_ids` seq ids at any point: a drop that frees an id for a `share` comes before it, and a `move` needs none. A `share` always comes before a later `drop` of its source (an eviction for cells can drop the entry a moment after it was copied from), so applying the list in order copies before it removes. With streams, two operations in a row can form a chain (b takes the entry a, then c is copied from b): llama.cpp queues stream copies and has to run them in that order. Operations that the advance of step t causes (with streams, an entry made redundant by a sequence that publishes the same block) are in step t's list too; applying them before the decode is safe, because they only remove a copy.

## Tests

In the style of `tests/test_scheduler.py`:

- exact traces: small workloads where every number is worked out by hand, in both layouts;
- a stand-in for llama.cpp's memory (`FakeKV` in `tests/test_kv.py`) that replays every operation and every decode. At every step of seeded random workloads: each running sequence's cells hold exactly its tokens (a hit never hands out wrong or missing cells), each entry holds exactly what the cache says, the cells really in use are at most `used + cached`, which is at most the capacity, and `cached` equals the cells only entries hold. After every single operation and decode, the seq ids in use are at most `seq_ids`;
- structure recounted from scratch at every step: pins, holders, children, parents, the one-to-one rule for entries, the counters behind `used` and `cached`, and that every sequence has published as far as it can;
- after the workload: no pins, and after `clear()` no blocks, no cells, nothing used;
- determinism: the same calls give the same trace, also under another `PYTHONHASHSEED`;
- the workloads include shared system prompts, conversations that continue an earlier reply, identical prompts in the same step, cancellations, early finishes, lost sequences, a lost context, both prefill modes and a bounded queue.

## What I need from the other agents

`server/config.py`:

- `kv_budget_mb` (`SLM_KV_BUDGET_MB`): kv.py reads the environment itself until Config has the field;
- `max_waiting` (the queue bound), the block size, and whether the prefix cache is on;
- whichever flag selects `kv_unified`, so that the engine can pass the layout.

`server/engine.py`:

- `KVBudget` now lives in `server/kv.py`. `from .scheduler import KVBudget` still works; nothing has to change until the engine wants the cache.
- Build the budget with `KVBudget.for_context(llm.n_ctx, bytes_per_token, cache=PrefixCache(block_tokens, layout, seq_ids=llm.n_seq_max))`. `bytes_per_token` needs the model's layer count and KV head sizes (`llama_model_n_layer`, `n_embd`, `n_head`, `n_head_kv`), or the context's reported KV size divided by its cells.
- On submit: one `BlockHasher(block_tokens)` per request, and `Seq(..., block_keys=hasher.feed(prompt))`. To retain replies, `seq.block_keys.extend(hasher.feed([token]))` with that same hasher as each token is sampled. A fresh hasher for the reply would give keys that name nothing.
- Per step: apply `StepResult.cache` before the decode; start a joiner's prefill at `seq.cached_tokens`, at that position; do not clear a retired sequence that has a `retain`.
- BatchedLlama needs a `share(src, dst, tokens)` and a `trim(seq, tokens)`; `clear()` is the drop. A `move` needs no call beyond a trim: it is a change in the engine's own table of who has which seq id.
- Seq ids: entries keep theirs, so a sequence's seq id can no longer be its slot. With streams, the consecutive-ids rule for running sequences has to leave entries alone (entries above, running below, for example). `PrefixCache(seq_ids=n_seq_max)` is exact: the operations never need an id more. With `n_seq_max == max_seqs` every entry is given up as soon as all slots are busy, so the cache wants ids of its own (cheap with the shared buffer, a stream each without).
- `cancel(..., lost=True)` on every error path and on a prefill cut short, `context_lost()` where the context is emptied (see Failures).
- `QueueFull` from `submit()` becomes an overload response.
- An id may not be reused while its entry lives. The engine uses the request object as the id, which is unique, but the cache then keeps that object alive as long as the entry; a small id would be better.
- Usage could report `seq.cached_tokens` (OpenAI's `prompt_tokens_details.cached_tokens`).

## To verify on llama.cpp

Nothing below was run; no model may be loaded from this branch while the benchmark runs.

1. `seq_cp` over a position range inside the shared buffer adds the seq id and copies nothing, and the cells survive `seq_rm` of the source. This is my reading of llama.cpp, not a measurement.
2. `kv_unified` gives the same replies on Phi-4-mini (`bench.batch_check --kv-unified`, open since Phase 5).
3. The shared buffer can place a batch in free cells that are not adjacent. If it needs a run of adjacent cells, a budget equal to `n_ctx` is too optimistic and needs headroom.
4. With streams: `seq_cp` of a whole stream, `seq_rm` of the tail on the copy, then decoding on both. The engine's `move()` covers copy-then-remove-source; the trimmed copy is new, and so is a copy from a stream that is itself the target of a copy queued in the same step.
5. Replies after a hit are the replies without one up to float drift. The cells were computed in other company, so near-ties can flip as in Phase 4 and 5; the check has to compare logits, not text.
6. The largest `n_seq_max` the library accepts (its `LLAMA_MAX_SEQ`).

## Not done, on purpose

- Sharing between requests admitted in the same step (see Visibility).
- Hits finer than a block, and a hit of the prompt's very last block when the prompt ends on a block boundary.
- Swapping a running sequence onto an indexed copy when it has computed a duplicate (shared buffer). It would free the duplicate's cells and let the sequence go on publishing at once instead of when the other copy is gone; it also relabels cells under a running sequence, which I would not do untested. The reviewer's brute-force count, run again on the code as it is now, puts the blocks this misses at about 0.05% of those a hit could have had (42 of 76,392 over 24,000 admissions; none with streams).
- The `current` policy with a cache.
- Anything about time: the cache has a logical clock only, and no entry expires.
- Isolation between clients. One cache serves everyone, and a hit is visible in TTFT. The server has no auth and that is a non-goal (PLAN.md).

## Cold review

Before this was called finished, a subagent that had seen none of the work reviewed this document and the code. It built its own model of the context and its own fuzzers (3,800 runs through the scheduler, 3,000 of the cache alone, a brute-force count of the hits that were possible, and 71 mutants). Its verdict on the books: no wrong cell, no budget overrun, no drifting counter, no stuck admission. Its findings, most serious first, and what was done about each:

1. **A `share` was listed before the `drop` that freed the seq id it needed.** Replayed in order, the operations of a step could need `seq_ids + 1` seq ids: with two ids, both taken by entries, a request that hit one of them produced `share` and then `drop`. The books were right at step boundaries, and the tests only looked there. In the configuration this document suggested (`seq_ids = n_seq_max = max_seqs`) it happened in 227 of the reviewer's 800 runs. Fixed: the drop comes first; a hit that reaches the end of an entry, or whose source is the entry that has to give up its id, is a `move`, which needs no id; `FakeKV` now checks the limit after every operation and decode. Tests: `test_a_seq_id_is_freed_before_the_share_that_needs_it`, `test_a_sequence_takes_the_place_of_the_entry_it_starts_from_if_that_is_the_one_to_go`, `test_the_operations_of_a_step_never_need_more_seq_ids_than_there_are`.
2. **Freeing a seq id dropped a prefix that had just been used.** The victim was the entry with the coldest last block, and the whole entry went, so a cold tail took a system prompt with it that a request had used a moment before; under pressure for cells the same state only lost the tail. Lost hits, not wrong cells, but with few spare ids this is the main way entries go. Fixed: the victim is the entry whose own blocks are coldest (see Eviction). Tests: `test_a_seq_id_is_taken_from_the_entry_whose_own_blocks_are_coldest`, `test_what_an_entry_shares_does_not_keep_its_seq_id`.
3. **A lost sequence could take an intact sequence's blocks with it.** Two sequences holding the same last block retire in one step, the intact one in the lower slot: it was released first, not kept because the other still pinned the block, and then the lost one took the blocks out of the index. Rare, and lost hits only. Fixed: lost sequences let go first. Test: `test_an_intact_sequence_is_kept_when_a_lost_one_retires_beside_it`.
4. **Five mutants that no test caught**, all of them losses of efficiency or of a metric rather than of correctness: eviction taking a block when the total is exactly the capacity; a block published one token late (the reply test's 10 + 8 tokens gave four blocks either way); with streams, an entry dropped by a sequence that fills a block the entry only passes through; only the last block stamped at a retirement; peaks not recorded at admission. Each is caught now: `test_eviction_stops_as_soon_as_the_admission_fits`, a reply of seven tokens in `test_a_reply_is_retained_when_the_engine_appends_its_keys` together with the per-step check that every sequence has published as far as it can, `test_with_streams_a_sequence_that_fills_a_block_an_entry_passes_through_leaves_the_entry`, the exact stamps in the tests of finding 2, and the peaks in `test_a_hit_always_leaves_a_prompt_token_to_decode`.
5. **Minor.** `evictions` is not the number of cells freed with streams: the wording now says what it counts (see Eviction). `clear(report=False)` could still list a drop when a trim of the same entry was waiting to be taken, which the scheduler cannot reach because it takes the operations at the end of every step: it now withdraws everything that is waiting (`test_a_cache_cleared_without_a_report_lists_nothing`). The instruction for reply keys could be read as "use a fresh hasher": reworded here and in `Seq`'s docstring.

The reviewer's general point under 4 stands in part: the seeded workloads check that the books are consistent and that every block that can be published is, but that the cache gives up no more than it must is pinned only by the exact traces.

What it tried and could not break: token-exact cells for every running sequence and entry under cancels, early finishes, lost sequences (cells cleared, cut or untouched), lost contexts, reply keys always, never or cut off, id reuse, empty and block-boundary prompts, static mode, chunked prefill and a bounded queue; pins, holders, children and the entry rule recounted; `used` and `cached` recounted and never negative; no stuck step; the plain scheduler without a cache against the Phase 5 code (2,000 seeds, identical plans and books).

After the fixes I ran its fuzzers again, with `move` added to its model of the context and the seq-id limit checked after every operation: 1,600 scheduler runs and 3,000 cache runs, no failure and no id too many; its three demonstrations no longer reproduce. Its scripts were scratch files and are not in the repository.

## Mutation tests

A mutant is one change to `server/prefix_cache.py`, `server/kv.py` or `server/scheduler.py`, made in a copy of the tree outside the repository. The three pure test files (`tests/test_prefix_cache.py`, `tests/test_kv.py`, `tests/test_scheduler.py`) are run against it and stop at the first failure. A mutant is caught if a test fails or if the run has not ended after 30 s, which is a loop that no longer terminates. Two sets, both run on the code as committed:

- **80 written by hand**, bugs of the kind one would really write: a key that does not cover the blocks before it, a lookup that ignores the limit or goes on after a miss, the wrong source for a share, an entry kept or dropped against the rule, eviction from the wrong end or in the wrong order, streams counted like the shared buffer and the other way round, a hit that covers the whole prompt, a block published a token early or late, a reservation never given back, a lost sequence retained, each of the reviewer's findings put back, the queue bound off by one. All 80 are caught.
- **627 made mechanically** from the syntax tree: every comparison, `and`/`or`, arithmetic operator, constant, `not`, condition and loop changed one at a time, and every statement deleted.

| file | mutants | fail a test | hang | pass |
|---|---|---|---|---|
| `server/prefix_cache.py` | 272 | 269 | 1 | 2 |
| `server/kv.py` | 126 | 126 | 0 | 0 |
| `server/scheduler.py` | 229 | 203 | 14 | 12 |

The scheduler's run was started a few minutes before the last change to `kv.py` and before two tests were added; `scheduler.py` itself has not changed since.

The 14 that pass change nothing a caller can see:

- 13 are flags of a dataclass: `init=False` on each of `Seq`'s ten progress fields (the mutant lets a caller pass them to the constructor), `eq=False` on `Seq` and on `Block` (the code compares them by identity anyway), `frozen=True` on `StepResult`.
- 1 is the default of `Block.stamp`, which is never read: a block is stamped when a sequence lets go of it, and only blocks that entries hold are ever ranked.

What the earlier rounds changed, before these numbers:

- Tests for what survived: arguments at their smallest (blocks of one token, one seq id, one byte per token) and the default block size; a lookup that has to stop at the first key that is missing; the books' peak at an admission; eviction that stops when the total is exactly the capacity; the step in which a block is published when its key is known early; prompts of one token and of none; `cached_tokens` of a sequence that was never admitted; an entry ranked by its own blocks and not by the ones it shares. The per-step check of the seeded workloads now also requires every sequence to have published as far as it can.
- Code that a survivor showed did nothing, removed: the flag that stopped a sequence publishing for good after a duplicate block (no test could tell it from trying again, and trying again is less code and keeps more; it is what the code does now, and a test pins it); the default of `retain` in `KVBudget.release`, which no caller used; a `del` before a block was forgotten anyway; a clamp in the hit limit that the lookup repeats.

One flaw in the harness itself, found on the way. Python's bytecode cache goes by a file's size and its modification time in whole seconds, so a mutant of the same size as the one before it, written within the same second, was run from the earlier mutant's bytecode and got its verdict. A real survivor (a block published a token early) looked caught because of it. The numbers above are from runs with the cache off (`python -B`); the earlier ones were thrown away. The scripts were scratch files and are not in the repository.

