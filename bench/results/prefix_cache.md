# Prefix cache: off and on

![Wait for the first word, total speed and slowest short request with the prefix cache off and on](prefix_cache.svg)

GPU night of 2026-12-24, commit f63c1b6: Phi-4-mini Q4_K_M, M3 Pro, AC power, continuous batching with 8 slots, a stream per sequence, 4 cache entries. Every number is the median of three measurements, off and on alternating, each on a server started for it. The three agree within 0.5%, except median TTFT, within 4%, and the 0.02 s pauses. No errors, nothing swapped out.

| workload | cache | median TTFT (s) | tok/s | slowest short request (s) | median 128-token request (s) | longest pause between two tokens (s) |
|---|---|---:|---:|---:|---:|---:|
| same opening, 1 client | off | 2.01 | 21.4 | 2.83 | 4.78 | 0.02 |
| | on | 0.40 | 38.2 | 1.24 | 3.14 | 0.02 |
| same opening, 8 clients | off | 4.13 | 23.3 | 20.45 | 42.35 | 14.0 |
| | on | 0.71 | 45.5 | 7.12 | 22.17 | 2.3 |
| nothing shared, 8 clients | off | 1.25 | 37.0 | 17.01 | 28.06 | 11.7 |
| | on | 1.31 | 37.2 | 16.98 | 27.83 | 11.7 |

"Same opening" is `shared_system_prompt.json`: one system prompt of about 1,000 tokens before every question. 960 prompt tokens of each request came from the cache. "Nothing shared" is `baseline_mix.json`.

**The 0.40 s is the middle of two groups.** The questions have about 50 or about 200 words. With 1 client the short ones, 87 tokens left to read, started after 0.24 s and the long ones, 247 tokens left, after 0.53 s. So is the 19.8% below: it is 12.8% for the short questions and 24.7% for the long ones.

**What it costs when nothing is shared:** no throughput, and 0.06 s (5%) on the median wait for the first token. That is the difference between the two medians in the table; request by request the median is 0.03 s, and 45 of the 48 start later. The gate did not ask about that wait. In memory it costs 6.5 GiB of KV cache against 4.

**Overload:** 64 requests from 32 clients against a 1 GiB KV budget and a queue of 8, six times. 77 requests completed, 307 got a clean 503, none ended any other way, and the server survived every burst. All 307 were refused because the queue was full, not by the budget.

**Not every refusal was quick:** 115 of the 307 refusals took over 11 s, all in the first burst after startup. The other 192 took under 0.03 s. The gate counts outcomes and did not ask how long a refusal takes. The cause was a scan of the vocabulary that every request of the first burst did for itself ([code review 3](../../docs/code-review-2026-12-24.md), finding 1). It is done once now, while the model loads. The same six bursts after that change: 96 completed, 288 clean 503s, the slowest after 0.06 s (NOTES.md, 2026-12-24). The other numbers on this page are from before it.

## The gate, set before measuring

| clause | measured | |
|---|---:|---|
| 1 client: median TTFT with the cache at most 25% of without | 19.8% | pass |
| 8 clients, same opening: throughput at least 1.5x | 1.95x | pass |
| nothing shared: throughput no more than 2% lower | 0.7% higher | pass |
| nothing shared: slowest short request no more than 10% worse | 0.2% better | pass |
| overload: every request completes or gets a clean 503, and the server survives | 77 + 307 of 384 | pass |

Correctness is not a clause of the gate. It was checked apart, before the night: replies differ from those without the cache only at near-ties (`bench/prefix_cache_check.py`; NOTES.md, 2026-12-24). That was at 5ed01b2, before tool calls were merged, with 4 slots, 2 entries, 2,048 tokens of context and greedy sampling. The check was not repeated at f63c1b6 or with the settings measured here, and its output is only in NOTES.md.

Raw data and the runner's own summary are in [gpu_night/](gpu_night/). Redraw the chart with `python -m bench.prefix_cache_chart`.
