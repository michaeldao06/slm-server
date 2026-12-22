"""Loadgen results side by side: the same workload under different server modes.

    python -m bench.compare --out phase5 \
        --group "8 clients (baseline_mix)" sequential=flash_attn static=phase5_c8_static continuous=phase5_c8_continuous \
        --group "16 clients (baseline_mix_c16)" sequential=phase5_c16_sequential static=phase5_c16_static continuous=phase5_c16_continuous

Each --group is a label followed by mode=result pairs, where result names a
bench/results/<result>.json written by bench.loadgen. Prints one markdown
table per group and, with --out, writes bench/results/<out>.money.svg:
aggregate throughput, p99 latency of the short requests and median time to
first token, by mode. An existing chart is never overwritten. A result whose
status says it is not complete is refused; one without a status is from before
the field, when a result was written only once it was complete.

Headline numbers are the per-metric medians over a result's runs. "Short
requests" are those with the scenario's smallest max_tokens, and their
percentiles are taken over all runs pooled, as in the loadgen reports. So are
the rows per bucket, which give the p50 and max of the requests' longest token
gaps. A number a result did not record reads "n/a".

As in the loadgen reports, a p99 over fewer than 100 distinct requests is the
largest value under another name, so it is shown and labelled as the maximum,
for every mode of the row if any of them falls short.
"""

import argparse
import json
import statistics
import sys

from . import stats
from .loadgen import RESULTS_DIR

ROWS = [
    ("Aggregate throughput (tok/s)", "throughput_tok_s", "{:.1f}"),
    ("TTFT p50 (s)", "ttft_s_p50", "{:.2f}"),
    ("TTFT p99 (s)", "ttft_s_p99", "{:.2f}"),
    ("Latency p50 (s)", "latency_s_p50", "{:.2f}"),
    ("Latency p99 (s)", "latency_s_p99", "{:.2f}"),
    ("Short requests: TTFT p50 (s)", "short_ttft_s_p50", "{:.2f}"),
    ("Short requests: latency p50 (s)", "short_latency_s_p50", "{:.2f}"),
    ("Short requests: latency p99 (s)", "short_latency_s_p99", "{:.2f}"),
    ("Per-request decode tok/s, p50", "decode_tok_s_p50", "{:.1f}"),
    ("Longest token gap per request, p50 (s)", "max_gap_s_p50", "{:.3f}"),
    ("Longest token gap per request, max (s)", "max_gap_s_max", "{:.3f}"),
    ("Wall time of a run (s)", "wall_s", "{:.1f}"),
    ('Ended with finish_reason "length"', "finish_length_frac", "{:.0%}"),
    ("Errors", "errors", "{:.0f}"),
]
# The p99 numbers, and the count of distinct requests each is taken over.
P99_COUNTS = {"ttft_s_p99": "run_requests", "latency_s_p99": "run_requests", "short_latency_s_p99": "short_requests"}
CHART = [
    ("Aggregate throughput", "tok/s, higher is better", "throughput_tok_s", "{:.1f}"),
    ("Short requests: p99 latency", "seconds, lower is better", "short_latency_s_p99", "{:.1f} s"),
    ("Time to first token, p50", "seconds, lower is better", "ttft_s_p50", "{:.1f} s"),
]


class PartialResult(ValueError):
    """A result from a command that did not finish all its runs."""


def load(name: str) -> dict:
    """The numbers of one loadgen result that the comparison uses."""
    raw = json.loads((RESULTS_DIR / f"{name}.json").read_text())
    status = raw.get("status", "complete")
    if status != "complete":
        raise PartialResult(f"{name}.json is a partial result (status: {status}): not comparing it")
    summaries = [run["summary"] for run in raw["runs"]]
    numbers = stats.median_summary(summaries)
    pooled = [r for run in raw["runs"] for r in run["requests"]]
    short = stats.breakdown(pooled, "max_tokens")[0]
    # From the records: results from before the summaries had a maximum still have them.
    for key in ("ttft_s", "latency_s"):
        tops = [max((r[key] for r in run["requests"] if r["error"] is None and r[key] is not None), default=None) for run in raw["runs"]]
        numbers[f"{key}_max"] = None if None in tops else statistics.median(tops)
    numbers.update(
        run_requests=min(stats.distinct_requests(run["requests"]) for run in raw["runs"]),
        short_requests=short["distinct_requests"],
        short_latency_s_max=short["latency_s_max"],
        short_max_tokens=short["max_tokens"],
        short_ttft_s_p50=short["ttft_s_p50"],
        short_latency_s_p50=short["latency_s_p50"],
        short_latency_s_p99=short["latency_s_p99"],
        runs=len(summaries),
        result=name,
        gap_buckets=stats.gap_buckets(pooled),
    )
    return numbers


def _cell(value, fmt: str) -> str:
    return "n/a" if value is None else fmt.format(value)


def _bucket_gaps(numbers: dict, key: str, bucket: str) -> str:
    gaps = numbers["gap_buckets"][key].get(bucket, {})
    if gaps.get("p50") is None:
        return "n/a"
    return f"{gaps['p50']:.3f} / {gaps['max']:.3f}"


def _shown(label: str, key: str, results: list[dict]) -> tuple[str, str]:
    """(label, key) of a number as `results` can show it side by side."""
    count = P99_COUNTS.get(key)
    if count is None or min(numbers[count] for numbers in results) >= stats.MIN_REQUESTS_FOR_P99:
        return label, key
    return label.replace("p99", "max"), key.replace("p99", "max")


def table(modes: dict[str, dict]) -> str:
    rows = []
    for label, key, fmt in ROWS:
        shown, key_shown = _shown(label, key, list(modes.values()))
        note = " (n < 100: no p99)" if key_shown != key else ""
        rows.append([shown + note] + [_cell(numbers.get(key_shown), fmt) for numbers in modes.values()])
    for key in ("max_tokens", "prompt_words"):
        for bucket in sorted({b for numbers in modes.values() for b in numbers["gap_buckets"][key]}, key=int):
            rows.append(
                [f"Longest token gap p50 / max (s), {key} {bucket}"]
                + [_bucket_gaps(numbers, key, bucket) for numbers in modes.values()]
            )
    rows.append(["Runs (result)"] + [f"{numbers['runs']} (`{numbers['result']}`)" for numbers in modes.values()])
    return stats.markdown_table(["metric"] + list(modes), rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare loadgen results of one workload across server modes.")
    ap.add_argument("--group", nargs="+", action="append", required=True, metavar="LABEL_OR_MODE=RESULT", help="a label, then mode=result pairs")
    ap.add_argument("--out", help="name of the chart under bench/results/ (<out>.money.svg)")
    ap.add_argument("--title", default="Sequential, static and continuous batching on one mixed workload")
    args = ap.parse_args()

    target = args.out and RESULTS_DIR / f"{args.out}.money.svg"
    if target and target.exists():
        print(f"refusing to overwrite {target}: results are append-only", file=sys.stderr)
        return 2

    try:  # everything is read before anything is printed
        groups = [
            (label, {mode: load(result) for mode, result in (pair.split("=", 1) for pair in pairs)})
            for label, *pairs in args.group
        ]
    except PartialResult as exc:
        print(exc, file=sys.stderr)
        return 2
    for label, modes in groups:
        print(f"### {label}\n\n{table(modes)}\n")

    series = list(groups[0][1])
    if any(list(modes) != series for _, modes in groups):
        ap.error("every group needs the same modes in the same order")
    every = [numbers for _, modes in groups for numbers in modes.values()]
    runs = "/".join(map(str, sorted({numbers["runs"] for numbers in every})))
    shortest = "/".join(map(str, sorted({numbers["short_max_tokens"] for numbers in every})))
    columns = []
    for header, note, key, fmt in CHART:
        header, key = _shown(header, key, every)
        columns.append((header, note, key, fmt))
    svg = stats.comparison_chart_svg(
        args.title,
        f"Median of {runs} runs; short requests are those with max_tokens {shortest}, all runs pooled",
        series,
        [(header, note, fmt) for header, note, _, fmt in columns],
        [(label, [[modes[mode][key] for _, _, key, _ in columns] for mode in series]) for label, modes in groups],
    )
    if target:
        target.write_text(svg)
        print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
