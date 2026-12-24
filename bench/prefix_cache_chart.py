"""Draws bench/results/prefix_cache.svg: the GPU night's runs with the prefix cache off and on.

    python -m bench.prefix_cache_chart

Every bar is the median of the three measurements in bench/results/gpu_night/<job>/.
"""

import json
import sys
from pathlib import Path
from statistics import median

from . import stats
from .loadgen import RESULTS_DIR

JOBS = {
    "shared_prompt_c1": "Same opening, 1 client",
    "shared_prompt_c8": "Same opening, 8 clients",
    "baseline_mix": "Nothing shared, 8 clients",
}
COLUMNS = [
    ("Wait for the first word", "median, seconds; lower is better", "{:.2f}"),
    ("Total speed", "tokens per second; higher is better", "{:.1f}"),
    ("Slowest short request", "seconds; lower is better", "{:.2f}"),
]


def measured(run: dict) -> tuple[float, float, float]:
    """The three columns for one measurement: as bench.gpu_night's summary has them."""
    shortest = min(r["max_tokens"] for r in run["requests"])
    slowest = max(r["latency_s"] for r in run["requests"] if r["max_tokens"] == shortest)
    return run["summary"]["ttft_s_p50"], run["summary"]["throughput_tok_s"], slowest


def medians(job: str, variant: str, folder: Path) -> list[float]:
    found = sorted((folder / job).glob(f"*/{variant}-r?.json"))
    if len(found) != 3 or len({path.parent for path in found}) != 1:
        raise SystemExit(f"{folder / job}: expected 3 results of '{variant}' in one folder, found {len(found)}")
    return [median(column) for column in zip(*(measured(json.loads(path.read_text())["run"]) for path in found))]


def chart(folder: Path) -> str:
    return stats.comparison_chart_svg(
        "Prefix cache off and on",
        "Phi-4-mini Q4_K_M on an M3 Pro, continuous batching, median of 3 runs. Same opening: about 1,000 shared tokens",
        ["cache off", "cache on"],
        COLUMNS,
        [(label, [medians(job, variant, folder) for variant in ("off", "on")]) for job, label in JOBS.items()],
    )


def main() -> int:
    target = RESULTS_DIR / "prefix_cache.svg"
    target.write_text(chart(RESULTS_DIR / "gpu_night"))
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
