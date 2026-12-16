"""Aggregation and report formatting for loadgen results. Pure functions, no I/O."""

import math
import statistics
from html import escape


def percentile(values: list[float], p: float) -> float | None:
    """Linear interpolation between closest ranks (numpy's default method)."""
    xs = sorted(values)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _values(records: list[dict], key: str) -> list[float]:
    return [r[key] for r in records if r[key] is not None]


def _fraction(records: list[dict], finish_reason: str) -> float | None:
    if not records:
        return None
    return sum(r["finish_reason"] == finish_reason for r in records) / len(records)


def summarize(records: list[dict], wall_s: float) -> dict:
    """Aggregates for one run. Throughput is output tokens as reported by the
    server's usage (not a count of stream deltas) over the measured wall time."""
    ok = [r for r in records if r["error"] is None]
    output_tokens = sum(r["completion_tokens"] for r in ok)
    summary = {
        "requests": len(records),
        "errors": len(records) - len(ok),
        "wall_s": wall_s,
        "output_tokens": output_tokens,
        "throughput_tok_s": output_tokens / wall_s,
        "requests_per_s": len(ok) / wall_s,
        "decode_tok_s_p50": percentile(_values(ok, "decode_tok_s"), 50),
        "finish_length_frac": _fraction(ok, "length"),
        "finish_stop_frac": _fraction(ok, "stop"),
    }
    for key in ("ttft_s", "latency_s"):
        for p in (50, 95, 99):
            summary[f"{key}_p{p}"] = percentile(_values(ok, key), p)
    return summary


def median_summary(summaries: list[dict]) -> dict:
    """Per-metric median across runs."""
    return {
        key: statistics.median(s[key] for s in summaries)
        for key in summaries[0]
        if all(s[key] is not None for s in summaries)
    }


def breakdown(records: list[dict], key: str) -> list[dict]:
    """Per-bucket stats for successful requests, grouped by a request field."""
    ok = [r for r in records if r["error"] is None]
    rows = []
    for value in sorted({r[key] for r in ok}):
        group = [r for r in ok if r[key] == value]
        rows.append(
            {
                key: value,
                "requests": len(group),
                "prompt_tokens_mean": statistics.mean(r["prompt_tokens"] for r in group),
                "completion_tokens_mean": statistics.mean(r["completion_tokens"] for r in group),
                "ttft_s_p50": percentile(_values(group, "ttft_s"), 50),
                "latency_s_p50": percentile(_values(group, "latency_s"), 50),
                "latency_s_p99": percentile(_values(group, "latency_s"), 99),
                "finish_length_frac": _fraction(group, "length"),
            }
        )
    return rows


HEADLINE = [
    ("throughput_tok_s", "Aggregate throughput (tok/s)", "{:.1f}"),
    ("requests_per_s", "Requests/s", "{:.3f}"),
    ("ttft_s_p50", "TTFT p50 (s)", "{:.2f}"),
    ("ttft_s_p95", "TTFT p95 (s)", "{:.2f}"),
    ("ttft_s_p99", "TTFT p99 (s)", "{:.2f}"),
    ("latency_s_p50", "Latency p50 (s)", "{:.2f}"),
    ("latency_s_p95", "Latency p95 (s)", "{:.2f}"),
    ("latency_s_p99", "Latency p99 (s)", "{:.2f}"),
    ("decode_tok_s_p50", "Per-request decode tok/s, p50", "{:.1f}"),
    ("output_tokens", "Output tokens", "{:.0f}"),
    ("wall_s", "Wall time (s)", "{:.1f}"),
    ("finish_length_frac", 'Ended with finish_reason "length"', "{:.0%}"),
    ("finish_stop_frac", 'Ended with finish_reason "stop"', "{:.0%}"),
    ("errors", "Errors", "{:.0f}"),
]

BREAKDOWN = [
    ("requests", "requests", "{:.0f}"),
    ("prompt_tokens_mean", "mean prompt tokens", "{:.0f}"),
    ("completion_tokens_mean", "mean output tokens", "{:.1f}"),
    ("ttft_s_p50", "TTFT p50 (s)", "{:.2f}"),
    ("latency_s_p50", "latency p50 (s)", "{:.2f}"),
    ("latency_s_p99", "latency p99 (s)", "{:.2f}"),
    ("finish_length_frac", '"length"', "{:.0%}"),
]


def _fmt(value, fmt: str) -> str:
    return "n/a" if value is None else fmt.format(value)


def headline_rows(summaries: list[dict]) -> tuple[list[str], list[list[str]]]:
    """Header and rows: one column per run, preceded by the median when there
    is more than one run."""
    if len(summaries) == 1:
        header = ["metric", "value"]
        columns = summaries
    else:
        header = ["metric", f"median of {len(summaries)}"] + [f"run {i + 1}" for i in range(len(summaries))]
        columns = [median_summary(summaries)] + summaries
    rows = [[label] + [_fmt(c.get(key), fmt) for c in columns] for key, label, fmt in HEADLINE]
    return header, rows


def breakdown_rows(records: list[dict], key: str, label: str) -> tuple[list[str], list[list[str]]]:
    header = [label] + [name for _, name, _ in BREAKDOWN]
    rows = [[str(b[key])] + [_fmt(b[k], fmt) for k, _, fmt in BREAKDOWN] for b in breakdown(records, key)]
    return header, rows


def text_table(header: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(row[i]) for row in [header] + rows) for i in range(len(header))]

    def line(row: list[str]) -> str:
        return "  ".join(cell.ljust(w) if i == 0 else cell.rjust(w) for i, (cell, w) in enumerate(zip(row, widths)))

    return "\n".join([line(header), "  ".join("-" * w for w in widths)] + [line(r) for r in rows])


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    def line(row: list[str]) -> str:
        return "| " + " | ".join(row) + " |"

    return "\n".join([line(header), "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"] + [line(r) for r in rows])


# Charts: static SVGs on a white surface.

_FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
_TEXT = "#191919"
_TEXT_SECONDARY = "#666666"
_GRID = "#e3e3e3"
_SERIES = "#257de0"
# For charts that compare series: the three hues that stay apart in every pairing.
# The second and third are light on white, so every mark they colour carries a text label.
_CATEGORICAL = (_SERIES, "#f47230", "#00b894")


def _svg(width: int, height: int, title: str, subtitle: str, body: list[str]) -> str:
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" font-family="{_FONT}" role="img" aria-label="{escape(title, quote=True)}">',
            f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
            f'<text x="16" y="26" font-size="14" font-weight="600" fill="{_TEXT}">{escape(title)}</text>',
            f'<text x="16" y="44" font-size="12" fill="{_TEXT_SECONDARY}">{escape(subtitle)}</text>',
            *body,
            "</svg>",
        ]
    ) + "\n"


def _nice_ticks(top: float, target: int = 4) -> list[float]:
    """Round tick values from 0 up to at least `top`."""
    raw = top / target
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw)
    return [step * i for i in range(math.ceil(top / step) + 1)]


def _tick_label(value: float) -> str:
    return f"{value:g}"


def bar_chart_svg(title: str, subtitle: str, rows: list[tuple[str, float]], value_fmt: str) -> str:
    """Horizontal bars from one baseline, each labelled with its value."""
    width, label_w, top, band, thick, r = 640, 150, 64, 40, 20, 4
    x0 = 16 + label_w
    scale = (width - x0 - 90) / max(value for _, value in rows)
    height = top + band * len(rows) + 16
    body = [f'<line x1="{x0}" y1="{top - 4}" x2="{x0}" y2="{height - 12}" stroke="{_GRID}" stroke-width="1"/>']
    for i, (label, value) in enumerate(rows):
        y = top + band * i + (band - thick) / 2
        w = max(value * scale, r)
        mid = y + thick / 2 + 4
        body += [
            f'<text x="{x0 - 10}" y="{mid}" font-size="12" text-anchor="end" fill="{_TEXT}">{escape(label)}</text>',
            f'<path d="M{x0},{y} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{thick - 2 * r} '
            f'a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z" fill="{_SERIES}"/>',
            f'<text x="{x0 + w + 8:.1f}" y="{mid}" font-size="12" fill="{_TEXT}">{value_fmt.format(value)}</text>',
        ]
    return _svg(width, height, title, subtitle, body)


def sorted_curve_svg(title: str, subtitle: str, values: list[float], unit: str, marks: tuple[int, ...] = (50, 99)) -> str:
    """Every value, sorted, against its percentile rank; a few percentiles labelled."""
    width, height = 640, 320
    left, right, top, bottom = 56, 24, 64, 44
    xs = sorted(values)
    ticks = _nice_ticks(xs[-1])
    plot_w, plot_h = width - left - right, height - top - bottom

    def px(rank: float) -> float:
        return left + plot_w * rank / 100

    def py(value: float) -> float:
        return top + plot_h * (1 - value / ticks[-1])

    body = []
    for tick in ticks:
        body += [
            f'<line x1="{left}" y1="{py(tick):.1f}" x2="{width - right}" y2="{py(tick):.1f}" stroke="{_GRID}" stroke-width="1"/>',
            f'<text x="{left - 8}" y="{py(tick) + 4:.1f}" font-size="11" text-anchor="end" fill="{_TEXT_SECONDARY}">{_tick_label(tick)}</text>',
        ]
    for rank in (0, 25, 50, 75, 100):
        body.append(
            f'<text x="{px(rank):.1f}" y="{height - bottom + 18}" font-size="11" text-anchor="middle" fill="{_TEXT_SECONDARY}">{rank}</text>'
        )
    body.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 8}" font-size="11" text-anchor="middle" fill="{_TEXT_SECONDARY}">percentile of requests</text>'
    )
    last = max(len(xs) - 1, 1)
    points = " ".join(f"{px(100 * i / last):.1f},{py(v):.1f}" for i, v in enumerate(xs))
    body.append(
        f'<polyline points="{points}" fill="none" stroke="{_SERIES}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
    )
    for p in marks:
        value = percentile(xs, p)
        x, y = px(p), py(value)
        body += [
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{_SERIES}" stroke="#ffffff" stroke-width="2"/>',
            f'<text x="{x - 10:.1f}" y="{y - 10:.1f}" font-size="12" text-anchor="end" fill="{_TEXT}">p{p}: {value:.1f} {escape(unit)}</text>',
        ]
    return _svg(width, height, title, subtitle, body)


def line_chart_svg(
    title: str,
    subtitle: str,
    points: list[tuple[float, float]],
    x_label: str,
    value_fmt: str,
    reference: tuple[float, str] | None = None,
) -> str:
    """Values against a numeric x that grows by factors: x on a log scale
    with a tick at every point, y linear from zero, a marker on every point
    and a value label on the first and last.

    `reference` is (slope, label): the dashed curve y = slope * x, which
    bends upward on this x axis, cut off where it leaves the plot.
    """
    width, height = 640, 372
    left, right, top, bottom = 56, 96, 76, 48
    plot_w, plot_h = width - left - right, height - top - bottom
    inset = 16  # keeps the first marker clear of the y-axis labels
    x_min, x_max = min(x for x, _ in points), max(x for x, _ in points)
    octaves = math.log2(x_max / x_min) or 1.0
    ticks = _nice_ticks(max(y for _, y in points))
    y_max = ticks[-1]

    def px(x: float) -> float:
        return left + inset + (plot_w - inset) * math.log2(x / x_min) / octaves

    def py(y: float) -> float:
        return top + plot_h * (1 - y / y_max)

    body = []
    for tick in ticks:
        body += [
            f'<line x1="{left}" y1="{py(tick):.1f}" x2="{width - right}" y2="{py(tick):.1f}" stroke="{_GRID}" stroke-width="1"/>',
            f'<text x="{left - 8}" y="{py(tick) + 4:.1f}" font-size="11" text-anchor="end" fill="{_TEXT_SECONDARY}">{_tick_label(tick)}</text>',
        ]
    label_end = -math.inf
    for x, _ in points:
        label = _tick_label(x)
        half = 3.2 * len(label)  # about half the label's width at this font size
        if px(x) - half < label_end + 4:
            continue  # it would run into the previous label
        label_end = px(x) + half
        body.append(
            f'<text x="{px(x):.1f}" y="{height - bottom + 18}" font-size="11" text-anchor="middle" fill="{_TEXT_SECONDARY}">{label}</text>'
        )
    body.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 8}" font-size="11" text-anchor="middle" fill="{_TEXT_SECONDARY}">{escape(x_label)}</text>'
    )
    if reference:
        slope, label = reference
        x_end = min(x_max, y_max / slope)
        if x_end < x_max:  # the curve leaves through the top: label it above the plot
            anchor, label_x, label_y = "start", px(x_end) + 6, top - 6
        else:  # it ends at the right edge: label it left of the end, where the curve is lower
            anchor, label_x, label_y = "end", px(x_end) - 10, py(slope * x_end) - 8
        curve = [x_min * (x_end / x_min) ** (i / 32) for i in range(33)]
        dashed = " ".join(f"{px(x):.1f},{py(slope * x):.1f}" for x in curve)
        body += [
            f'<polyline points="{dashed}" fill="none" stroke="{_TEXT_SECONDARY}" stroke-width="1" stroke-dasharray="4 4"/>',
            f'<text x="{label_x:.1f}" y="{label_y:.1f}" font-size="12" text-anchor="{anchor}" fill="{_TEXT_SECONDARY}">{escape(label)}</text>',
        ]
    path = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in points)
    body.append(
        f'<polyline points="{path}" fill="none" stroke="{_SERIES}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
    )
    for x, y in points:
        body.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="5" fill="{_SERIES}" stroke="#ffffff" stroke-width="2"/>')
    (x0, y0), (x1, y1) = points[0], points[-1]
    first_label_y = min(py(y0) + 18, top + plot_h - 6)  # below the first point, but inside the plot
    body += [
        f'<text x="{px(x0) + 10:.1f}" y="{first_label_y:.1f}" font-size="12" fill="{_TEXT}">{value_fmt.format(y0)}</text>',
        f'<text x="{px(x1) + 10:.1f}" y="{py(y1) + 4:.1f}" font-size="12" fill="{_TEXT}">{value_fmt.format(y1)}</text>',
    ]
    return _svg(width, height, title, subtitle, body)


def comparison_chart_svg(
    title: str,
    subtitle: str,
    series: list[str],
    columns: list[tuple[str, str, str]],
    blocks: list[tuple[str, list[list[float | None]]]],
) -> str:
    """Small multiples: one column of horizontal bars per metric, one row per
    series within each block.

    `series` names the rows of every block, at most three. `columns` is
    (header, note under it, value format) per metric. `blocks` is (label,
    values[series][column]). A metric keeps one scale down all blocks, so
    bars compare across blocks but never across columns; a missing value
    leaves its row empty.
    """
    if len(series) > len(_CATEGORICAL):
        raise ValueError(f"at most {len(_CATEGORICAL)} series, got {len(series)}")
    label_w, col_w, bar_max, band, thick, r = 132, 206, 128, 26, 16, 4
    width = 16 + label_w + col_w * len(columns) + 8
    head = 100  # y of the first block's label
    block_h = 24 + band * len(series) + 14
    height = head + block_h * len(blocks) + 4
    tops = [max(v[c] for _, rows in blocks for v in rows if v[c] is not None) for c in range(len(columns))]
    body = []
    for c, (header, note, _) in enumerate(columns):
        x0 = 16 + label_w + col_w * c
        body += [
            f'<text x="{x0}" y="72" font-size="12" font-weight="600" fill="{_TEXT}">{escape(header)}</text>',
            f'<text x="{x0}" y="88" font-size="11" fill="{_TEXT_SECONDARY}">{escape(note)}</text>',
        ]
    for b, (label, rows) in enumerate(blocks):
        y_block = head + block_h * b
        body.append(f'<text x="16" y="{y_block + 12}" font-size="12" font-weight="600" fill="{_TEXT}">{escape(label)}</text>')
        y_rows = y_block + 24
        for c in range(len(columns)):
            x0 = 16 + label_w + col_w * c
            body.append(
                f'<line x1="{x0}" y1="{y_rows - 2}" x2="{x0}" y2="{y_rows + band * len(series) + 2}" stroke="{_GRID}" stroke-width="1"/>'
            )
        for s, name in enumerate(series):
            y = y_rows + band * s + (band - thick) / 2
            mid = y + thick / 2 + 4
            body.append(f'<text x="28" y="{mid}" font-size="12" fill="{_TEXT}">{escape(name)}</text>')
            for c, (_, _, value_fmt) in enumerate(columns):
                value = rows[s][c]
                if value is None:
                    continue
                x0 = 16 + label_w + col_w * c
                w = max(value / tops[c] * bar_max, r)
                body += [
                    f'<path d="M{x0},{y} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{thick - 2 * r} '
                    f'a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z" fill="{_CATEGORICAL[s]}"/>',
                    f'<text x="{x0 + w + 6:.1f}" y="{mid}" font-size="12" fill="{_TEXT}">{value_fmt.format(value)}</text>',
                ]
    return _svg(width, height, title, subtitle, body)
