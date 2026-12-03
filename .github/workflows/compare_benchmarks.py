"""
Compares pytest-benchmark JSON results from a base and head ref of the repo,
producing a markdown report suitable for a PR comment or job summary.

Multiple result files can be provided for each ref, in which case the lowest
median across runs is used for each benchmark. Interleaving runs of the base
and head refs and taking the best result reduces the impact of transient noise
on shared CI runners.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

MARKER = "<!-- lightworks-benchmark-comparison -->"


def load_medians(paths: list[Path]) -> dict[str, tuple[str, str, float]]:
    """
    Loads benchmark results, returning the group, name and best median time
    for each benchmark, keyed by its full name.
    """
    results: dict[str, tuple[str, str, float]] = {}
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        for bench in data["benchmarks"]:
            key = bench["fullname"]
            median = bench["stats"]["median"]
            if key in results:
                median = min(median, results[key][2])
            results[key] = (
                bench["group"] or "ungrouped",
                bench["name"],
                median,
            )
    return results


def format_time(seconds: float) -> str:
    """Formats a time in seconds with an appropriate unit."""
    for unit, scale in (("s", 1), ("ms", 1e-3), ("μs", 1e-6)):
        if seconds >= scale:
            return f"{seconds / scale:.3g} {unit}"
    return f"{seconds / 1e-9:.3g} ns"


def build_report(
    base: dict[str, tuple[str, str, float]],
    head: dict[str, tuple[str, str, float]],
    threshold: float,
    base_ref: str,
    head_ref: str,
) -> str:
    """Builds the markdown comparison report."""
    rows_by_group: dict[str, list[str]] = defaultdict(list)
    significant: list[str] = []
    n_slower = n_faster = 0

    for key in sorted(base.keys() | head.keys()):
        group, name, _ = head.get(key) or base[key]
        if key not in base:
            row = f"| `{name}` | - | {format_time(head[key][2])} | new | |"
        elif key not in head:
            row = f"| `{name}` | {format_time(base[key][2])} | - | removed | |"
        else:
            b, h = base[key][2], head[key][2]
            change = h / b - 1
            if change > threshold:
                status = "🔴 slower"
                n_slower += 1
            elif change < -threshold:
                status = "🟢 faster"
                n_faster += 1
            else:
                status = ""
            row = (
                f"| `{name}` | {format_time(b)} | {format_time(h)} | "
                f"{change:+.1%} | {status} |"
            )
            if status:
                significant.append(
                    row.replace(f"`{name}`", f"`{group}: {name}`")
                )
        rows_by_group[group].append(row)

    header = "| Benchmark | Base | Head | Change | |\n|---|--:|--:|--:|---|"
    lines = [
        MARKER,
        "## Benchmark comparison",
        "",
        (
            f"Comparing `{head_ref}` against base `{base_ref}`, using the best "
            "median time from interleaved runs on the same runner. Changes "
            f"beyond ±{threshold:.0%} are highlighted."
        ),
        "",
    ]
    if significant:
        lines += [
            f"**{n_slower} slower, {n_faster} faster.**",
            "",
            header,
            *significant,
            "",
        ]
    else:
        lines += ["**No significant changes.**", ""]

    lines += ["<details><summary>All results</summary>", ""]
    for group in sorted(rows_by_group):
        lines += [f"#### {group}", "", header, *rows_by_group[group], ""]
    lines += [
        "</details>",
        "",
        (
            "_Timings come from shared GitHub runners, so small changes may be "
            "noise. Re-run the workflow to confirm a borderline result._"
        ),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Parses arguments and writes the comparison report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", nargs="+", type=Path, required=True)
    parser.add_argument("--head", nargs="+", type=Path, required=True)
    parser.add_argument("--base-ref", default="base")
    parser.add_argument("--head-ref", default="head")
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = build_report(
        load_medians(args.base),
        load_medians(args.head),
        args.threshold,
        args.base_ref,
        args.head_ref,
    )
    args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
