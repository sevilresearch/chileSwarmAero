"""Analyze the matched failure-timing sensitivity experiment."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "logs" / "failure_timing_results.csv"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "logs" / "failure_timing_statistical_results.csv"
)
DEFAULT_TIMING_SUMMARY = (
    PROJECT_ROOT / "logs" / "failure_timing_overall_summary.csv"
)
DEFAULT_REPORT_SUMMARY = (
    PROJECT_ROOT / "logs" / "failure_timing_report_summary.txt"
)
DEFAULT_FIGURE = PROJECT_ROOT / "logs" / "failure_timing_coverage.png"
DEFAULT_IDENTITY_FIGURE = (
    PROJECT_ROOT / "logs" / "failure_timing_by_drone.png"
)

PAIR_FIELDS = (
    "trial",
    "seed",
    "task_mode",
    "obstacle_rate",
    "rows",
    "columns",
    "drone_count",
    "failure_timing",
    "configured_failed_drone",
    "failure_threshold_cells",
)
TIMING_ORDER = {"early": 0, "middle": 1, "late": 2}


def read_rows(path: Path = DEFAULT_INPUT) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _as_bool(value: str) -> bool:
    return value.strip().lower() == "true"


def pair_rows(
        rows: list[dict[str, str]],
) -> dict[tuple[str, int], list[tuple[dict[str, str], dict[str, str]]]]:
    """Match LP and PCP using every controlled experiment field."""
    indexed: dict[tuple[str, ...], dict[str, dict[str, str]]] = {}
    for row in rows:
        key = tuple(row[field] for field in PAIR_FIELDS)
        indexed.setdefault(key, {})[row["planner"]] = row

    paired: dict[
        tuple[str, int],
        list[tuple[dict[str, str], dict[str, str]]],
    ] = {}
    incomplete = []
    for key, planners in indexed.items():
        if "LPPlanner" not in planners or "PCPPlanner" not in planners:
            incomplete.append(key)
            continue
        lp = planners["LPPlanner"]
        pcp = planners["PCPPlanner"]
        group = (
            lp["failure_timing"],
            int(lp["configured_failed_drone"]),
        )
        paired.setdefault(group, []).append((lp, pcp))

    if incomplete:
        raise ValueError(
            f"Found {len(incomplete)} conditions without both planners."
        )
    if not paired:
        raise ValueError("No matched LP/PCP pairs were found.")
    return paired


def _exact_two_sided_binomial(successes: int, trials: int) -> float | None:
    if trials == 0:
        return None
    tail = min(successes, trials - successes)
    probability = sum(
        math.comb(trials, index) for index in range(tail + 1)
    ) / (2 ** trials)
    return min(1.0, 2.0 * probability)


def _paired_continuous(
        pairs: list[tuple[dict[str, str], dict[str, str]]],
        metric: str,
) -> dict[str, float | int | None]:
    lp_values = [float(lp[metric]) for lp, _ in pairs]
    pcp_values = [float(pcp[metric]) for _, pcp in pairs]
    differences = [
        lp_value - pcp_value
        for lp_value, pcp_value in zip(lp_values, pcp_values)
    ]
    nonzero = [
        value for value in differences
        if not math.isclose(value, 0.0, abs_tol=1e-12)
    ]
    positives = sum(value > 0 for value in nonzero)
    negatives = sum(value < 0 for value in nonzero)
    mean_difference = statistics.fmean(differences)
    if len(differences) > 1:
        standard_deviation = statistics.stdev(differences)
        margin = 1.96 * standard_deviation / math.sqrt(len(differences))
        ci_low = mean_difference - margin
        ci_high = mean_difference + margin
        cohens_dz = (
            mean_difference / standard_deviation
            if standard_deviation > 0 else None
        )
    else:
        ci_low = None
        ci_high = None
        cohens_dz = None
    return {
        "pairs": len(pairs),
        "nonzero_pairs": len(nonzero),
        "lp_mean": statistics.fmean(lp_values),
        "pcp_mean": statistics.fmean(pcp_values),
        "mean_difference": mean_difference,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "cohens_dz": cohens_dz,
        "direction_effect": (
            (positives - negatives) / len(nonzero)
            if nonzero else None
        ),
        "raw_p": _exact_two_sided_binomial(positives, len(nonzero)),
    }


def _paired_completion(
        pairs: list[tuple[dict[str, str], dict[str, str]]],
) -> dict[str, float | int | None]:
    lp_values = [_as_bool(lp["completed"]) for lp, _ in pairs]
    pcp_values = [_as_bool(pcp["completed"]) for _, pcp in pairs]
    lp_only = sum(lp and not pcp for lp, pcp in zip(lp_values, pcp_values))
    pcp_only = sum(pcp and not lp for lp, pcp in zip(lp_values, pcp_values))
    discordant = lp_only + pcp_only
    return {
        "pairs": len(pairs),
        "nonzero_pairs": discordant,
        "lp_mean": statistics.fmean(lp_values),
        "pcp_mean": statistics.fmean(pcp_values),
        "mean_difference": (
            statistics.fmean(lp_values) - statistics.fmean(pcp_values)
        ),
        "ci95_low": None,
        "ci95_high": None,
        "cohens_dz": None,
        "direction_effect": (
            (lp_only - pcp_only) / discordant if discordant else None
        ),
        "raw_p": _exact_two_sided_binomial(lp_only, discordant),
    }


def _holm_adjust(rows: list[dict[str, Any]]) -> None:
    testable = [
        (index, row["raw_p"])
        for index, row in enumerate(rows)
        if row["raw_p"] is not None
    ]
    ordered = sorted(testable, key=lambda item: item[1])
    adjusted_running = 0.0
    count = len(ordered)
    for rank, (index, raw_p) in enumerate(ordered):
        adjusted = min(1.0, raw_p * (count - rank))
        adjusted_running = max(adjusted_running, adjusted)
        rows[index]["holm_p"] = adjusted_running


def calculate_statistics(
        rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    comparisons = []
    paired = pair_rows(rows)
    for timing, failed_drone in sorted(
        paired,
        key=lambda key: (TIMING_ORDER[key[0]], key[1]),
    ):
        pairs = paired[(timing, failed_drone)]
        coverage = _paired_continuous(pairs, "coverage")
        comparisons.append({
            "failure_timing": timing,
            "configured_failed_drone": failed_drone,
            "metric": "coverage",
            "test": "Exact paired sign test",
            "effect_size_name": "Paired direction effect",
            **coverage,
            "holm_p": None,
            "interpretation": (
                "LP-PCP coverage difference under the matched failure "
                "condition."
            ),
        })
        completion = _paired_completion(pairs)
        comparisons.append({
            "failure_timing": timing,
            "configured_failed_drone": failed_drone,
            "metric": "completion_rate",
            "test": "Exact McNemar test",
            "effect_size_name": "Matched completion advantage",
            **completion,
            "holm_p": None,
            "interpretation": (
                "LP-PCP difference in missions reaching at least "
                "99.999% coverage."
            ),
        })

    _holm_adjust(comparisons)
    return comparisons


def overall_timing_summary(
        rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(
            (row["planner"], row["failure_timing"]), []
        ).append(row)

    summary = []
    for (planner, timing), group in sorted(
        groups.items(),
        key=lambda item: (
            TIMING_ORDER[item[0][1]],
            item[0][0],
        ),
    ):
        recovery_times = [
            float(row["recovery_simulated_time"])
            for row in group
            if row["recovery_simulated_time"]
        ]
        summary.append({
            "planner": planner,
            "failure_timing": timing,
            "runs": len(group),
            "coverage_mean": statistics.fmean(
                float(row["coverage"]) for row in group
            ),
            "completion_rate": statistics.fmean(
                _as_bool(row["completed"]) for row in group
            ),
            "direct_lane_takeover_rate": statistics.fmean(
                _as_bool(row["recovery_detected"]) for row in group
            ),
            "recovery_simulated_time_mean": (
                statistics.fmean(recovery_times)
                if recovery_times else None
            ),
            "actual_failure_progress_percent_mean": statistics.fmean(
                float(row["actual_failure_progress_percent"])
                for row in group
            ),
        })
    return summary


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        raise ValueError("Cannot write an empty analysis result.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {path}")


def write_report_summary(
        raw_rows: list[dict[str, str]],
        timing_summary: list[dict[str, Any]],
        path: Path,
) -> None:
    pair_count = len(raw_rows) // 2
    lines = [
        "Progress Report 6 - Failure-Timing Sensitivity Results",
        "",
        f"Total logged runs: {len(raw_rows)}",
        f"Matched LP-PCP pairs: {pair_count}",
        "Failure stages: early (10%), middle (50%), and late (80%)",
        "Failed vehicles: Drone1, Drone2, and Drone3",
        "",
        "Overall results by timing:",
    ]
    for row in timing_summary:
        recovery = (
            "n.a."
            if row["recovery_simulated_time_mean"] is None
            else f"{row['recovery_simulated_time_mean']:.3f} s"
        )
        lines.append(
            f"- {row['planner']} / {row['failure_timing']}: "
            f"coverage {row['coverage_mean']:.2f}%, "
            f"completion {100 * row['completion_rate']:.1f}%, "
            "direct abandoned-lane takeover observed in "
            f"{100 * row['direct_lane_takeover_rate']:.1f}% of runs, "
            f"mean recovery time {recovery}."
        )
    lines.extend(["", "PCP mean coverage by failed UAV:"])
    for timing in ("early", "middle", "late"):
        timing_rows = [
            row for row in raw_rows
            if row["planner"] == "PCPPlanner"
            and row["failure_timing"] == timing
        ]
        values = []
        for failed_drone in (1, 2, 3):
            drone_rows = [
                row for row in timing_rows
                if int(row["configured_failed_drone"]) == failed_drone
            ]
            values.append(statistics.fmean(
                float(row["coverage"]) for row in drone_rows
            ))
        lines.append(
            f"- {timing.title()}: Drone1 {values[0]:.2f}%, "
            f"Drone2 {values[1]:.2f}%, Drone3 {values[2]:.2f}%."
        )
    lines.extend([
        "",
        "Interpretation boundary:",
        "These are controlled simulation results. They quantify sensitivity "
        "to failure timing and UAV identity within the configured grid model; "
        "they do not establish real-farm performance.",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved report-ready summary to {path}")


def create_figure(
        timing_summary: list[dict[str, Any]],
        path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    timings = ("early", "middle", "late")
    planners = ("LPPlanner", "PCPPlanner")
    lookup = {
        (row["planner"], row["failure_timing"]): row
        for row in timing_summary
    }
    x_positions = list(range(len(timings)))
    width = 0.36
    colors = {"LPPlanner": "#1f4e79", "PCPPlanner": "#c55a11"}

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for planner_index, planner in enumerate(planners):
        offset = (planner_index - 0.5) * width
        coverage = [
            lookup[(planner, timing)]["coverage_mean"]
            for timing in timings
        ]
        completion = [
            100 * lookup[(planner, timing)]["completion_rate"]
            for timing in timings
        ]
        axes[0].bar(
            [x + offset for x in x_positions],
            coverage,
            width,
            label=planner.replace("Planner", ""),
            color=colors[planner],
        )
        axes[1].bar(
            [x + offset for x in x_positions],
            completion,
            width,
            label=planner.replace("Planner", ""),
            color=colors[planner],
        )

    for axis, title, label in (
        (axes[0], "Mean coverage after failure", "Coverage (%)"),
        (axes[1], "Mission completion after failure", "Completed runs (%)"),
    ):
        axis.set_xticks(x_positions, [name.title() for name in timings])
        axis.set_ylim(0, 105)
        axis.set_ylabel(label)
        axis.set_xlabel("Failure timing")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False)

    figure.suptitle(
        "LP and PCP sensitivity to early, middle, and late UAV failures"
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved figure to {path}")


def create_identity_figure(
        raw_rows: list[dict[str, str]],
        path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    timings = ("early", "middle", "late")
    failed_drones = (1, 2, 3)
    matrix = []
    for timing in timings:
        row_values = []
        for failed_drone in failed_drones:
            values = [
                float(row["coverage"])
                for row in raw_rows
                if row["planner"] == "PCPPlanner"
                and row["failure_timing"] == timing
                and int(row["configured_failed_drone"]) == failed_drone
            ]
            row_values.append(statistics.fmean(values))
        matrix.append(row_values)

    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    image = axis.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=100)
    axis.set_xticks(
        range(len(failed_drones)),
        [f"Drone{drone}" for drone in failed_drones],
    )
    axis.set_yticks(
        range(len(timings)),
        [timing.title() for timing in timings],
    )
    axis.set_xlabel("Failed UAV")
    axis.set_ylabel("Failure timing")
    axis.set_title("PCP mean coverage depends on failure timing and UAV")
    for timing_index, row_values in enumerate(matrix):
        for drone_index, value in enumerate(row_values):
            axis.text(
                drone_index,
                timing_index,
                f"{value:.1f}%",
                ha="center",
                va="center",
                color="black",
                fontweight="bold",
            )
    colorbar = figure.colorbar(image, ax=axis)
    colorbar.set_label("Mean coverage (%)")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved failed-UAV figure to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze matched LP-PCP failure-timing trials."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--timing-summary",
        type=Path,
        default=DEFAULT_TIMING_SUMMARY,
    )
    parser.add_argument(
        "--report-summary",
        type=Path,
        default=DEFAULT_REPORT_SUMMARY,
    )
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument(
        "--identity-figure",
        type=Path,
        default=DEFAULT_IDENTITY_FIGURE,
    )
    args = parser.parse_args()

    raw_rows = read_rows(args.input)
    comparisons = calculate_statistics(raw_rows)
    timing_summary = overall_timing_summary(raw_rows)
    write_csv(comparisons, args.output)
    write_csv(timing_summary, args.timing_summary)
    write_report_summary(raw_rows, timing_summary, args.report_summary)
    create_figure(timing_summary, args.figure)
    create_identity_figure(raw_rows, args.identity_figure)

    print("\nPrimary matched comparisons:")
    for row in comparisons:
        p_text = "n.a." if row["holm_p"] is None else f"{row['holm_p']:.3g}"
        print(
            f"{row['failure_timing']:>6} / Drone"
            f"{row['configured_failed_drone']} / {row['metric']:<15} "
            f"LP-PCP={row['mean_difference']:.3f} / Holm p={p_text}"
        )


if __name__ == "__main__":
    main()
