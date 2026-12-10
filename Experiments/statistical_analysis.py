"""Paired statistical analysis for the LP and PCP core experiments.

This module uses only the Python standard library so it can run inside the
project virtual environment without adding a scientific-computing dependency.
The experiment design is paired: LP and PCP use the same seed, task mode,
obstacle rate, field size, UAV count, and failure scenario.
"""

from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "logs" / "paper_experiment_results.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "logs" / "statistical_test_results.csv"

PAIR_FIELDS = (
    "trial",
    "seed",
    "task_mode",
    "obstacle_rate",
    "rows",
    "columns",
    "drone_count",
    "failure_scenario",
)


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _pair_rows(rows: list[dict[str, str]]) -> dict[str, list[tuple[dict, dict]]]:
    indexed: dict[tuple[str, ...], dict[str, dict[str, str]]] = {}
    for row in rows:
        key = tuple(row[field] for field in PAIR_FIELDS)
        indexed.setdefault(key, {})[row["planner"]] = row

    paired: dict[str, list[tuple[dict, dict]]] = {}
    incomplete = []
    for key, planners in indexed.items():
        if "LPPlanner" not in planners or "PCPPlanner" not in planners:
            incomplete.append(key)
            continue
        scenario = planners["LPPlanner"]["failure_scenario"]
        paired.setdefault(scenario, []).append(
            (planners["LPPlanner"], planners["PCPPlanner"])
        )

    if incomplete:
        raise ValueError(f"Found {len(incomplete)} experiment keys without both planners.")
    return paired


def _exact_two_sided_binomial(successes: int, trials: int) -> float | None:
    """Two-sided exact binomial p-value for p=0.5."""
    if trials == 0:
        return None
    tail = min(successes, trials - successes)
    probability = sum(math.comb(trials, i) for i in range(tail + 1)) / (2**trials)
    return min(1.0, 2.0 * probability)


def _paired_summary(
    pairs: list[tuple[dict, dict]], metric: str
) -> dict[str, float | int | None]:
    lp = [float(left[metric]) for left, _ in pairs]
    pcp = [float(right[metric]) for _, right in pairs]
    differences = [a - b for a, b in zip(lp, pcp)]
    nonzero = [value for value in differences if not math.isclose(value, 0.0, abs_tol=1e-12)]
    positives = sum(value > 0 for value in nonzero)
    negatives = sum(value < 0 for value in nonzero)
    mean_difference = statistics.fmean(differences)

    if len(differences) > 1:
        sd_difference = statistics.stdev(differences)
        standard_error = sd_difference / math.sqrt(len(differences))
        ci_low = mean_difference - 1.96 * standard_error
        ci_high = mean_difference + 1.96 * standard_error
        cohens_dz = mean_difference / sd_difference if sd_difference > 0 else None
    else:
        ci_low = None
        ci_high = None
        cohens_dz = None

    direction_effect = (
        (positives - negatives) / len(nonzero) if nonzero else None
    )
    return {
        "pairs": len(differences),
        "nonzero_pairs": len(nonzero),
        "lp_mean": statistics.fmean(lp),
        "pcp_mean": statistics.fmean(pcp),
        "mean_difference": mean_difference,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "cohens_dz": cohens_dz,
        "direction_effect": direction_effect,
        "raw_p": _exact_two_sided_binomial(positives, len(nonzero)),
    }


def _completion_summary(pairs: list[tuple[dict, dict]]) -> dict[str, float | int | None]:
    lp = [left["completed"].lower() == "true" for left, _ in pairs]
    pcp = [right["completed"].lower() == "true" for _, right in pairs]
    lp_only = sum(a and not b for a, b in zip(lp, pcp))
    pcp_only = sum(b and not a for a, b in zip(lp, pcp))
    discordant = lp_only + pcp_only
    difference = statistics.fmean(lp) - statistics.fmean(pcp)
    return {
        "pairs": len(pairs),
        "nonzero_pairs": discordant,
        "lp_mean": statistics.fmean(lp),
        "pcp_mean": statistics.fmean(pcp),
        "mean_difference": difference,
        "ci95_low": None,
        "ci95_high": None,
        "cohens_dz": None,
        "direction_effect": (
            (lp_only - pcp_only) / discordant if discordant else None
        ),
        "raw_p": _exact_two_sided_binomial(lp_only, discordant),
    }


def _holm_adjust(rows: list[dict]) -> None:
    testable = [(index, row["raw_p"]) for index, row in enumerate(rows) if row["raw_p"] is not None]
    ordered = sorted(testable, key=lambda item: item[1])
    adjusted_running = 0.0
    count = len(ordered)
    for rank, (index, raw_p) in enumerate(ordered):
        adjusted = min(1.0, raw_p * (count - rank))
        adjusted_running = max(adjusted_running, adjusted)
        rows[index]["holm_p"] = adjusted_running


def calculate_statistics(input_path: Path = DEFAULT_INPUT) -> list[dict]:
    paired = _pair_rows(_read_rows(input_path))
    expected = {"normal": 200, "one_frozen": 200, "two_frozen": 200}
    observed = {scenario: len(pairs) for scenario, pairs in paired.items()}
    if observed != expected:
        raise ValueError(f"Unexpected paired-run counts: {observed}; expected {expected}.")

    rows: list[dict] = []

    def add_continuous(scenario: str, metric: str, interpretation: str, note: str) -> None:
        result = _paired_summary(paired[scenario], metric)
        rows.append({
            "analysis_group": "Primary" if metric in {"coverage", "completed"} else "Secondary",
            "failure_scenario": scenario,
            "metric": metric,
            "test": "Exact paired sign test",
            "effect_size_name": "Paired direction effect",
            "interpretation": interpretation,
            "comparability_note": note,
            **result,
            "holm_p": None,
        })

    def add_completion(scenario: str, interpretation: str) -> None:
        result = _completion_summary(paired[scenario])
        rows.append({
            "analysis_group": "Primary",
            "failure_scenario": scenario,
            "metric": "completion_rate",
            "test": "Exact McNemar test",
            "effect_size_name": "Matched completion advantage",
            "interpretation": interpretation,
            "comparability_note": "Completion threshold is coverage >= 99.999%.",
            **result,
            "holm_p": None,
        })

    # Normal-operation coverage is identical for every pair, so no inferential
    # test is defined. Keeping this row makes the zero difference explicit.
    normal_coverage = _paired_summary(paired["normal"], "coverage")
    rows.append({
        "analysis_group": "Primary",
        "failure_scenario": "normal",
        "metric": "coverage",
        "test": "Not applicable (all paired differences are zero)",
        "effect_size_name": "Not applicable",
        "interpretation": "Both planners completed normal missions with 100% coverage.",
        "comparability_note": "Descriptive equality; no nonzero paired differences.",
        **normal_coverage,
        "holm_p": None,
    })

    add_continuous(
        "one_frozen",
        "coverage",
        "LP preserved complete coverage after one UAV failure; PCP did not.",
        "Primary robustness comparison.",
    )
    add_completion(
        "one_frozen",
        "LP completed every paired run while PCP completed none."
    )
    add_continuous(
        "two_frozen",
        "coverage",
        "LP preserved complete coverage after two UAV failures; PCP did not.",
        "Primary robustness comparison.",
    )
    add_completion(
        "two_frozen",
        "LP completed every paired run while PCP completed none."
    )
    add_continuous(
        "normal",
        "simulated_time",
        "LP required less simulated mission time during comparable completed missions.",
        "Compared only in normal operation because both planners completed the same work.",
    )
    add_continuous(
        "normal",
        "path_length",
        "LP used shorter routes during comparable completed missions.",
        "Compared only in normal operation because failure-case PCP routes are incomplete.",
    )
    add_continuous(
        "normal",
        "revisit_count",
        "LP revisited fewer cells during comparable completed missions.",
        "Compared only in normal operation because failure-case PCP routes are incomplete.",
    )

    _holm_adjust(rows)
    return rows


def write_statistics(rows: list[dict], output_path: Path = DEFAULT_OUTPUT) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "analysis_group",
        "failure_scenario",
        "metric",
        "test",
        "pairs",
        "nonzero_pairs",
        "lp_mean",
        "pcp_mean",
        "mean_difference",
        "ci95_low",
        "ci95_high",
        "effect_size_name",
        "direction_effect",
        "cohens_dz",
        "raw_p",
        "holm_p",
        "interpretation",
        "comparability_note",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rows = calculate_statistics()
    write_statistics(rows)
    print(f"Wrote {len(rows)} planned comparisons to {DEFAULT_OUTPUT}")
    for row in rows:
        p_value = row["holm_p"]
        p_text = "n.a." if p_value is None else f"{p_value:.3g}"
        print(
            f"{row['failure_scenario']:>10} | {row['metric']:<16} | "
            f"LP-PCP={row['mean_difference']:.4f} | Holm p={p_text}"
        )


if __name__ == "__main__":
    main()
