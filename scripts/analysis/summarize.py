"""Summarize runs.csv: mean AP with 95% intervals, paired AP differences, and ranking reversals.

Run from the repository root after final_run:
    python3 -m scripts.analysis.summarize

Intervals are t-based: mean +/- t(0.975, n-1) * sd / sqrt(n), over the matched repeats.
They reflect masking variation on one generated network per setting, not variation
across networks (see results/final/replicates/ for that).
"""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from scipy.stats import t as student_t


RULES = ("random", "hub_focused", "low_degree_focused")
PREDICTORS = ("common_neighbors", "jaccard", "adamic_adar", "preferential_attachment")
GROUPS = ("low_low", "low_high", "high_high")
SETTING = ("school", "network", "hub_weight", "fraction")

SUMMARY_COLUMNS = [
    *SETTING, "hiding_rule", "predictor", "n_repeats", "mean_ap", "sd_ap", "ci95_low", "ci95_high",
    "rank_by_mean_ap", "mean_baseline_ap_constant", "mean_baseline_ap_random", "ap_over_baseline",
    "mean_hits_at_k", "mean_precision_at_k",
    *(f"mean_hidden_{g}" for g in GROUPS), *(f"mean_recall_{g}" for g in GROUPS),
]
DIFF_COLUMNS = [
    *SETTING, "hiding_rule", "predictor_a", "predictor_b", "n_repeats", "mean_diff_a_minus_b",
    "sd_diff", "ci95_low", "ci95_high", "share_a_wins", "share_b_wins",
]
REVERSAL_COLUMNS = [
    *SETTING, "predictor_a", "predictor_b", "rule_1", "rule_2", "n_repeats",
    "a_wins_rule_1_loses_rule_2", "b_wins_rule_1_loses_rule_2", "reversal_repeats", "reversal_share",
]


def t_interval(values):
    """Return n, mean, sd and the 95% t-interval for the mean."""
    n = len(values)
    mean = statistics.fmean(values)
    if n < 2:
        return n, mean, float("nan"), float("nan"), float("nan")
    sd = statistics.stdev(values)
    half = student_t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    return n, mean, sd, mean - half, mean + half


def column_mean(runs, column):
    """Mean of a numeric column, skipping blanks; blank if all are blank."""
    values = [float(r[column]) for r in runs if r[column] != ""]
    return statistics.fmean(values) if values else ""


def write_csv(path: Path, header, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}")


def summarize_ap(ap, runs_by_cell):
    """One row per setting x rule x method: mean AP, interval, rank, baselines, recalls."""
    rows = []
    for setting, by_rule in ap.items():
        for rule in RULES:
            means = {p: statistics.fmean(by_rule[rule][p].values()) for p in PREDICTORS}
            ranking = sorted(PREDICTORS, key=lambda p: -means[p])
            for p in PREDICTORS:
                runs = runs_by_cell[(setting, rule, p)]
                n, mean, sd, lo, hi = t_interval([float(r["average_precision"]) for r in runs])
                baseline = column_mean(runs, "baseline_ap_constant")
                rows.append([
                    *setting, rule, p, n, mean, sd, lo, hi, ranking.index(p) + 1,
                    baseline, column_mean(runs, "baseline_ap_random"), mean / baseline,
                    column_mean(runs, "hits_at_k"), column_mean(runs, "precision_at_k"),
                    *(column_mean(runs, f"hidden_{g}") for g in GROUPS),
                    *(column_mean(runs, f"recall_{g}") for g in GROUPS),
                ])
    return rows


def paired_differences(ap):
    """One row per setting x rule x method pair: AP(A) - AP(B) within each repeat."""
    rows = []
    for setting, by_rule in ap.items():
        for rule in RULES:
            for a, b in combinations(PREDICTORS, 2):
                repeats = sorted(by_rule[rule][a])
                diff = [by_rule[rule][a][i] - by_rule[rule][b][i] for i in repeats]
                n, mean, sd, lo, hi = t_interval(diff)
                rows.append([*setting, rule, a, b, n, mean, sd, lo, hi,
                             sum(d > 0 for d in diff) / n, sum(d < 0 for d in diff) / n])
    return rows


def ranking_reversals(ap):
    """Count repeats where A beats B under one rule but loses to B under another.

    One row per setting x method pair x pair of rules, plus an 'any' row (a reversal
    between at least one pair of rules). Exact AP ties count as neither win nor loss.
    """
    rows = []
    for setting, by_rule in ap.items():
        repeats = sorted(by_rule[RULES[0]][PREDICTORS[0]])
        for a, b in combinations(PREDICTORS, 2):
            def a_beats_b(rule, i):  # +1 if A wins, -1 if B wins, 0 if tied
                diff = by_rule[rule][a][i] - by_rule[rule][b][i]
                return (diff > 0) - (diff < 0)

            for r1, r2 in combinations(RULES, 2):
                a_first = sum(a_beats_b(r1, i) > 0 and a_beats_b(r2, i) < 0 for i in repeats)
                b_first = sum(a_beats_b(r1, i) < 0 and a_beats_b(r2, i) > 0 for i in repeats)
                total = a_first + b_first
                rows.append([*setting, a, b, r1, r2, len(repeats), a_first, b_first, total, total / len(repeats)])

            any_reversal = sum(
                {a_beats_b(rule, i) for rule in RULES} >= {1, -1}  # A won somewhere and lost somewhere
                for i in repeats
            )
            rows.append([*setting, a, b, "any", "any", len(repeats), "", "", any_reversal,
                         any_reversal / len(repeats)])
    return rows


def sanity_plot(ap, path: Path):
    """Quick check, not a report figure: closure schools, 10% hidden."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    settings = sorted((s for s in ap if s[1] == "closure50" and s[3] == "0.10"), key=lambda s: float(s[2]))
    fig, axes = plt.subplots(1, len(settings), figsize=(4 * len(settings), 3.5), sharey=True)
    for ax, setting in zip(axes, settings):
        for j, p in enumerate(PREDICTORS):
            for i, rule in enumerate(RULES):
                _, mean, _, lo, hi = t_interval(list(ap[setting][rule][p].values()))
                ax.errorbar(i + (j - 1.5) * 0.15, mean, yerr=[[mean - lo], [hi - mean]], fmt="o",
                            color=f"C{j}", label=p if i == 0 else None, capsize=2)
        ax.set_xticks(range(len(RULES)), RULES, fontsize=8)
        ax.set_title(f"{setting[0]} (hub {setting[2]})", fontsize=9)
    axes[0].set_ylabel("AP (mean, 95% t-interval)")
    axes[-1].legend(fontsize=7)
    fig.suptitle("Sanity check: closure 0.5, 10% hidden", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("results/final/runs.csv"))
    parser.add_argument("--outdir", type=Path, default=Path("results/final"))
    parser.add_argument("--no-plot", action="store_true", help="Skip the sanity plot.")
    args = parser.parse_args()

    outputs = {name: args.outdir / name for name in ("ap_summary.csv", "ap_differences.csv", "reversals.csv")}
    if not args.no_plot:
        outputs["plot"] = args.outdir / "sanity_ap_closure50_10pct.png"
    if existing := [str(p) for p in outputs.values() if p.exists()]:
        parser.error(f"Refusing to overwrite: {', '.join(existing)}")

    # ap[setting][rule][predictor][repeat] = AP; runs_by_cell keeps the full rows.
    ap = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    runs_by_cell = defaultdict(list)
    for r in csv.DictReader(args.runs.open(newline="", encoding="utf-8")):
        setting = tuple(r[c] for c in SETTING)
        ap[setting][r["hiding_rule"]][r["predictor"]][int(r["repeat"])] = float(r["average_precision"])
        runs_by_cell[(setting, r["hiding_rule"], r["predictor"])].append(r)

    write_csv(outputs["ap_summary.csv"], SUMMARY_COLUMNS, summarize_ap(ap, runs_by_cell))
    write_csv(outputs["ap_differences.csv"], DIFF_COLUMNS, paired_differences(ap))
    write_csv(outputs["reversals.csv"], REVERSAL_COLUMNS, ranking_reversals(ap))
    if not args.no_plot:
        sanity_plot(ap, outputs["plot"])


if __name__ == "__main__":
    main()
