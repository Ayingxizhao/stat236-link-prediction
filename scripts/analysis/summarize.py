"""Summarize results/final/runs.csv into AP intervals, pairwise differences and ranking reversals.

Run from the repository root after final_run:
    python3 -m scripts.analysis.summarize

Intervals are t-based 95% intervals across the matched repeats:
mean +/- t_{0.975, n-1} * sd / sqrt(n).
NOTE: each setting (school, closure level) is ONE generated network. These intervals
reflect variation from masking (which edges are hidden) and tie-breaking on that
network only, not variation across independently generated networks.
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


def t_interval(values):
    n = len(values)
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if n > 1 else float("nan")
    half = student_t.ppf(0.975, n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
    return n, mean, sd, mean - half, mean + half


def mean_or_blank(values):
    values = [float(v) for v in values if v != ""]
    return statistics.fmean(values) if values else ""


def write(path: Path, header, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("results/final/runs.csv"))
    parser.add_argument("--outdir", type=Path, default=Path("results/final"))
    parser.add_argument("--no-plot", action="store_true", help="Skip the sanity plot.")
    args = parser.parse_args()
    outputs = [args.outdir / n for n in ("ap_summary.csv", "ap_differences.csv", "reversals.csv",
                                         "sanity_ap_closure50_10pct.png")]
    if args.no_plot:
        outputs.pop()
    if existing := [str(p) for p in outputs if p.exists()]:
        parser.error(f"Refusing to overwrite: {', '.join(existing)}")

    rows = list(csv.DictReader(args.runs.open(newline="", encoding="utf-8")))
    # ap[setting][rule][predictor][repeat] = AP
    ap = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    cell = defaultdict(list)
    for r in rows:
        setting = tuple(r[c] for c in SETTING)
        ap[setting][r["hiding_rule"]][r["predictor"]][int(r["repeat"])] = float(r["average_precision"])
        cell[(setting, r["hiding_rule"], r["predictor"])].append(r)

    # 1. Mean AP with 95% t-interval, plus means of the other per-run metrics.
    summary = []
    for setting, rules in ap.items():
        for rule in RULES:
            means = {p: statistics.fmean(rules[rule][p].values()) for p in PREDICTORS}
            order = sorted(PREDICTORS, key=lambda p: -means[p])
            for p in PREDICTORS:
                runs = cell[(setting, rule, p)]
                n, mean, sd, lo, hi = t_interval([float(x["average_precision"]) for x in runs])
                base = statistics.fmean(float(x["baseline_ap_constant"]) for x in runs)
                summary.append([*setting, rule, p, n, mean, sd, lo, hi, order.index(p) + 1,
                                base, statistics.fmean(float(x["baseline_ap_random"]) for x in runs),
                                mean / base,
                                statistics.fmean(float(x["hits_at_k"]) for x in runs),
                                statistics.fmean(float(x["precision_at_k"]) for x in runs),
                                *(statistics.fmean(float(x[f"hidden_{g}"]) for x in runs) for g in GROUPS),
                                *(mean_or_blank(x[f"recall_{g}"] for x in runs) for g in GROUPS)])
    write(args.outdir / "ap_summary.csv",
          [*SETTING, "hiding_rule", "predictor", "n_repeats", "mean_ap", "sd_ap", "ci95_low", "ci95_high",
           "rank_by_mean_ap", "mean_baseline_ap_constant", "mean_baseline_ap_random", "ap_over_baseline",
           "mean_hits_at_k", "mean_precision_at_k", *(f"mean_hidden_{g}" for g in GROUPS),
           *(f"mean_recall_{g}" for g in GROUPS)], summary)

    # 2. Paired AP differences (A - B) within each repeat, same rule.
    diffs = []
    for setting, rules in ap.items():
        for rule in RULES:
            for a, b in combinations(PREDICTORS, 2):
                reps = sorted(rules[rule][a])
                d = [rules[rule][a][i] - rules[rule][b][i] for i in reps]
                n, mean, sd, lo, hi = t_interval(d)
                diffs.append([*setting, rule, a, b, n, mean, sd, lo, hi,
                              sum(x > 0 for x in d) / n, sum(x < 0 for x in d) / n])
    write(args.outdir / "ap_differences.csv",
          [*SETTING, "hiding_rule", "predictor_a", "predictor_b", "n_repeats", "mean_diff_a_minus_b",
           "sd_diff", "ci95_low", "ci95_high", "share_a_wins", "share_b_wins"], diffs)

    # 3. Ranking reversals between hiding rules within the same matched repeat.
    reversals = []
    for setting, rules in ap.items():
        reps = sorted(rules[RULES[0]][PREDICTORS[0]])
        for a, b in combinations(PREDICTORS, 2):
            sign = {(rule, i): (rules[rule][a][i] > rules[rule][b][i]) - (rules[rule][a][i] < rules[rule][b][i])
                    for rule in RULES for i in reps}
            for r1, r2 in combinations(RULES, 2):
                a_then_b = sum(sign[(r1, i)] > 0 and sign[(r2, i)] < 0 for i in reps)
                b_then_a = sum(sign[(r1, i)] < 0 and sign[(r2, i)] > 0 for i in reps)
                reversals.append([*setting, a, b, r1, r2, len(reps), a_then_b, b_then_a,
                                  a_then_b + b_then_a, (a_then_b + b_then_a) / len(reps)])
            any_rev = sum({sign[(rule, i)] for rule in RULES} >= {1, -1} for i in reps)
            reversals.append([*setting, a, b, "any", "any", len(reps), "", "", any_rev, any_rev / len(reps)])
    write(args.outdir / "reversals.csv",
          [*SETTING, "predictor_a", "predictor_b", "rule_1", "rule_2", "n_repeats",
           "a_wins_rule_1_loses_rule_2", "b_wins_rule_1_loses_rule_2", "reversal_repeats", "reversal_share"],
          reversals)

    # 4. One quick sanity plot (not a report figure).
    if args.no_plot:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    settings = [s for s in ap if s[1] == "closure50" and s[3] == "0.10"]
    fig, axes = plt.subplots(1, len(settings), figsize=(4 * len(settings), 3.5), sharey=True)
    for ax, setting in zip(axes, sorted(settings, key=lambda s: float(s[2]))):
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
    fig.savefig(outputs[3], dpi=120)
    print(f"Wrote {outputs[3]}")


if __name__ == "__main__":
    main()
