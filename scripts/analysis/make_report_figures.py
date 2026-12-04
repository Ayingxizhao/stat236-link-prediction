# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.10.3"]
# ///
"""Make three report figures from results/final/ and results/final/replicates/.

Run from the repository root: uv run scripts/analysis/make_report_figures.py

Writes vector PDFs (for LaTeX) and PNG previews to report/figures/:
  paired_ap.pdf         Jaccard - Adamic-Adar AP by fraction hidden, closure networks
  degree_recovery.pdf   degree-group recall@k, hub weight 5, low-degree-focused, 10%
  seed_check.pdf        Jaccard - Adamic-Adar AP on the 15 replicate networks, 10%
Prints the numbers each figure shows. Refuses to overwrite existing files.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FINAL = Path("results/final")
REPLICATES = FINAL / "replicates"

HUBS = [("1.0", "Hub weight 1"), ("2.0", "Hub weight 2"), ("5.0", "Hub weight 5")]
FRACTIONS = ["0.10", "0.20", "0.30"]
# Okabe-Ito colors plus distinct markers, so rules stay distinguishable without color.
RULES = [
    ("random", "Uniform", "#555555", "o"),
    ("hub_focused", "Hub-focused", "#0072B2", "s"),
    ("low_degree_focused", "Low-degree-focused", "#CC79A7", "^"),
]
# Same method colors as scripts/analysis/make_figures.py.
METHODS = {
    "common_neighbors": ("Common neighbors", "#257de0"),
    "jaccard": ("Jaccard", "#f47230"),
    "adamic_adar": ("Adamic–Adar", "#00b894"),
    "preferential_attachment": ("Preferential attachment", "#f2a600"),
}
GROUPS = [("low_low", "Low–low"), ("low_high", "Low–high"), ("high_high", "High–high")]
INK, MUTED, GRID = "#1d1d1f", "#5f6368", "#e3e1dc"
WIDTH = 6.5  # inches: one full text column

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.edgecolor": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,  # grid behind the data and the zero line
    "pdf.fonttype": 42,
})


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def jaccard_minus_aa(rows, school, fraction, rule):
    """Mean and 95% t-interval of AP(Jaccard) - AP(Adamic-Adar) from ap_differences.csv."""
    r = next(r for r in rows if r["school"] == school and r["fraction"] == fraction
             and r["hiding_rule"] == rule and r["predictor_a"] == "jaccard"
             and r["predictor_b"] == "adamic_adar")
    return float(r["mean_diff_a_minus_b"]), float(r["ci95_low"]), float(r["ci95_high"])


def save(fig, stem, outdir):
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"{stem}.{ext}", bbox_inches="tight", dpi=200 if ext == "png" else None)
    plt.close(fig)
    print(f"Wrote {outdir / stem}.pdf (+ .png preview)")


def paired_ap(outdir):
    diffs = read(FINAL / "ap_differences.csv")
    schools = {r["hub_weight"]: r["school"] for r in diffs if r["network"] == "closure50"}
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.5), sharey=True)
    print("\npaired_ap: Jaccard − Adamic–Adar AP, mean [95% CI], closure networks")
    for ax, (hub, hub_label) in zip(axes, HUBS):
        for j, (rule, label, color, marker) in enumerate(RULES):
            xs, means, err = [], [], [[], []]
            for i, fraction in enumerate(FRACTIONS):
                mean, lo, hi = jaccard_minus_aa(diffs, schools[hub], fraction, rule)
                xs.append(i + (j - 1) * 0.12)
                means.append(mean)
                err[0].append(mean - lo)
                err[1].append(hi - mean)
                print(f"  {hub_label}, {int(float(fraction) * 100)}%, {label}: {mean:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            ax.errorbar(xs, means, yerr=err, color=color, marker=marker, markersize=4.5,
                        linewidth=1.2, capsize=2, label=label)
        ax.axhline(0, color=INK, linewidth=0.8, zorder=1)
        ax.set_xticks(range(len(FRACTIONS)), [f"{int(float(f) * 100)}%" for f in FRACTIONS])
        ax.set_xlabel("Fraction hidden")
        ax.set_title(hub_label, fontsize=9)  # panel label, not a figure title
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    axes[0].set_ylabel("AP: Jaccard − Adamic–Adar")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, "paired_ap", outdir)


def degree_recovery(outdir):
    summary = read(FINAL / "ap_summary.csv")
    rows = {r["predictor"]: r for r in summary if r["network"] == "closure50" and r["hub_weight"] == "5.0"
            and r["fraction"] == "0.10" and r["hiding_rule"] == "low_degree_focused"}
    methods = ["jaccard", "adamic_adar"]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    width = 0.36
    print("\ndegree_recovery: hub weight 5, closure, low-degree-focused, 10% (means over 20 masks)")
    for m, key in enumerate(methods):
        label, color = METHODS[key]
        values = [float(rows[key][f"mean_recall_{g}"]) for g, _ in GROUPS]
        xs = [i + (m - 0.5) * width for i in range(len(GROUPS))]
        bars = ax.bar(xs, values, width, color=color, label=label, zorder=2)
        ax.bar_label(bars, fmt="%.3f", fontsize=7.5, padding=2, color=INK)
        print(f"  {label}: " + ", ".join(f"{gl} {v:.3f}" for (_, gl), v in zip(GROUPS, values)))
    hidden = [float(rows["jaccard"][f"mean_hidden_{g}"]) for g, _ in GROUPS]
    print("  Mean hidden edges per group: " + ", ".join(f"{gl} {h:.1f}" for (_, gl), h in zip(GROUPS, hidden)))
    ax.set_xticks(range(len(GROUPS)), [f"{gl}\n({h:.1f} hidden edges)" for (_, gl), h in zip(GROUPS, hidden)])
    ax.set_ylabel("Recall@k within group")
    ax.set_ylim(0, 0.72)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "degree_recovery", outdir)


def seed_check(outdir):
    diffs = read(REPLICATES / "ap_differences.csv")
    schools = sorted({r["school"] for r in diffs},
                     key=lambda s: (float(s.split("hub")[-1].split("_")[0]), s))
    labels = []
    for s in schools:
        hub = s.split("hub")[-1].split("_")[0]
        same_hub = [x for x in schools if x.split("hub")[-1].split("_")[0] == hub]
        labels.append(f"Hub weight {hub}, network {same_hub.index(s) + 1}")
    ys = list(range(len(schools)))[::-1]  # first network at the top
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.8), sharey=True)
    print("\nseed_check: Jaccard − Adamic–Adar AP, 15 replicate networks, 10%")
    for ax, (rule, label, color, marker) in zip(axes, RULES):
        stats = [jaccard_minus_aa(diffs, s, "0.10", rule) for s in schools]
        means = [m for m, _, _ in stats]
        ax.errorbar(means, ys, xerr=[[m - lo for m, lo, _ in stats], [hi - m for m, _, hi in stats]],
                    fmt=marker, color=color, markersize=4, capsize=1.5, linewidth=1)
        ax.axvline(0, color=INK, linewidth=0.8, zorder=1)
        ax.set_title(label, fontsize=9)  # panel label, not a figure title
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        for k in (4.5, 9.5):  # separate hub weights
            ax.axhline(k, color=GRID, linewidth=0.8)
        print(f"  {label}: range {min(means):+.3f} to {max(means):+.3f}; "
              f"Jaccard ahead (CI > 0) in {sum(lo > 0 for _, lo, _ in stats)}/15, "
              f"Adamic–Adar ahead (CI < 0) in {sum(hi < 0 for _, _, hi in stats)}/15")
    axes[0].set_yticks(ys, labels, fontsize=7.5)
    fig.supxlabel("AP: Jaccard − Adamic–Adar", fontsize=9)
    fig.tight_layout()
    save(fig, "seed_check", outdir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", type=Path, default=Path("report/figures"))
    args = parser.parse_args()
    outputs = [args.outdir / f"{stem}.{ext}" for stem in ("paired_ap", "degree_recovery", "seed_check")
               for ext in ("pdf", "png")]
    if existing := [str(p) for p in outputs if p.exists()]:
        parser.error(f"Refusing to overwrite: {', '.join(existing)}")
    args.outdir.mkdir(parents=True, exist_ok=True)
    paired_ap(args.outdir)
    degree_recovery(args.outdir)
    seed_check(args.outdir)


if __name__ == "__main__":
    main()
