# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.10.3"]
# ///
"""Make the report's figures and LaTeX tables from results/final/.

Run from the repository root: uv run scripts/analysis/make_figures.py

Writes PDF (for LaTeX) and PNG (for previews) to report/figures/, and table
bodies to report/tables/. Reads only the CSVs in results/final/.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FINAL = Path("results/final")

METHODS = [
    ("common_neighbors", "Common neighbors", "#257de0"),
    ("jaccard", "Jaccard", "#f47230"),
    ("adamic_adar", "Adamic–Adar", "#00b894"),
    ("preferential_attachment", "Pref. attachment", "#f2a600"),
]
RULES = [
    ("random", "Uniform"),
    ("hub_focused", "Hub-focused"),
    ("low_degree_focused", "Low-degree-focused"),
]
HUBS = [1.0, 2.0, 5.0]
FRACTIONS = [0.10, 0.20, 0.30]
# Ordinal degree groups: one blue ramp, light to dark.
GROUPS = [
    ("low_low", "low–low", "#9dc8f7"),
    ("low_high", "low–high", "#338ced"),
    ("high_high", "high–high", "#0f4a96"),
]
INK, MUTED, GRID = "#1d1d1f", "#5f6368", "#e3e1dc"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.dpi": 200,
})


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def index_summary(rows):
    return {
        (r["network"], float(r["hub_weight"]), round(float(r["fraction"]), 2),
         r["hiding_rule"], r["predictor"]): r
        for r in rows
    }


def save(fig, outdir: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"{name}.{ext}")
    plt.close(fig)
    print(f"  {outdir / name}.pdf/.png")


def style_axis(ax, horizontal_grid=True):
    ax.set_axisbelow(True)
    if horizontal_grid:
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.spines["left"].set_visible(False)


def lift_panels(summary, network: str, fractions, outdir: Path, name: str) -> None:
    """Grouped bars of AP / random baseline: rows = fractions, columns = hub weights."""
    nrow, ncol = len(fractions), len(HUBS)
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 2.35 * nrow + 0.4),
                             sharey="row", squeeze=False)
    width, gap = 0.19, 0.02
    for i, frac in enumerate(fractions):
        for j, hub in enumerate(HUBS):
            ax = axes[i][j]
            for m, (key, label, color) in enumerate(METHODS):
                xs, ys, los, his, ranks = [], [], [], [], []
                for g, (rule, _) in enumerate(RULES):
                    r = summary[(network, hub, frac, rule, key)]
                    base = float(r["mean_baseline_ap_constant"])
                    y = float(r["ap_over_baseline"])
                    xs.append(g + (m - 1.5) * (width + gap))
                    ys.append(y)
                    los.append(y - float(r["ci95_low"]) / base)
                    his.append(float(r["ci95_high"]) / base - y)
                    ranks.append(int(r["rank_by_mean_ap"]))
                ax.bar(xs, ys, width, color=color, label=label, zorder=2)
                ax.errorbar(xs, ys, yerr=[los, his], fmt="none", ecolor=INK,
                            elinewidth=0.8, capsize=0, zorder=3)
                for x, y, h, rank in zip(xs, ys, his, ranks):
                    if rank == 1:
                        ax.text(x, y + h, "1st", ha="center", va="bottom",
                                fontsize=7, color=INK, fontweight="bold")
            ax.axhline(1, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
            ax.set_xticks(range(len(RULES)))
            ax.set_xticklabels([lbl.replace("-focused", "-\nfocused") for _, lbl in RULES])
            style_axis(ax)
            ax.margins(y=0.12)
            if i == 0:
                ax.set_title(f"Hub weight {hub:g}")
            if j == 0:
                ax.set_ylabel(f"{int(frac * 100)}% hidden\nAP ÷ random")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.02 + 0.02 / nrow), handlelength=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.97 if nrow == 1 else 0.985))
    save(fig, outdir, name)


def recall_figure(rows, outdir: Path, name: str) -> None:
    """Degree-group recall@k at 10% hidden: rows = hub weights, columns = hiding rules."""
    data = {(float(r["hub_weight"]), r["hiding_rule"], r["predictor"], r["degree_group"]):
            float(r["mean_recall_at_k"] or 0) for r in rows}
    share = {(float(r["hub_weight"]), r["hiding_rule"], r["degree_group"]):
             float(r["share_of_hidden"]) for r in rows}
    fig, axes = plt.subplots(len(HUBS), len(RULES), figsize=(7.2, 6.6), sharex=True,
                             sharey=True)
    height, gap = 0.26, 0.02
    for i, hub in enumerate(HUBS):
        for j, (rule, rule_label) in enumerate(RULES):
            ax = axes[i][j]
            for g, (group, glabel, color) in enumerate(GROUPS):
                ys = [m + (g - 1) * (height + gap) for m in range(len(METHODS))]
                xs = [data[(hub, rule, key, group)] for key, _, _ in METHODS]
                ax.barh(ys, xs, height, color=color, zorder=2,
                        label=f"{glabel}")
            ax.set_yticks(range(len(METHODS)))
            ax.set_yticklabels([label for _, label, _ in METHODS])
            ax.invert_yaxis()
            ax.set_axisbelow(True)
            ax.xaxis.grid(True, color=GRID, linewidth=0.6)
            ax.spines["left"].set_visible(False)
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
            mix = " / ".join(f"{share[(hub, rule, g)] * 100:.0f}" for g, _, _ in GROUPS)
            ax.text(1.0, 0.02, f"hidden mix {mix}%", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=7, color=MUTED)
            if i == 0:
                ax.set_title(rule_label)
            if j == 0:
                ax.set_ylabel(f"Hub weight {hub:g}", fontweight="bold")
            if i == len(HUBS) - 1:
                ax.set_xlabel("Recall@k within group")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, [f"{lbl} pairs" for lbl in labels], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.01), handlelength=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    save(fig, outdir, name)


def replicate_figure(rows, outdir: Path, name: str) -> None:
    """Jaccard − Adamic–Adar AP difference with 95% CI, one dot per network and rule."""
    fig, axes = plt.subplots(1, len(RULES), figsize=(7.2, 3.2), sharey=True, sharex=True)
    labels = [f"hub {float(r['hub_weight']):g} · seed {r['generator_seed']}" for r in rows]
    ys = list(range(len(rows)))
    for ax, (rule, rule_label) in zip(axes, RULES):
        d = [float(r[f"jaccard_minus_aa_{rule}"]) for r in rows]
        lo = [float(r[f"jaccard_minus_aa_ci95_low_{rule}"]) for r in rows]
        hi = [float(r[f"jaccard_minus_aa_ci95_high_{rule}"]) for r in rows]
        colors = [METHODS[1][2] if x > 0 else METHODS[2][2] for x in d]
        ax.hlines(ys, lo, hi, color=MUTED, linewidth=1, zorder=2)
        ax.scatter(d, ys, s=22, c=colors, zorder=3, edgecolors="white", linewidths=0.8)
        ax.axvline(0, color=INK, linewidth=0.8, zorder=1)
        ax.set_title(rule_label)
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("AP: Jaccard − Adamic–Adar")
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(labels, fontsize=7)
    axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=lbl)
               for c, lbl in ((METHODS[1][2], "Jaccard ahead"),
                              (METHODS[2][2], "Adamic–Adar ahead"))]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, outdir, name)


def write_tables(summary, reversals, replicates, outdir: Path) -> None:
    short = {"common_neighbors": "CN", "jaccard": "Jaccard", "adamic_adar": "AA",
             "preferential_attachment": "PA"}

    # Mean AP / random with rank, closure schools.
    lines = []
    for hub in HUBS:
        for frac in FRACTIONS:
            cells = []
            for rule, _ in RULES:
                for key, _, _ in METHODS:
                    r = summary[("closure50", hub, frac, rule, key)]
                    v = f"{float(r['ap_over_baseline']):.1f}"
                    cells.append(rf"\textbf{{{v}}}" if r["rank_by_mean_ap"] == "1" else v)
            lines.append(f"{hub:g} & {int(frac * 100)}\\% & " + " & ".join(cells) + r" \\")
    (outdir / "ap_lift_closure.tex").write_text(
        "% Generated by scripts/analysis/make_figures.py. Mean AP / random; bold = rank 1.\n"
        "% Columns: hub, fraction, then CN J AA PA for Uniform, Hub-focused, Low-degree.\n"
        + "\n".join(lines) + "\n")

    # Jaccard vs AA reversal shares.
    rev = {(float(r["hub_weight"]), round(float(r["fraction"]), 2)): float(r["reversal_share"])
           for r in reversals if r["network"] == "closure50" and r["rule_1"] == "any"
           and r["predictor_a"] == "jaccard" and r["predictor_b"] == "adamic_adar"}
    lines = [f"{hub:g} & " + " & ".join(f"{rev[(hub, f)] * 100:.0f}\\%" for f in FRACTIONS)
             + r" \\" for hub in HUBS]
    (outdir / "reversal_jaccard_aa.tex").write_text(
        "% Generated by scripts/analysis/make_figures.py. Share of 20 matched repeats in which\n"
        "% Jaccard and Adamic-Adar swap order between some pair of hiding rules.\n"
        "% Columns: hub, 10%, 20%, 30%.\n" + "\n".join(lines) + "\n")

    # Replicate winners.
    lines = []
    for r in replicates:
        winners = " & ".join(short[r[f"winner_{rule}"]] for rule, _ in RULES)
        lines.append(f"{float(r['hub_weight']):g} & {r['generator_seed']} & {winners} & "
                     f"{float(r['jaccard_vs_aa_reversal_share']) * 100:.0f}\\% \\\\")
    (outdir / "replicate_winners.tex").write_text(
        "% Generated by scripts/analysis/make_figures.py. 10% hidden, 20 repeats per network.\n"
        "% Columns: hub, seed, winner under Uniform, Hub-focused, Low-degree, J-vs-AA flip share.\n"
        + "\n".join(lines) + "\n")
    for name in ("ap_lift_closure", "reversal_jaccard_aa", "replicate_winners"):
        print(f"  {outdir / name}.tex")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", type=Path, default=Path("report/figures"))
    parser.add_argument("--tables", type=Path, default=Path("report/tables"))
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    args.tables.mkdir(parents=True, exist_ok=True)

    summary = index_summary(read(FINAL / "ap_summary.csv"))
    print("Figures:")
    lift_panels(summary, "closure50", [0.10], args.figures, "fig1_ap_lift_10pct")
    recall_figure(read(FINAL / "degree_recall_closure50_10pct.csv"), args.figures,
                  "fig2_degree_recall_10pct")
    replicates = read(FINAL / "replicates" / "network_summary.csv")
    replicate_figure(replicates, args.figures, "fig3_replicates_jaccard_vs_aa")
    lift_panels(summary, "closure50", FRACTIONS, args.figures, "figA1_ap_lift_all_fractions")
    lift_panels(summary, "original", [0.10], args.figures, "figA2_ap_lift_no_triangles")
    print("Tables:")
    write_tables(summary, read(FINAL / "reversals.csv"), replicates, args.tables)


if __name__ == "__main__":
    main()
