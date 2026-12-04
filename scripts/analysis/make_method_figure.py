# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.10.3", "networkx==3.4.2"]
# ///
"""Draw the webpage's method figure: one toy network under the three hiding rules.

Run from the repository root: uv run scripts/analysis/make_method_figure.py

Hides the same number of edges in each panel with the repo's own samplers
(scripts/masks/) and a fixed seed. Writes docs/figures/method.png.
"""

import argparse
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for `scripts.*`
from scripts.masks.hide_friendships_hub_focused import sample_hub_focused  # noqa: E402
from scripts.masks.hide_friendships_low_degree_focused import sample_low_degree_focused  # noqa: E402
from scripts.masks.hide_friendships_random import sample_uniform  # noqa: E402

NODES, GRAPH_SEED, LAYOUT_SEED = 30, 4, 3
# Mask seed 62: of seeds 0-199, the one where each panel's mean degree sum of hidden
# edges is closest to that rule's median (medians: uniform 11.8, hub 13.5, low-degree 10.1),
# so the picture shows a typical draw rather than a lucky or unlucky one.
MASK_SEED = 62
HIDE_SHARE = 0.20
RULES = [("Uniform", sample_uniform), ("Hub-focused", sample_hub_focused),
         ("Low-degree-focused", sample_low_degree_focused)]
KEPT, HIDDEN, NODE = "#c8c8c8", "#D55E00", "#3a3a3a"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("docs/figures/method.png"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists; choose a new --output path.")

    # Small network with a few hubs and many triangles.
    g = nx.powerlaw_cluster_graph(NODES, 2, 0.6, seed=GRAPH_SEED)
    edges = sorted(tuple(sorted(e)) for e in g.edges)
    count = round(HIDE_SHARE * len(edges))
    pos = nx.spring_layout(g, seed=LAYOUT_SEED, k=0.45)
    sizes = [14 * g.degree(n) for n in g.nodes]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), facecolor="white")
    for ax, (title, sample) in zip(axes, RULES):
        hidden_idx = set(sample(edges, count, random.Random(MASK_SEED)))
        kept = [e for i, e in enumerate(edges) if i not in hidden_idx]
        hidden = [edges[i] for i in sorted(hidden_idx)]
        nx.draw_networkx_edges(g, pos, edgelist=kept, ax=ax, edge_color=KEPT, width=0.9)
        nx.draw_networkx_edges(g, pos, edgelist=hidden, ax=ax, edge_color=HIDDEN, width=1.8, style=(0, (3, 2)))
        nx.draw_networkx_nodes(g, pos, ax=ax, node_size=sizes, node_color=NODE, linewidths=0)
        ax.set_title(title, fontsize=11)
        ax.set_axis_off()
        print(f"{title}: hid {len(hidden)} of {len(edges)} edges")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=200, facecolor="white")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
