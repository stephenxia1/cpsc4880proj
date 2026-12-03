"""Figures for the paper. Run: python paper/figures/make_figures.py (needs matplotlib).

Study 1 values are transcribed from reports/project-overview-and-progress-report.md on branch
deepscholar-mot-het (commit 2816e7b); no per-paper outputs were committed for that study.
Study 2 values are read from reports/sweeps/hopq-multiquestion.json (pre-registered analysis).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

for f in ("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf",
          "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-bold.otf",
          "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-italic.otf"):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "TeX Gyre Termes", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": "#666666", "axes.linewidth": 0.6, "xtick.color": "#444444",
    "ytick.color": "#444444", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
TEXT, MUTED = "#191919", "#666666"
OURS, BASE = "#257de0", "#666666"   # validated categorical slot 1; neutral for baselines


def study1():
    # name: (DS-Bench citation precision Selene/Mistral, ResearchQA coverage Selene/Mistral (%),
    #        ResearchQA mean words, is_baseline)
    systems = {
        "Simple RAG":       ((0.643, 0.726), (63.13, 55.12), 720, True),
        "DeepScholar-base": ((0.413, 0.527), (69.43, 60.20), 1039, True),
        "Per-seed, w/o outline": ((0.434, 0.533), (68.84, 59.14), 1051, False),
        "W/ summary":       ((0.619, 0.727), (67.74, 56.11), 874, False),
        "Ours":             ((0.698, 0.814), (65.23, 55.19), 708, False),
    }
    mean = lambda p: sum(p) / 2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 1.44), constrained_layout=True)
    offsets_a = {"Simple RAG": (4, -9), "DeepScholar-base": (-5, -8), "Per-seed, w/o outline": (-5, 7),
                 "W/ summary": (4, -9), "Ours": (5, 2)}
    offsets_b = {"Simple RAG": (5, -3), "DeepScholar-base": (-7, 3), "Per-seed, w/o outline": (-7, -6),
                 "W/ summary": (5, -3), "Ours": (5, -3)}
    for name, (prec, cov, words, base) in systems.items():
        color = BASE if base else OURS
        marker = "s" if base else "o"
        for ax, x, y, off in ((ax1, mean(cov), mean(prec), offsets_a[name]),
                              (ax2, words, mean(cov), offsets_b[name])):
            ax.scatter(x, y, s=34, c=color, marker=marker, edgecolors="white", linewidths=1.0, zorder=3)
            ha = "right" if off[0] < 0 else "left"
            ax.annotate(name, (x, y), xytext=off, textcoords="offset points", ha=ha, va="center",
                        fontsize=7.5, color=TEXT)
    ax1.set_xlabel("ResearchQA rubric coverage (%)")
    ax1.set_ylabel("DS-Bench precision")
    ax1.set_title("(a) Cross-benchmark trade-off", loc="left")
    ax1.set_xlim(58.2, 66.2); ax1.set_ylim(0.38, 0.82)
    ax2.set_xlabel("ResearchQA mean answer length (words)")
    ax2.set_ylabel("ResearchQA coverage (%)")
    ax2.set_title("(b) Coverage and answer length", loc="left")
    ax2.set_xlim(650, 1110); ax2.set_ylim(58.2, 66.2)
    for ax in (ax1, ax2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.savefig(OUT / "fig_tradeoff.pdf")
    plt.close(fig)


def study2():
    data = json.loads((ROOT / "reports/sweeps/hopq-multiquestion.json").read_text())["preregistered"]
    qs = data["questions"]
    comps = [("mot_hop_d1", "mot", "1S+3C \u2212 4S"),
             ("mot_hop_d1", "mot_search1", "1S+3C \u2212 1S"),
             ("mot_hop_chain_d2", "mot_hop_d1", "Chain \u2212 1S+3C")]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.28), sharey=True, constrained_layout=True)
    for ax, (metric, title) in zip(axes, (("coverage4", "(a) Rubric coverage, four-judge mean"),
                                          ("claim_mistral", "(b) Claim coverage, Mistral-Small-24B"))):
        for row, (a, b, label) in enumerate(comps):
            diffs = [s[a][metric] - s[b][metric] for s in qs.values()
                     if a in s and b in s and s[a][metric] is not None and s[b][metric] is not None]
            y = len(comps) - 1 - row
            # Dodge points closer than 1.2 points so every question stays visible.
            ys, last, flip = [], None, 1
            for d in sorted(diffs):
                if last is not None and d - last < 1.2:
                    ys.append(y + 0.13 * flip); flip = -flip
                else:
                    ys.append(y); flip = 1
                last = d
            ax.scatter(sorted(diffs), ys, s=30, c=OURS, edgecolors="white", linewidths=1.0,
                       zorder=3, alpha=0.9)
            m = sum(diffs) / len(diffs)
            ax.plot([m, m], [y - 0.28, y + 0.28], color=TEXT, lw=1.6, zorder=4)
            ax.text(21.5, y, f"n = {len(diffs)}", va="center", ha="left", fontsize=7.5, color=MUTED,
                    style="italic")
        ax.axvline(0, color=MUTED, lw=0.8, zorder=2)
        ax.set_xlim(-21, 21)
        ax.set_xlabel("Paired difference (points)")
        ax.set_title(title, loc="left")
        ax.set_yticks(range(len(comps)))
        ax.set_yticklabels([c[2] for c in reversed(comps)])
        ax.set_ylim(-0.6, len(comps) - 0.4)
        ax.grid(axis="y", visible=False)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.savefig(OUT / "fig_hops.pdf")
    plt.close(fig)


def _box(ax, x, y, w, h, text, changed, fontsize=6.6, dashed=False):
    from matplotlib.patches import FancyBboxPatch
    face = "#e3eefb" if changed else "white"
    edge = OURS if changed else MUTED
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor=face, edgecolor=edge, linewidth=0.9 if changed else 0.7,
                                linestyle="--" if dashed else "-", zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=TEXT, zorder=3, linespacing=1.1)


def _arrow(ax, x0, x1, y, color=MUTED):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.7, shrinkA=0, shrinkB=0,
                                mutation_scale=6), zorder=1)


def pipeline_diagram():
    """DeepScholar-base and v4 aligned stage by stage; changed or added stages are shaded."""
    cols = [1.05, 2.0, 2.95, 3.9, 4.85, 5.8, 6.75]
    w, h = 0.78, 0.64
    base = ["Keyword\nsearch\n(round 1)", "Keyword\nsearch\n(round 2)", "Relevance\nfilter", None,
            "Pairwise\nreranking", None, "Write from\npapers and\nsummary"]
    ours = ["Keyword\nsearch\n(round 1)", "Queries for\nuncovered\nsubtopics", "Relevance\nfilter",
            "Citation\nsearch from\n8 seeds", "All if ≤30,\nelse listwise\nreranking",
            "Thematic\noutline", "Write from\npapers and\noutline"]
    changed = [False, True, False, True, True, True, True]
    fig, ax = plt.subplots(figsize=(5.5, 1.2))
    ax.set_xlim(0, 7.25); ax.set_ylim(0.15, 2.05); ax.axis("off")
    for y, row, label, flags in ((1.62, base, "DeepScholar-base", [False] * 7), (0.62, ours, "Ours", changed)):
        ax.text(0.5, y, label, ha="right", va="center", fontsize=7.5, color=TEXT, fontweight="bold")
        present = [i for i, t in enumerate(row) if t]
        for i in present:
            _box(ax, cols[i], y, w, h, row[i], flags[i], fontsize=6.3)
        for a, b in zip(present, present[1:]):
            _arrow(ax, cols[a] + w / 2, cols[b] - w / 2, y)
    fig.savefig(OUT / "fig_pipeline.pdf")
    plt.close(fig)


def study2_configs():
    """The four retrieval configurations of Study 2, four retrieval calls each."""
    rows = [("4S", "KKKK", False), ("1S+3C", "KCCC", False), ("1S+3C-chain", "KCCC", True), ("1S", "K", False)]
    fig, ax = plt.subplots(figsize=(3.6, 1.25))
    ax.set_xlim(0, 4.9); ax.set_ylim(0.2, 4.35); ax.axis("off")
    w, h = 0.62, 0.62
    for r, (name, calls, chained) in enumerate(rows):
        y = 3.8 - r
        ax.text(0.95, y, name, ha="right", va="center", fontsize=7.5, color=TEXT)
        for k in range(4):
            x = 1.45 + 0.95 * k
            if k < len(calls):
                kind = calls[k]
                _box(ax, x, y, w, h, "Keyword" if kind == "K" else "Citation", kind == "C", fontsize=6.2)
                if k > 0:
                    _arrow(ax, x - 0.95 + w / 2, x - w / 2, y,
                           color=OURS if (chained and kind == "C") else MUTED)
            else:
                _box(ax, x, y, w, h, "unused", False, fontsize=6.2, dashed=True)
    fig.savefig(OUT / "fig_configs.pdf")
    plt.close(fig)


if __name__ == "__main__":
    study1()
    study2()
    pipeline_diagram()
    study2_configs()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
