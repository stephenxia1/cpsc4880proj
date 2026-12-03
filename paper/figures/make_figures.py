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
    """(a) DeepScholar-Bench: our method against DeepScholar-base on every metric.
    (b) ResearchQA rubric coverage against mean answer length."""
    # metric: (DeepScholar-base, ours, paired wins-losses of ours where reported). Judged metrics give
    # (Selene-1-Mini, Mistral-Small-24B); bars show their mean and ticks mark each judge.
    metrics = [
        ("Reference\ncoverage", (0.192,), (0.276,), "30–5"),
        ("Document\nimportance", (0.223,), (0.424,), "36–13"),
        ("Nugget\ncoverage", (0.187, 0.311), (0.216, 0.311), None),
        ("Organization", (0.655, 0.509), (0.866, 0.634), None),
        ("Citation\nprecision", (0.413, 0.527), (0.698, 0.814), "52–4"),
        ("Claim\ncoverage", (0.234, 0.578), (0.382, 0.850), "51–3"),
    ]
    mean = lambda v: sum(v) / len(v)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 1.68), constrained_layout=True,
                                   gridspec_kw={"width_ratios": [3.1, 1.9]})
    w = 0.36
    for i, (name, base, ours, wl) in enumerate(metrics):
        for dx, vals, color, label in ((-w / 2 - 0.01, base, BASE, "DeepScholar-base"),
                                       (w / 2 + 0.01, ours, OURS, "Ours")):
            ax1.bar(i + dx, mean(vals), width=w, color=color, label=label if i == 0 else None, zorder=2)
        if wl:
            ax1.text(i + w / 2 + 0.01, mean(ours) + 0.02, wl, ha="center", va="bottom", fontsize=6.6,
                     color=TEXT)
    ax1.set_xticks(range(len(metrics)))
    ax1.set_xticklabels([m[0] for m in metrics], fontsize=6.8)
    ax1.tick_params(axis="x", length=0)
    ax1.set_ylim(0, 0.9); ax1.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax1.set_ylabel("Score")
    ax1.grid(axis="x", visible=False)
    ax1.set_title("(a) DeepScholar-Bench", loc="left")
    ax1.legend(loc="upper left", frameon=False, ncol=2, handlelength=1.0, columnspacing=1.0,
               borderaxespad=0.1, fontsize=7)

    # (b) ResearchQA: mean of the two judges.
    systems = {
        "Simple RAG":       ((63.13, 55.12), 720, True, (6, -5)),
        "DeepScholar-base": ((69.43, 60.20), 1039, True, (-6, 5)),
        "Per-seed, w/o outline": ((68.84, 59.14), 1051, False, (-6, -6)),
        "W/ summary":       ((67.74, 56.11), 874, False, (6, -6)),
        "Ours":             ((65.23, 55.19), 708, False, (6, 5)),
    }
    for name, (cov, words, base, off) in systems.items():
        color = BASE if base else OURS
        ax2.scatter(words, mean(cov), s=30, c=color, marker="s" if base else "o",
                    edgecolors="white", linewidths=1.0, zorder=3)
        ax2.annotate(name, (words, mean(cov)), xytext=off, textcoords="offset points",
                     ha="right" if off[0] < 0 else "left", va="center", fontsize=6.6, color=TEXT)
    ax2.set_xlabel("Mean answer length (words)")
    ax2.set_ylabel("Coverage (%)")
    ax2.set_title("(b) ResearchQA", loc="left")
    ax2.set_xlim(640, 1120); ax2.set_ylim(57.6, 66.4)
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
    fig, ax = plt.subplots(figsize=(5.5, 1.12))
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
