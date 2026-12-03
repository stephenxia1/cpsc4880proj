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
        "v1":               ((0.434, 0.533), (68.84, 59.14), 1051, False),
        "v5":               ((0.619, 0.727), (67.74, 56.11), 874, False),
        "v4 (full)":        ((0.698, 0.814), (65.23, 55.19), 708, False),
    }
    mean = lambda p: sum(p) / 2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 1.52), constrained_layout=True)
    offsets_a = {"Simple RAG": (4, -9), "DeepScholar-base": (-5, -8), "v1": (-5, 7), "v5": (4, -9),
                 "v4 (full)": (5, 2)}
    offsets_b = {"Simple RAG": (5, -3), "DeepScholar-base": (-7, 3), "v1": (-7, -6), "v5": (5, -3),
                 "v4 (full)": (5, -3)}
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
    comps = [("mot_hop_d1", "mot", "Hops \u2212 four searches"),
             ("mot_hop_d1", "mot_search1", "Hops \u2212 one search"),
             ("mot_hop_chain_d2", "mot_hop_d1", "Forced chain \u2212 hops")]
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


if __name__ == "__main__":
    study1()
    study2()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
