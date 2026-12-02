"""Stage 4 charts (phone-readable, 1080 px wide).

results/stage4_chart.png       - duplicates served at <=5% wrong: Quora pairs quora_ce never saw, and PAWS
results/stage4_types_chart.png - share of Stage 1 trap pairs each system still serves
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
OURS, OTHER = "#2a78d6", "#b8b7b1"
plt.rcParams.update({"font.size": 15, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})

SYSTEMS = [  # (key, label, ours, may have seen test)
    ("cosine", "Cosine threshold", False, False),
    ("bge_reranker", "Off-the-shelf reranker (bge)", False, True),
    ("guard", "Hand-written word guard", False, False),
    ("wordfilter", "Learned word filter", False, False),
    ("quora_ce", "quora-distilroberta (82M)*", False, True),
    ("verifier:main", "Our verifier, small (22M)", True, False),
    ("verifier:main_drb", "Our verifier, same size (82M)", True, False),
]


def _bars(ax, rows, title):
    y = np.arange(len(SYSTEMS))[::-1]
    for yi, (key, _, ours, seen) in zip(y, SYSTEMS):
        r = rows.get(key)
        reuse = None if r is None or pd.isna(r["reuse"]) else float(r["reuse"])
        if reuse is None:
            ax.text(0.01, yi, "can't reach 5% wrong", va="center", color=MUTED, fontsize=13)
            continue
        ax.barh(yi, reuse, height=0.62, color=OURS if ours else OTHER,
                hatch="//" if seen else None, edgecolor=SURFACE, linewidth=0)
        if not pd.isna(r.get("reuse_lo", np.nan)):
            ax.errorbar(reuse, yi, xerr=[[reuse - r["reuse_lo"]], [r["reuse_hi"] - reuse]],
                        fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
        wrong = r["measured_wrong"]
        note = f"{reuse:.0%}  ({wrong:.1%} wrong)"
        ax.text(reuse + 0.03, yi, note, va="center", fontsize=13,
                color="#c0392b" if wrong > 0.06 else INK, fontweight="bold" if ours else "normal")
    ax.set_title(title, loc="left", fontsize=16, color=INK, pad=10)
    ax.set_xlim(0, 1.05)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    return y


def headline():
    pairs = pd.read_csv(RES / "stage4_pairs.csv")
    unseen = pd.read_csv(RES / "stage4_unseen.csv")
    quora = {r.system: r._asdict() for r in unseen[unseen.budget == 0.05].itertuples()}
    paws_df = pairs[(pairs.test_set == "test_paws") & (pairs.budget == 0.05)]
    paws = {r.system: r._asdict() for r in paws_df.itertuples()}

    fig, axes = plt.subplots(2, 1, figsize=(10.8, 11), sharex=True)
    y = _bars(axes[0], quora, "Real Quora pairs that quora-distilroberta never trained on")
    _bars(axes[1], paws, "PAWS look-alikes (same words, different meaning)")
    for ax in axes:
        ax.set_yticks(y, [s[1] for s in SYSTEMS])
        for lbl, s in zip(ax.get_yticklabels(), SYSTEMS):
            lbl.set_fontweight("bold" if s[2] else "normal")
    axes[1].set_xlabel("Share of true duplicates answered from cache")
    fig.suptitle("Answers served from cache while keeping wrong answers to about 5%",
                 x=0.01, ha="left", fontsize=19, fontweight="bold", color=INK)
    fig.text(0.01, 0.01, "Hatched = may have trained on Quora test pairs (*checked: it saw 67% of them).\n"
             "Red = more than 1 point over the 5% budget on test.  Whiskers = 95% CI.", fontsize=12, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(RES / "stage4_chart.png", dpi=100)
    plt.close(fig)


TYPES = [("number", "Number changed"), ("unit", "Unit changed"), ("negation", "Negation added"),
         ("entity", "Name/place changed"), ("antonym", "Antonym swapped"), ("role_swap", "Who-did-what swapped"),
         ("word_sense", "Same word, other meaning"),
         ("ctrl_reword", "Harmless reword"), ("ctrl_symmetric", "Harmless reorder"),
         ("ctrl_contraction", "Harmless contraction")]
TYPE_SYS = [("guard", "Word\nguard"), ("wordfilter", "Word\nfilter"), ("quora_ce", "quora-\ndistilroberta"),
            ("verifier:heldout", "Ours,\nheld-out†"), ("verifier:main", "Ours\n22M"), ("verifier:main_drb", "Ours\n82M")]


def types_chart():
    t = pd.read_csv(RES / "stage4_types.csv")
    piv = t.pivot_table(index="type", columns="system", values="pass_rate")
    seen = t.set_index(["system", "type"])["seen_in_training"]
    M = np.array([[piv.loc[k, s] for s, _ in TYPE_SYS] for k, _ in TYPES])

    fig, ax = plt.subplots(figsize=(10.8, 9.5))
    n_trap = 7
    for i, (k, _) in enumerate(TYPES):
        for j, (s, _) in enumerate(TYPE_SYS):
            v = M[i, j]
            trap = i < n_trap
            bad = v if trap else 1 - v  # how far from the right answer
            color = plt.cm.Oranges(0.15 + 0.75 * min(bad / 0.3, 1)) if bad > 0.005 else "#eaf2fb"
            ax.add_patch(plt.Rectangle((j, i), 0.96, 0.92, color=color, linewidth=0))
            unseen = trap and not bool(seen.get((s, k), True)) and s.startswith("verifier")
            ax.text(j + 0.48, i + 0.48, f"{v:.0%}" + ("†" if unseen else ""), ha="center", va="center",
                    fontsize=15, color=INK, fontweight="bold" if bad > 0.05 else "normal")
    ax.axhline(n_trap - 0.04, color=INK, linewidth=1.5)
    ax.set_xlim(0, len(TYPE_SYS))
    ax.set_ylim(len(TYPES), 0)
    ax.set_xticks(np.arange(len(TYPE_SYS)) + 0.48, [s[1] for s in TYPE_SYS], fontsize=13)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(TYPES)) + 0.46, [x[1] for x in TYPES])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.suptitle("Share of pairs each system serves from cache", x=0.01, ha="left",
                 fontsize=19, fontweight="bold", color=INK)
    fig.text(0.01, 0.94, "Top 7 rows are traps (should be 0%). Bottom 3 are harmless (should be 100%). "
             "Orange = wrong.", fontsize=13, color=MUTED)
    fig.text(0.01, 0.01, "† held-out model never saw antonym or who-did-what edits in training; "
             "no model saw word-sense edits.\nAll at the threshold for ≤5% wrong answers on Quora dev data.",
             fontsize=12, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(RES / "stage4_types_chart.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    headline()
    types_chart()
    print("wrote results/stage4_chart.png, results/stage4_types_chart.png")
