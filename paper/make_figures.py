"""Figures for the paper, drawn only from the saved result files.

python paper/make_figures.py   (from the repository root)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "figures")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})


def eer_by_layer() -> None:
    res = json.load(open(os.path.join(ROOT, "results", "results.json")))
    itw = json.load(open(os.path.join(ROOT, "results", "in_the_wild", "itw_results.json")))
    layers = [3, 6, 9, 12]
    series = [("Clean", "#1F4E9C", "o", lambda k: res["seed_summary"][k]["clean"]["eer"]["mean"]),
              ("Opus 16 kbps", "#5FA65A", "^", lambda k: res["seed_summary"][k]["opus16"]["eer"]["mean"]),
              ("Phone line", "#E3A800", "s", lambda k: res["seed_summary"][k]["phone"]["eer"]["mean"]),
              ("Phone + noise", "#C8102E", "D", lambda k: res["seed_summary"][k]["phone_noise15"]["eer"]["mean"]),
              ("In-the-Wild", "#3A3A3A", "v", lambda k: itw["seed_summary"][k]["eer"]["mean"])]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for name, col, mk, get in series:
        ys = [100 * get("wavlm_l%d+mlp" % l) for l in layers]
        ax.plot(layers, ys, color=col, linewidth=2, marker=mk, markersize=4.5, markeredgecolor="white",
                markeredgewidth=0.8, label=name)
    ax.set_xticks(layers)
    ax.set_xlabel("WavLM Base+ hidden layer (MLP head)")
    ax.set_ylabel("EER (%), mean of 3 seeds")
    ax.set_ylim(0, 32)
    ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=2, handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "eer_by_layer.pdf"))
    plt.close(fig)


def padding_effect() -> None:
    # Demo (one unpadded clip, float32) against the v0.3 batched features (zero-padded to the longest clip of
    # each batch of 48), on the 920 check clips; values from the v0.3 parity report (README, padding paragraph).
    groups = ["< 2 s", "2-3 s", "3-4 s", "4 s (cut)"]
    gap = [2.98, 1.07, 0.41, 0.01]
    agree = [89.0, 96.8, 99.1, 100.0]
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    bars = ax.bar(groups, gap, width=0.6, color="#1F4E9C")
    for b, g, a in zip(bars, gap, agree):
        ax.text(b.get_x() + b.get_width() / 2, g + 0.06, "%.2f\n(%.1f%% agree)" % (g, a), ha="center",
                va="bottom", fontsize=6.5, color=INK)
    ax.set_ylim(0, 3.9)
    ax.set_ylabel("mean |$\\Delta$LLR|")
    ax.set_xlabel("clip length (zero-padded in the batch unless cut at 4 s)")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "padding_effect.pdf"))
    plt.close(fig)


BLUE, YELLOW, RED, GREEN = "#1F4E9C", "#E3A800", "#C8102E", "#5FA65A"
WAVLM = [("wavlm_l3", "L3"), ("wavlm_l6", "L6"), ("wavlm_l9", "L9"), ("wavlm_l12", "L12")]


def itw_calibration() -> None:
    """Left: Cllr and minCllr on In-the-Wild (mean of three seeds). Right: Cllr after refitting the two-parameter
    LLR map on n In-the-Wild clips from other speakers (mean over seeds and 20 speaker splits)."""
    itw = json.load(open(os.path.join(ROOT, "results", "in_the_wild", "itw_results.json")))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    keys = ["%s+%s" % (k, c) for k, _ in WAVLM for c in ("logreg", "mlp")]
    labels = ["%s %s" % (n, "LR" if c == "logreg" else "MLP") for _, n in WAVLM for c in ("logreg", "mlp")]
    x = range(len(keys)); w = 0.38
    ax = axes[0]
    ax.grid(axis="y", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax.bar([i - w / 2 for i in x], [itw["seed_summary"][k]["cllr"]["mean"] for k in keys], w, color=RED,
           label="Cllr (calibration fitted on ASVspoof)")
    ax.bar([i + w / 2 for i in x], [itw["seed_summary"][k]["min_cllr"]["mean"] for k in keys], w, color=BLUE,
           label="minCllr (best possible calibration)")
    ax.axhline(1, color=MUTED, lw=0.8, ls="--")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("bits"); ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax = axes[1]
    ax.grid(axis="y", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    sizes = ["100", "500", "2000"]
    for (k, n), col in zip(WAVLM, (YELLOW, BLUE, GREEN, RED)):
        key = k + "+mlp"
        before = itw["seed_summary"][key]["cllr"]["mean"]
        after = [itw["recalibration"][key][s]["cllr"] for s in sizes]
        ax.plot([0, 1, 2, 3], [before] + after, color=col, marker="o", lw=1.8, ms=4, label=n + " MLP")
        ax.axhline(itw["recalibration"][key]["2000"]["min_cllr"], color=col, lw=0.8, ls=":")
    ax.axhline(1, color=MUTED, lw=0.8, ls="--")
    ax.set_yscale("log"); ax.set_ylim(0.4, 40)
    ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["none\n(ASVspoof dev)", "100", "500", "2,000"])
    ax.set_xlabel("In-the-Wild clips used to refit the calibration")
    ax.set_ylabel("Cllr, other speakers (bits)")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(OUT, "itw_calibration.pdf"))
    plt.close(fig)


def itw_errors() -> None:
    """Error direction on In-the-Wild: threshold fixed at the ASVspoof dev EER point (seed 42) against a threshold
    refitted on 2,000 In-the-Wild clips from other speakers (mean over seeds and splits)."""
    itw = json.load(open(os.path.join(ROOT, "results", "in_the_wild", "itw_results.json")))
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    ax.grid(axis="x", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    rows = [(k + "+" + c, "%s %s" % (n, "LR" if c == "logreg" else "MLP")) for k, n in WAVLM for c in ("logreg", "mlp")]
    for i, (key, lab) in enumerate(rows):
        d = itw["runs"][key]["dev_eer_threshold"]
        r = itw["recalibration"][key]["2000"]
        ax.plot([100 * d["false_alarm"], 100 * r["false_alarm"]], [i - 0.15, i - 0.15], color=RED, lw=1, alpha=0.5)
        ax.plot([100 * d["miss"], 100 * r["miss"]], [i + 0.15, i + 0.15], color=BLUE, lw=1, alpha=0.5)
        ax.scatter(100 * d["false_alarm"], i - 0.15, color=RED, marker="o", s=22, zorder=3,
                   label="real called fake, ASVspoof threshold" if i == 0 else None)
        ax.scatter(100 * r["false_alarm"], i - 0.15, facecolor="white", edgecolor=RED, marker="o", s=22, zorder=3,
                   label="real called fake, refitted on 2,000 clips" if i == 0 else None)
        ax.scatter(100 * d["miss"], i + 0.15, color=BLUE, marker="s", s=20, zorder=3,
                   label="fake missed, ASVspoof threshold" if i == 0 else None)
        ax.scatter(100 * r["miss"], i + 0.15, facecolor="white", edgecolor=BLUE, marker="s", s=20, zorder=3,
                   label="fake missed, refitted on 2,000 clips" if i == 0 else None)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows]); ax.invert_yaxis()
    ax.set_xlabel("In-the-Wild clips (%)"); ax.set_xlim(0, 100)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=7, ncol=2, loc="upper center")
    fig.set_size_inches(7.0, 3.0)
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.85))
    fig.savefig(os.path.join(OUT, "itw_errors.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    eer_by_layer()
    padding_effect()
    itw_calibration()
    itw_errors()
    print("figures written to", OUT)
