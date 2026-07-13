#!/usr/bin/env python3
"""Create submission-grade AAAI figures from existing CalibGuard artifacts."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

COLORS = {
    "navy": "#355C7D",
    "blue": "#6C9BCF",
    "teal": "#67A9A3",
    "green": "#79A878",
    "sand": "#D8B365",
    "orange": "#D98E5F",
    "red": "#C96A6A",
    "neutral": "#B8BDC5",
    "light": "#EEF1F4",
    "dark": "#25313C",
}

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def save_all(fig: plt.Figure, stem: str) -> None:
    for ext, kwargs in {
        "pdf": {},
        "svg": {},
        "png": {"dpi": 300},
        "tiff": {"dpi": 600},
    }.items():
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def panel_label(ax, label: str) -> None:
    ax.text(-0.06, 1.02, label, transform=ax.transAxes, fontweight="bold", fontsize=9,
            va="top", ha="left", color=COLORS["dark"])


def rounded_box(ax, xy, width, height, text, face, edge, fontsize=7.2):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        linewidth=1.1, facecolor=face, edgecolor=edge,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center",
            fontsize=fontsize, color=COLORS["dark"], linespacing=1.15)
    return patch


def arrow(ax, start, end, color=None, style="-|>", lw=1.15):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=9,
                                linewidth=lw, color=color or COLORS["dark"]))


def make_overview() -> None:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.7),
                                  gridspec_kw={"width_ratios": [1.45, 1.0]})
    for a in (ax, ax2):
        a.set_axis_off()

    panel_label(ax, "a")
    rounded_box(ax, (0.02, 0.61), 0.20, 0.20, "Online calibration\nestimator", COLORS["light"], COLORS["navy"])
    rounded_box(ax, (0.31, 0.61), 0.20, 0.20, "Candidate\nextrinsic $T^p$", "#F4F1EB", COLORS["sand"])
    rounded_box(ax, (0.60, 0.55), 0.27, 0.32, "CalibGuard\npre-writeback\nrisk controller", "#E7F1EF", COLORS["teal"], 7.5)
    arrow(ax, (0.22, 0.71), (0.31, 0.71))
    arrow(ax, (0.51, 0.71), (0.60, 0.71))

    rounded_box(ax, (0.12, 0.12), 0.20, 0.18, "Accept\nwrite back", "#EAF2E8", COLORS["green"])
    rounded_box(ax, (0.40, 0.12), 0.20, 0.18, "Defer\nkeep current", "#F1F2F4", COLORS["neutral"])
    rounded_box(ax, (0.68, 0.12), 0.20, 0.18, "Flag\nrisk pattern", "#F6EAE7", COLORS["red"])
    arrow(ax, (0.68, 0.55), (0.22, 0.30), COLORS["green"])
    arrow(ax, (0.72, 0.55), (0.50, 0.30), COLORS["neutral"])
    arrow(ax, (0.77, 0.55), (0.78, 0.30), COLORS["red"])
    ax.text(0.45, 0.96, "Decision occurs before downstream effects are visible",
            ha="center", va="center", fontsize=7.4, fontweight="bold", color=COLORS["dark"])
    ax.set_xlim(0, 0.92)
    ax.set_ylim(0, 1)

    panel_label(ax2, "b")
    ax2.text(0.5, 0.94, "Strict information boundary", ha="center", va="center",
             fontsize=8, fontweight="bold", color=COLORS["dark"])
    rounded_box(ax2, (0.04, 0.52), 0.40, 0.31,
                "LEGAL FOR EXECUTION\n\nCurrent/proposed pose\nRaw sensor observations\nSemantic + projection\nsupport\nMulti-camera + temporal\nevidence",
                "#E7F1EF", COLORS["teal"], 5.4)
    rounded_box(ax2, (0.56, 0.52), 0.40, 0.31,
                "OFFLINE EVALUATION ONLY\n\nGround-truth boxes\nPost-writeback metrics\nEffect labels\nLabel-aware oracle",
                "#F6EAE7", COLORS["red"], 5.4)
    ax2.plot([0.50, 0.50], [0.47, 0.88], color=COLORS["dark"], lw=1.2, ls=(0, (3, 2)))
    ax2.text(0.50, 0.43, "No label leakage", ha="center", va="top", fontsize=7,
             fontweight="bold", color=COLORS["red"])
    ax2.text(0.50, 0.20,
             "Offline labels measure whether the decision was correct;\nthey never determine the online action.",
             ha="center", va="center", fontsize=7, color=COLORS["dark"])
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    fig.subplots_adjust(wspace=0.05)
    save_all(fig, "fig1_system_overview")


def make_observability() -> None:
    table = pd.read_csv(ROOT / "outputs/stage24a_pairwise_separability_table.csv")
    t1 = table[(table.task == "T1_harmful_vs_safe") & (table.subset == "heldout")].iloc[0]
    t2 = table[(table.task == "T2_beneficial_vs_no_risk") & (table.subset == "heldout")].iloc[0]
    b = pd.read_csv(ROOT / "outputs/stage24b_false_moat_suppression_diagnostic.csv")
    b_row = b[(b["row_type"] == "beneficial_vs_no_risk_metric") & (b["subset"] == "heldout")]
    if len(b_row) != 1:
        raise ValueError("Expected one held-out Stage24B metric row")
    auc_b = float(b_row.iloc[0]["auc"])
    ap_b = float(b_row.iloc[0]["ap"])

    fig = plt.figure(figsize=(7.15, 3.15))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.1, 1.25], wspace=0.38)
    ax1, ax2, ax3 = [fig.add_subplot(gs[0, i]) for i in range(3)]

    panel_label(ax1, "a")
    labels = ["Harmful\nvs safe", "Beneficial\nvs neutral", "Targeted utility\nvs neutral"]
    aucs = [float(t1.auc), float(t2.auc), auc_b]
    aps = [float(t1.ap), float(t2.ap), ap_b]
    x = np.arange(3)
    w = 0.34
    ax1.bar(x - w/2, aucs, w, color=[COLORS["navy"], COLORS["sand"], COLORS["orange"]], label="AUC")
    ax1.bar(x + w/2, aps, w, color=[COLORS["blue"], "#E4C998", "#E6B29A"], label="AP")
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Held-out score")
    ax1.set_xticks(x, labels)
    ax1.tick_params(axis="x", labelsize=5.8)
    ax1.legend(loc="upper right", ncol=2, fontsize=6.2)
    ax1.axhline(0.5, color=COLORS["neutral"], lw=0.8, ls="--")
    for i, (a, p) in enumerate(zip(aucs, aps)):
        ax1.text(i-w/2, a+0.025, f"{a:.3f}", ha="center", fontsize=5.8)
        ax1.text(i+w/2, p+0.025, f"{p:.3f}", ha="center", fontsize=5.8)
    ax1.set_title("Held-out discrimination", loc="left", fontweight="bold", pad=8)

    panel_label(ax2, "b")
    methods = ["Rank-0\nscore", "Split-stable\nvariant", "Targeted\nutility"]
    counts = np.array([[77, 0, 423], [80, 1, 419], [85, 10, 405]])
    bottom = np.zeros(3)
    for j, (name, color) in enumerate([("Beneficial", COLORS["green"]), ("Harmful", COLORS["red"]), ("Neutral", COLORS["neutral"])]):
        ax2.bar(np.arange(3), counts[:, j], bottom=bottom, color=color, width=0.68, label=name)
        bottom += counts[:, j]
    ax2.set_ylim(0, 535)
    ax2.set_ylabel("Held-out top-500 composition")
    ax2.set_xticks(np.arange(3), methods)
    ax2.tick_params(axis="x", labelsize=5.8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.00), fontsize=6.1)
    for i in range(3):
        ax2.text(i, counts[i, 0]/2, str(counts[i, 0]), ha="center", va="center", fontsize=6, color="white", fontweight="bold")
        ax2.text(i, 500-counts[i, 2]/2, str(counts[i, 2]), ha="center", va="center", fontsize=6, color=COLORS["dark"])
    ax2.set_title("Top scores remain neutral-dominated", loc="left", fontweight="bold", pad=8)

    panel_label(ax3, "c")
    ax3.set_axis_off()
    ax3.text(0.05, 0.92, "Observed information boundary", fontsize=7.5, fontweight="bold", color=COLORS["dark"])
    ax3.text(0.05, 0.78, "Harmful-risk\nobservability", fontsize=7, color=COLORS["dark"], va="center")
    ax3.add_patch(FancyBboxPatch((0.43, 0.71), 0.48, 0.13, boxstyle="round,pad=0.02",
                                 facecolor="#E7EEF5", edgecolor=COLORS["navy"], lw=1.0))
    ax3.text(0.67, 0.775, "Strong\nAUC 0.980", ha="center", va="center", fontsize=7.2, fontweight="bold", color=COLORS["navy"])
    ax3.text(0.05, 0.52, "Strict-benefit\nobservability", fontsize=7, color=COLORS["dark"], va="center")
    ax3.add_patch(FancyBboxPatch((0.43, 0.45), 0.48, 0.13, boxstyle="round,pad=0.02",
                                 facecolor="#F5EEE3", edgecolor=COLORS["sand"], lw=1.0))
    ax3.text(0.67, 0.515, "Weak\nAUC 0.686", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#8A6630")
    ax3.text(0.05, 0.26, "Implication", fontsize=7.5, fontweight="bold", color=COLORS["dark"])
    ax3.text(0.05, 0.18, "Current evidence supports\nrisk-sensitive deferral more\nstrongly than high-recall\nbenefit selection.", fontsize=7.1, va="top", color=COLORS["dark"], linespacing=1.25)
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    save_all(fig, "fig2_observability_gap")


def make_headroom() -> None:
    methods = ["Frozen\ncontroller", "Held-out\ndiagnostic top-500", "Label-aware\ntop-$m$ oracle"]
    selected = np.array([332, 500, 6280])
    beneficial = np.array([332, 85, 6280])
    harmful = np.array([0, 10, 0])
    neutral = np.array([0, 405, 0])
    precision = beneficial / selected

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.75), gridspec_kw={"width_ratios": [1.28, 1]})
    panel_label(ax1, "a")
    x = np.arange(3)
    ax1.bar(x, beneficial, color=COLORS["green"], width=0.62, label="Beneficial")
    ax1.bar(x, harmful, bottom=beneficial, color=COLORS["red"], width=0.62, label="Harmful")
    ax1.bar(x, neutral, bottom=beneficial+harmful, color=COLORS["neutral"], width=0.62, label="Neutral")
    ax1.set_yscale("symlog", linthresh=100)
    ax1.set_ylabel("Selected candidates (symlog)")
    ax1.set_xticks(x, methods)
    ax1.legend(loc="upper left", ncol=3, fontsize=6.3)
    for i, n in enumerate(selected):
        ax1.text(i, n*1.12 if n > 600 else n+35, f"n={n:,}", ha="center", fontsize=6.2)
    ax1.set_title("Selected-set composition", loc="left", fontweight="bold", pad=8)

    panel_label(ax2, "b")
    colors = [COLORS["teal"], COLORS["orange"], COLORS["sand"]]
    bars = ax2.barh(np.arange(3), precision*100, color=colors, height=0.55)
    ax2.set_xlim(0, 105)
    ax2.set_xlabel("Beneficial fraction among selected (%)")
    ax2.set_yticks(np.arange(3), ["Frozen controller", "Held-out diagnostic", "Offline oracle"])
    ax2.invert_yaxis()
    for bar, p in zip(bars, precision):
        ax2.text(min(bar.get_width()+2, 97), bar.get_y()+bar.get_height()/2, f"{p*100:.1f}%", va="center", fontsize=6.5)
    ax2.text(0.03, -0.25, "Execution-legal", transform=ax2.transAxes, color=COLORS["teal"], fontsize=6.5, fontweight="bold")
    ax2.text(0.55, -0.25, "Offline-label oracle", transform=ax2.transAxes, color="#8A6630", fontsize=6.5, fontweight="bold")
    ax2.set_title("Beneficial fraction", loc="left", fontweight="bold", pad=8)
    save_all(fig, "fig3_candidate_headroom")


if __name__ == "__main__":
    make_overview()
    make_observability()
    make_headroom()
    print(f"Wrote figures to {OUT}")
