#!/usr/bin/env python3
"""Generate CVPR-draft figures for the CalibGuard manuscript.

The script reads the existing result tables and writes figure PDFs/PNGs under
paper/cvpr2027/figures. Labels are paper-facing and avoid project-process terms.
"""

from __future__ import annotations

import csv
from pathlib import Path
import textwrap

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[3]
PAPER_DIR = ROOT / "paper" / "cvpr2027"
FIG_DIR = PAPER_DIR / "figures"
OUT_DIR = ROOT / "outputs"

CB = {
    "blue": "#0077BB",
    "cyan": "#33BBEE",
    "teal": "#009988",
    "orange": "#EE7733",
    "red": "#CC3311",
    "magenta": "#EE3377",
    "grey": "#BBBBBB",
    "darkgrey": "#555555",
    "black": "#000000",
}

matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)


def wrapped(text: str, width: int = 18) -> str:
    return "\n".join(textwrap.wrap(text, width=width))


def add_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    wh: tuple[float, float],
    label: str,
    fc: str = "white",
    ec: str = CB["darkgrey"],
    lw: float = 1.0,
    fontsize: int = 8,
    radius: float = 0.015,
) -> patches.FancyBboxPatch:
    x, y = xy
    w, h = wh
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fontsize)
    return box


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], color: str = CB["darkgrey"]) -> None:
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(arrowstyle="-|>", lw=1.0, color=color, shrinkA=2, shrinkB=2),
    )


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def as_float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default) or default)
    except ValueError:
        return default


def as_int(row: dict[str, str], key: str, default: int = 0) -> int:
    try:
        return int(float(row.get(key, default) or default))
    except ValueError:
        return default


def figure_problem_definition() -> None:
    fig, ax = plt.subplots(figsize=(3.35, 2.45))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    add_box(ax, (0.03, 0.64), (0.22, 0.18), "Online\ncalibration", fc="#E8F3FA", ec=CB["blue"])
    add_box(ax, (0.32, 0.64), (0.22, 0.18), "Candidate\nextrinsic", fc="#F4F7F7", ec=CB["darkgrey"])
    add_box(ax, (0.62, 0.61), (0.31, 0.24), "Pre-writeback\nrisk control", fc="#E9F6F2", ec=CB["teal"], lw=1.2)
    arrow(ax, (0.25, 0.73), (0.32, 0.73))
    arrow(ax, (0.54, 0.73), (0.62, 0.73))

    add_box(ax, (0.05, 0.19), (0.20, 0.16), "Accept\nwriteback", fc="#E9F6F2", ec=CB["teal"])
    add_box(ax, (0.40, 0.19), (0.20, 0.16), "Defer\nkeep current", fc="#F5F5F5", ec=CB["grey"])
    add_box(ax, (0.74, 0.19), (0.20, 0.16), "Flag\nrisk pattern", fc="#FFF2E8", ec=CB["orange"])
    arrow(ax, (0.71, 0.61), (0.15, 0.35), CB["teal"])
    arrow(ax, (0.77, 0.61), (0.50, 0.35), CB["darkgrey"])
    arrow(ax, (0.83, 0.61), (0.84, 0.35), CB["orange"])

    ax.text(0.50, 0.51, "Decision evidence stops before writeback", ha="center", va="center", fontsize=7, color=CB["darkgrey"])
    ax.text(0.50, 0.08, "Downstream labels are used only for offline evaluation", ha="center", va="center", fontsize=7, color=CB["darkgrey"])
    save(fig, "problem_definition")


def figure_method_overview() -> None:
    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    add_box(ax, (0.04, 0.70), (0.25, 0.15), "Alignment\nevidence", fc="#E8F3FA", ec=CB["blue"])
    add_box(ax, (0.04, 0.48), (0.25, 0.15), "Local risk\nevidence", fc="#FFF0EA", ec=CB["red"])
    add_box(ax, (0.04, 0.26), (0.25, 0.15), "Temporal\nsupport", fc="#F3F1FA", ec=CB["magenta"])

    add_box(ax, (0.39, 0.61), (0.28, 0.17), "Positive\nsupport", fc="#F4F7F7", ec=CB["darkgrey"])
    add_box(ax, (0.39, 0.38), (0.28, 0.17), "Risk / uncertainty\nveto", fc="#F4F7F7", ec=CB["darkgrey"], fontsize=7)
    add_box(ax, (0.76, 0.61), (0.20, 0.17), "Accept", fc="#E9F6F2", ec=CB["teal"])
    add_box(ax, (0.76, 0.38), (0.20, 0.17), "Defer", fc="#F5F5F5", ec=CB["grey"])

    arrow(ax, (0.29, 0.78), (0.39, 0.69), CB["blue"])
    arrow(ax, (0.29, 0.56), (0.39, 0.47), CB["red"])
    arrow(ax, (0.29, 0.34), (0.39, 0.47), CB["magenta"])
    arrow(ax, (0.67, 0.70), (0.76, 0.70), CB["teal"])
    arrow(ax, (0.67, 0.47), (0.76, 0.47), CB["darkgrey"])

    ax.text(0.55, 0.90, "Complete evidence required", ha="center", va="center", fontsize=7, color=CB["darkgrey"])
    ax.text(0.55, 0.17, "No post-writeback metric, GT, or detector internals", ha="center", va="center", fontsize=7, color=CB["darkgrey"])
    save(fig, "method_overview")


def figure_strategy_comparison() -> None:
    data = load_csv(OUT_DIR / "stage10_17_full_baseline_ablation_table.csv")
    selected_indices = [0, 1, 2, 3, 9, 10]
    labels = [
        "Direct writeback",
        "Early positive",
        "Positive-only multi-view",
        "Remove risk veto",
        "Intermediate rule",
        "CalibGuard-Rule",
    ]
    selected_rows = [data[i] for i in selected_indices]
    beneficial, harmful, neutral, accepted = [], [], [], []
    for r in selected_rows:
        beneficial.append(int(r["beneficial"]))
        harmful.append(int(r["harmful"]))
        neutral.append(int(r["no_risk_change"]))
        accepted.append(int(r["accepted_rows"]))

    totals = np.array(accepted, dtype=float)
    b = np.array(beneficial) / totals * 100
    h = np.array(harmful) / totals * 100
    n = np.array(neutral) / totals * 100
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(3.35, 2.75))
    ax.barh(y, b, color=CB["teal"], edgecolor="black", linewidth=0.3, label="Beneficial")
    ax.barh(y, h, left=b, color=CB["red"], edgecolor="black", linewidth=0.3, label="Harmful")
    ax.barh(y, n, left=b + h, color=CB["grey"], edgecolor="black", linewidth=0.3, label="Neutral")
    ax.set_ylabel("Accepted candidates (%)")
    ax.set_xlabel("Accepted candidates (%)")
    ax.set_xlim(0, 100)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
    for yi, total in zip(y, accepted):
        ax.text(101, yi, f"n={total:,}", ha="left", va="center", fontsize=6)
    ax.grid(axis="x", color="#DDDDDD", lw=0.5)
    ax.set_ylabel("")
    save(fig, "strategy_comparison")


def figure_split_stability() -> None:
    data = load_csv(OUT_DIR / "stage10_16_full_split_robustness_table.csv")
    keep = [
        ("day", "Day"),
        ("night", "Night"),
        ("rain", "Rain/wet"),
        ("normal", "Normal"),
        ("high_candidate_magnitude", "High\nmagnitude"),
        ("low_candidate_magnitude", "Low\nmagnitude"),
        ("scene_split_A", "Fold A"),
        ("scene_split_B", "Fold B"),
        ("scene_split_C", "Fold C"),
        ("scene_split_D", "Fold D"),
    ]
    by_name = {r["split_name"]: r for r in data}
    labels = [label.replace("\n", " ") for _, label in keep]
    accepts = [int(by_name[key]["r0_safe_accept_rows"]) for key, _ in keep]
    candidate_rows = [int(by_name[key]["candidate_rows"]) for key, _ in keep]

    fig, ax = plt.subplots(figsize=(3.35, 2.90))
    y = np.arange(len(labels))
    colors = [CB["blue"], CB["blue"], CB["cyan"], CB["cyan"], CB["orange"], CB["orange"], CB["teal"], CB["teal"], CB["teal"], CB["teal"]]
    ax.barh(y, accepts, color=colors, edgecolor="black", linewidth=0.35)
    ax.set_xlabel("Accepted beneficial candidates (n)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, max(accepts) * 1.28)
    ax.invert_yaxis()
    ax.grid(axis="x", color="#DDDDDD", lw=0.5)
    for yi, val, total in zip(y, accepts, candidate_rows):
        ax.text(val + 5, yi, f"{val}", ha="left", va="center", fontsize=6)
        if val <= 10:
            ax.text(val + 42, yi, f"N={total:,}", ha="left", va="center", fontsize=5.8, color=CB["darkgrey"])
    ax.text(0.5, 1.03, "All shown splits: 0 harmful / 0 neutral accepts", transform=ax.transAxes, ha="center", va="bottom", fontsize=7, color=CB["darkgrey"])
    save(fig, "split_stability")


def figure_deferred_candidate_composition() -> None:
    groups = [
        ("Recovery\ncandidate set", 43, 35, 304),
        ("Best zero-\nharmful subspace", 7, 0, 13),
        ("Stricter\nsubspace", 2, 0, 13),
    ]
    labels = [g[0] for g in groups]
    b = np.array([g[1] for g in groups])
    h = np.array([g[2] for g in groups])
    n = np.array([g[3] for g in groups])
    y = np.arange(len(groups))

    fig, ax = plt.subplots(figsize=(3.35, 2.15))
    ax.barh(y, b, color=CB["teal"], edgecolor="black", linewidth=0.35, label="Beneficial")
    ax.barh(y, h, left=b, color=CB["red"], edgecolor="black", linewidth=0.35, label="Harmful")
    ax.barh(y, n, left=b + h, color=CB["grey"], edgecolor="black", linewidth=0.35, label="Neutral")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Candidates (n)")
    ax.invert_yaxis()
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False)
    ax.grid(axis="x", color="#DDDDDD", lw=0.5)
    for yi, vals in enumerate(zip(b, h, n)):
        total = sum(vals)
        ax.text(total + 5, yi, f"n={total}", va="center", ha="left", fontsize=7)
    ax.text(0.98, 0.18, "No subspace meets\n20+/0/<=5 expansion bar", transform=ax.transAxes, ha="right", va="center", fontsize=7, color=CB["darkgrey"])
    save(fig, "deferred_candidate_composition")


def figure_safety_recall_pareto() -> None:
    pareto = load_csv(OUT_DIR / "stage18a_safety_recall_pareto.csv")
    boundary = [
        row
        for row in load_csv(OUT_DIR / "stage18a_boundary_stress_curve.csv")
        if row.get("family") == "bucket_promotion_ladder"
    ]

    fig, ax = plt.subplots(figsize=(3.35, 2.65))
    ladder_x = [as_float(row, "beneficial_recall") * 100.0 for row in boundary]
    ladder_y = [as_float(row, "contamination_rate") * 100.0 for row in boundary]
    ax.plot(ladder_x, ladder_y, color=CB["grey"], lw=1.0, marker="x", ms=4, label="Relaxed rules")

    markers = {
        "frozen_rule": ("o", CB["teal"], "CalibGuard-Rule"),
        "same_feature_learning": ("s", CB["blue"], "Same-feature learning"),
        "stage17_learning": ("D", CB["magenta"], "Stage17 field"),
        "stage17_learning_diagnostic": ("^", CB["orange"], "Uncalibrated field"),
    }
    for family, (marker, color, label) in markers.items():
        rows = [row for row in pareto if row.get("family") == family]
        if not rows:
            continue
        x = [as_float(row, "beneficial_recall") * 100.0 for row in rows]
        y = [as_float(row, "contamination_rate") * 100.0 for row in rows]
        size = [58 if family == "frozen_rule" else 34 for _ in rows]
        ax.scatter(x, y, s=size, marker=marker, color=color, edgecolor="black", linewidth=0.4, label=label, zorder=3)

    rule = next(row for row in pareto if row.get("family") == "frozen_rule")
    ax.annotate(
        "332 / 0 / 0",
        xy=(as_float(rule, "beneficial_recall") * 100.0, 0.0),
        xytext=(8, 12),
        textcoords="offset points",
        fontsize=7,
        arrowprops=dict(arrowstyle="-", lw=0.6, color=CB["darkgrey"]),
    )
    ax.set_xlabel("Beneficial recall among audited candidates (%)")
    ax.set_ylabel("Unsafe accepted rows (%)")
    ax.set_xlim(-1, 103)
    ax.set_ylim(-2, 100)
    ax.grid(color="#DDDDDD", lw=0.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False, ncol=2)
    save(fig, "safety_recall_pareto")


def figure_contamination_emergence_curve() -> None:
    rows = [
        row
        for row in load_csv(OUT_DIR / "stage18a_boundary_stress_curve.csv")
        if row.get("family") == "bucket_promotion_ladder"
    ]
    rows.sort(key=lambda row: as_int(row, "ladder_step"))
    labels = [
        "Rule",
        "+ high-conf",
        "+ quality",
        "+ secondary",
        "+ conflict",
        "All",
    ][: len(rows)]
    harmful = np.asarray([as_float(row, "harmful") / max(as_float(row, "accepted_rows"), 1.0) * 100.0 for row in rows])
    neutral = np.asarray([as_float(row, "no_risk_change") / max(as_float(row, "accepted_rows"), 1.0) * 100.0 for row in rows])
    x = np.arange(len(rows))

    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    ax.bar(x, neutral, color=CB["grey"], edgecolor="black", linewidth=0.35, label="Neutral accepted")
    ax.bar(x, harmful, bottom=neutral, color=CB["red"], edgecolor="black", linewidth=0.35, label="Harmful accepted")
    ax.plot(x, neutral + harmful, color=CB["black"], marker="o", ms=3, lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylabel("Unsafe accepted rows (%)")
    ax.set_ylim(0, min(100, max(neutral + harmful) * 1.18))
    ax.grid(axis="y", color="#DDDDDD", lw=0.5)
    ax.legend(loc="upper left", frameon=False)
    save(fig, "contamination_emergence_curve")


def figure_recovery_space_decomposition() -> None:
    data = load_csv(OUT_DIR / "stage18a_recovery_decomposition_curve.csv")
    methods = [
        ("stage10_15a_evidence_score", "Evidence score"),
        ("stage11_oof_recovery_rank_score", "OOF recovery"),
        ("stage17_acceptance_field_score", "Acceptance field"),
    ]
    k_order = ["1", "2", "5", "10", "20", "50", "100", "382"]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.35), sharey=True)
    for ax, (method, title) in zip(axes, methods):
        rows = {row.get("k"): row for row in data if row.get("ranking_method") == method}
        labels = ["all" if k == "382" else k for k in k_order if k in rows]
        b = np.asarray([as_int(rows[k], "beneficial") for k in k_order if k in rows])
        h = np.asarray([as_int(rows[k], "harmful") for k in k_order if k in rows])
        n = np.asarray([as_int(rows[k], "no_risk_change") for k in k_order if k in rows])
        x = np.arange(len(labels))
        ax.bar(x, b, color=CB["teal"], edgecolor="black", linewidth=0.25, label="Beneficial")
        ax.bar(x, h, bottom=b, color=CB["red"], edgecolor="black", linewidth=0.25, label="Harmful")
        ax.bar(x, n, bottom=b + h, color=CB["grey"], edgecolor="black", linewidth=0.25, label="Neutral")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.grid(axis="y", color="#DDDDDD", lw=0.5)
        ax.set_xlabel("Top-k recovery rows")
    axes[0].set_ylabel("Candidates (n)")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.65)
    save(fig, "recovery_space_decomposition")


def figure_stage18b_cross_distribution_stability() -> None:
    rows = load_csv(OUT_DIR / "stage18b_cross_distribution_stability.csv")
    keep = [
        ("candidate_source", "BEVCalib full pool", "BEVCalib"),
        ("candidate_source", "I2PNet", "I2PNet blocked"),
        ("illumination", "day", "Day"),
        ("illumination", "night", "Night"),
        ("weather", "normal", "Normal"),
        ("weather", "rain", "Rain"),
        ("target_density", "target_rich", "Target rich"),
        ("target_density", "target_sparse", "Target sparse"),
        ("scene_fold", "scene_split_A", "Fold A"),
        ("scene_fold", "scene_split_B", "Fold B"),
        ("scene_fold", "scene_split_C", "Fold C"),
        ("scene_fold", "scene_split_D", "Fold D"),
        ("sensor_noise", "projection_noise_3pct_iqr", "Projection noise"),
        ("sensor_noise", "pose_jitter_proxy_5pct_iqr", "Pose jitter"),
    ]
    by_key = {(row.get("axis"), row.get("split")): row for row in rows}
    labels: list[str] = []
    matrix: list[list[float]] = []
    accepted: list[int] = []
    statuses: list[str] = []
    for axis, split, label in keep:
        row = by_key.get((axis, split), {})
        total = max(as_float(row, "accepted_rows"), 0.0)
        denom = total if total > 0 else 1.0
        labels.append(label)
        matrix.append(
            [
                as_float(row, "beneficial") / denom * 100.0,
                as_float(row, "harmful") / denom * 100.0,
                as_float(row, "no_risk_change") / denom * 100.0,
            ]
        )
        accepted.append(int(round(total)))
        statuses.append(row.get("status", "missing"))

    fig, ax = plt.subplots(figsize=(4.65, 3.25))
    arr = np.asarray(matrix, dtype=float)
    im = ax.imshow(arr, aspect="auto", vmin=0, vmax=100, cmap="viridis")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Beneficial", "Harmful", "Neutral"])
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    for yi, (row, n, status) in enumerate(zip(arr, accepted, statuses)):
        for xi, value in enumerate(row):
            color = "white" if value > 55 else "black"
            text = "--" if status == "blocked" else f"{value:.0f}"
            ax.text(xi, yi, text, ha="center", va="center", fontsize=6, color=color)
        ax.text(3.05, yi, "blocked" if status == "blocked" else f"n={n}", ha="left", va="center", fontsize=6)
    ax.set_xlim(-0.5, 3.95)
    ax.set_title("Accepted-set composition under audit shifts")
    cbar = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.025)
    cbar.set_label("Share of accepted rows (%)")
    save(fig, "stage18b_cross_distribution_stability")


def figure_stage18b_minimal_sufficiency_ablation() -> None:
    rows = [
        row
        for row in load_csv(OUT_DIR / "stage18b_minimal_sufficiency_ablation.csv")
        if row.get("mode") == "leave_one_out"
    ]
    labels = [wrapped(row.get("removed_component", ""), 13) for row in rows]
    harmful = np.asarray([as_float(row, "harmful") for row in rows])
    neutral = np.asarray([as_float(row, "no_risk_change") for row in rows])
    recall_gain = np.asarray([as_float(row, "recall_gain") for row in rows])
    x = np.arange(len(rows))

    fig, ax = plt.subplots(figsize=(4.65, 2.65))
    ax.bar(x, neutral, color=CB["grey"], edgecolor="black", linewidth=0.35, label="Neutral accepted")
    ax.bar(x, harmful, bottom=neutral, color=CB["red"], edgecolor="black", linewidth=0.35, label="Harmful accepted")
    ax.axhline(0, color=CB["black"], lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylabel("Unsafe accepted rows")
    ax.grid(axis="y", color="#DDDDDD", lw=0.5)
    ax2 = ax.twinx()
    ax2.plot(x, recall_gain, color=CB["blue"], marker="o", ms=3, lw=0.9, label="Recall gain")
    ax2.set_ylabel("Beneficial recall gain (rows)")
    ax2.spines["right"].set_visible(True)
    handles, legend_labels = ax.get_legend_handles_labels()
    handles2, legend_labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles + handles2, legend_labels + legend_labels2, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, frameon=False)
    save(fig, "stage18b_minimal_sufficiency_ablation")


def figure_certificate_ablation() -> None:
    main_rows = load_csv(OUT_DIR / "stage10_22_certificate_ablation_final_table.csv")
    cumulative_rows = load_csv(OUT_DIR / "stage10_22_certificate_ablation_cumulative_table.csv")

    loo_rows = [row for row in main_rows if row.get("Variant") != "Full CalibGuard"]
    short_names = {
        "w/o semantic evidence": "semantic",
        "w/o temporal evidence": "temporal",
        "w/o multi-camera consistency": "multi\ncam.",
        "w/o projection geometry": "projection",
        "w/o risk veto": "risk\nveto",
    }
    x = np.arange(len(loo_rows))
    harmful = np.asarray([as_float(row, "Harmful") for row in loo_rows])
    no_risk = np.asarray([as_float(row, "No-risk") for row in loo_rows])

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.65), gridspec_kw={"width_ratios": [1.0, 1.25]})
    ax = axes[0]
    ax.bar(x, no_risk, color=CB["grey"], edgecolor="black", linewidth=0.35, label="No-risk")
    ax.bar(x, harmful, bottom=no_risk, color=CB["red"], edgecolor="black", linewidth=0.35, label="Harmful")
    ax.set_xticks(x)
    ax.set_xticklabels([short_names.get(row.get("Variant", ""), row.get("Variant", "")) for row in loo_rows])
    ax.set_xlabel("Removed evidence")
    ax.set_ylabel("Contaminated accepts")
    ax.set_title("Leave-one-out certificate ablation")
    ax.grid(axis="y", color="#DDDDDD", lw=0.5)

    ax = axes[1]
    x2 = np.arange(len(cumulative_rows))
    beneficial = np.asarray([as_float(row, "Beneficial") for row in cumulative_rows])
    harmful2 = np.asarray([as_float(row, "Harmful") for row in cumulative_rows])
    no_risk2 = np.asarray([as_float(row, "No-risk") for row in cumulative_rows])
    ax.bar(x2, beneficial, color=CB["teal"], edgecolor="black", linewidth=0.3, label="Beneficial")
    ax.bar(x2, harmful2, bottom=beneficial, color=CB["red"], edgecolor="black", linewidth=0.3, label="Harmful")
    ax.bar(x2, no_risk2, bottom=beneficial + harmful2, color=CB["grey"], edgecolor="black", linewidth=0.3, label="No-risk")
    cumulative_labels = {
        "positive only": "positive\nonly",
        "+ projection": "+proj.",
        "+ semantic": "+sem.",
        "+ temporal": "+temp.",
        "+ multi-camera": "+multi\ncam.",
        "+ risk veto": "+risk\nveto",
    }
    ax.set_xticks(x2)
    ax.set_xticklabels([cumulative_labels.get(row.get("Added evidence", ""), row.get("Added evidence", "")) for row in cumulative_rows])
    ax.set_ylabel("Accepted rows")
    ax.set_title("Cumulative certificate shrinkage")
    ax.grid(axis="y", color="#DDDDDD", lw=0.5)
    ax.legend(loc="upper right", frameon=False, ncol=1)
    fig.tight_layout(w_pad=1.15)
    save(fig, "certificate_ablation")


def figure_stage18b_learning_calibration() -> None:
    learning = load_csv(OUT_DIR / "stage18b_strong_learning_baselines.csv")
    hist = load_csv(OUT_DIR / "stage18b_accept_confidence_histogram.csv")
    summary = {row.get("method"): row for row in load_csv(OUT_DIR / "stage18b_confidence_calibration_summary.csv")}

    methods = [("CalibGuard-Rule", 332, 0, "rule_accept_margin", CB["teal"], "o")]
    display_names = {
        "class_balanced_focal_classifier": "Focal classifier",
        "pairwise_learning_to_rank": "Pairwise ranker",
        "energy_difference_current_vs_candidate": "Energy model",
    }
    colors = [CB["blue"], CB["magenta"], CB["orange"]]
    markers = ["s", "D", "^"]
    for row, color, marker in zip(learning, colors, markers):
        methods.append(
            (
                display_names.get(row.get("method"), row.get("method", "")),
                as_int(row, "beneficial"),
                as_int(row, "contamination"),
                row.get("method", ""),
                color,
                marker,
            )
        )

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.65), gridspec_kw={"width_ratios": [1.0, 1.05]})
    ax = axes[0]
    for name, beneficial, contamination, method_key, color, marker in methods:
        ax.scatter(beneficial, contamination, s=54, marker=marker, color=color, edgecolor="black", linewidth=0.45, label=name)
        if method_key == "class_balanced_focal_classifier":
            ax.annotate("0 accept", (beneficial, contamination), xytext=(6, 7), textcoords="offset points", fontsize=6)
    ax.axvline(332, color=CB["darkgrey"], lw=0.7, ls="--")
    ax.axhline(0, color=CB["darkgrey"], lw=0.7, ls="--")
    ax.set_xlabel("Accepted beneficial rows")
    ax.set_ylabel("Unsafe accepted rows")
    ax.set_xlim(-12, 360)
    ax.set_ylim(-2, max(5, max(item[2] for item in methods) + 3))
    ax.grid(color="#DDDDDD", lw=0.5)
    ax.legend(loc="upper left", frameon=False)

    ax = axes[1]
    rule_hist = [row for row in hist if row.get("method") == "rule_accept_margin"]
    x = [(as_float(row, "bin_low") + as_float(row, "bin_high")) / 2.0 for row in rule_hist]
    y = [as_int(row, "accepted_rows") for row in rule_hist]
    ax.bar(x, y, width=0.085, color=CB["teal"], edgecolor="black", linewidth=0.35)
    rule_summary = summary.get("rule_accept_margin", {})
    ax.text(
        0.03,
        0.91,
        f"mean={as_float(rule_summary, 'accept_confidence_mean'):.2f}\nECE={as_float(rule_summary, 'ece'):.2f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7,
        color=CB["darkgrey"],
    )
    ax.set_xlabel("Rule accept confidence")
    ax.set_ylabel("Accepted rows")
    ax.set_xlim(0, 1)
    ax.grid(axis="y", color="#DDDDDD", lw=0.5)
    fig.tight_layout(w_pad=0.8)
    save(fig, "stage18b_learning_calibration")


def figure_stage18b_boundary_hardness_geometry() -> None:
    boundary = load_csv(OUT_DIR / "stage18b_boundary_hardness_curve.csv")
    geometry = {row.get("geometry_check"): row for row in load_csv(OUT_DIR / "stage18b_basin_geometry_summary.csv")}
    attacks = [
        ("feature_noise_attack", "Feature noise", CB["blue"]),
        ("projection_noise_attack", "Projection noise", CB["orange"]),
        ("pose_jitter_attack", "Pose jitter", CB["magenta"]),
        ("candidate_swap_nearest_neighbor", "Candidate swap", CB["red"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.65), gridspec_kw={"width_ratios": [1.25, 0.85]})
    ax = axes[0]
    for attack, label, color in attacks:
        rows = [row for row in boundary if row.get("attack") == attack]
        rows.sort(key=lambda row: as_float(row, "strength"))
        if not rows:
            continue
        x = [as_float(row, "strength") for row in rows]
        contam = [as_float(row, "contamination_rate") * 100.0 for row in rows]
        exit_rate = [as_float(row, "accepted_set_exit_rate") * 100.0 for row in rows]
        ax.plot(x, contam, color=color, marker="o", ms=3, lw=0.9, label=f"{label}: unsafe")
        ax.plot(x, exit_rate, color=color, marker="x", ms=3, lw=0.75, ls="--", alpha=0.75)
    ax.set_xlabel("Perturbation strength")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(-3, 105)
    ax.grid(color="#DDDDDD", lw=0.5)
    ax.legend(loc="lower right", frameon=False, fontsize=6)

    ax = axes[1]
    knn = geometry.get("accepted_set_knn_impurity", {})
    midpoint = geometry.get("accept_midpoint_nearest_candidate", {})
    labels = ["Unsafe\nneighbors", "Harmful\nneighbors", "Convexity\nfailures"]
    values = [
        as_float(knn, "mean_unsafe_neighbor_fraction") * 100.0,
        as_float(knn, "mean_harmful_neighbor_fraction") * 100.0,
        as_float(midpoint, "convexity_failure_fraction") * 100.0,
    ]
    colors = [CB["grey"], CB["red"], CB["teal"]]
    x = np.arange(len(labels))
    ax.bar(x, values, color=colors, edgecolor="black", linewidth=0.35)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Fraction (%)")
    ax.set_ylim(0, max(100, max(values) * 1.18))
    ax.grid(axis="y", color="#DDDDDD", lw=0.5)
    ax.text(0.50, 0.95, f"accepted kNN rows={as_int(knn, 'rows')}", transform=ax.transAxes, ha="center", va="top", fontsize=6, color=CB["darkgrey"])
    fig.tight_layout(w_pad=0.8)
    save(fig, "stage18b_boundary_hardness_geometry")


def figure_accepted_deltaH_histogram() -> None:
    data = load_csv(OUT_DIR / "stage10_20_accepted_update_metrics.csv")
    values = np.array([as_float(row, "DeltaH") for row in data], dtype=float)

    fig, ax = plt.subplots(figsize=(3.35, 2.45))
    ax.hist(values, bins=22, color=CB["teal"], edgecolor="black", linewidth=0.35)
    for threshold, label in [(-0.005, "-0.005"), (-0.01, "-0.01"), (-0.02, "-0.02")]:
        ax.axvline(threshold, color=CB["darkgrey"], lw=0.65, ls="--")
        ax.text(threshold, ax.get_ylim()[1] * 0.94, label, rotation=90, ha="right", va="top", fontsize=6, color=CB["darkgrey"])
    ax.axvline(0, color=CB["red"], lw=0.75)
    ax.set_xlabel(r"$\Delta H = H(T_{prop}) - H(T_{base})$")
    ax.set_ylabel("Accepted candidates")
    ax.grid(axis="y", color="#DDDDDD", lw=0.5)
    ax.text(
        0.03,
        0.94,
        f"n={len(values)}\nmedian={np.median(values):.4f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7,
        color=CB["darkgrey"],
    )
    fig.tight_layout()
    save(fig, "accepted_deltaH_histogram")


def figure_accepted_pose_reprojection_histograms() -> None:
    data = load_csv(OUT_DIR / "stage10_20_accepted_update_metrics.csv")
    panels = [
        ("rotation_deg", "Rotation change (deg)", CB["blue"]),
        ("translation_m", "Translation change (m)", CB["orange"]),
        ("reprojection_shift_px", "Reprojection shift (px)", CB["magenta"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.25))
    for ax, (key, xlabel, color) in zip(axes, panels):
        values = np.array([as_float(row, key) for row in data], dtype=float)
        ax.hist(values, bins=18, color=color, edgecolor="black", linewidth=0.3)
        ax.axvline(np.median(values), color=CB["black"], lw=0.75, ls="--")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Rows" if ax is axes[0] else "")
        ax.grid(axis="y", color="#DDDDDD", lw=0.5)
        ax.text(
            0.04,
            0.93,
            f"med={np.median(values):.3g}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.5,
            color=CB["darkgrey"],
        )
    fig.tight_layout(w_pad=0.75)
    save(fig, "accepted_pose_reprojection_histograms")


def figure_accepted_deltaH_vs_reprojection_shift() -> None:
    data = load_csv(OUT_DIR / "stage10_20_accepted_update_metrics.csv")
    bucket_color = {
        "near_zero": CB["grey"],
        "small_nonzero": CB["blue"],
        "medium": CB["teal"],
        "large": CB["orange"],
    }

    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    for bucket, color in bucket_color.items():
        rows = [row for row in data if row.get("update_magnitude_bucket") == bucket]
        if not rows:
            continue
        x = [as_float(row, "reprojection_shift_px") for row in rows]
        y = [as_float(row, "DeltaH") for row in rows]
        ax.scatter(x, y, s=18, color=color, edgecolor="black", linewidth=0.25, alpha=0.85, label=bucket.replace("_", " "))
    ax.axhline(0, color=CB["red"], lw=0.75)
    ax.set_xlabel("Reprojection shift, p90 mean (px)")
    ax.set_ylabel(r"$\Delta H$")
    ax.grid(color="#DDDDDD", lw=0.5)
    ax.legend(loc="lower right", frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, "accepted_deltaH_vs_reprojection_shift")


def figure_direct_writeback_update_space() -> None:
    data = load_csv(OUT_DIR / "stage10_20_direct_writeback_update_space.csv")
    label_color = {
        "beneficial": CB["teal"],
        "harmful": CB["red"],
        "no_risk_change": CB["grey"],
    }
    label_name = {
        "beneficial": "Beneficial",
        "harmful": "Harmful",
        "no_risk_change": "No-risk",
    }
    x_all = np.array([as_float(row, "reprojection_shift_px") for row in data], dtype=float)
    y_all = np.array([as_float(row, "DeltaH") for row in data], dtype=float)
    x_max = float(np.quantile(x_all, 0.995))
    y_lo = float(np.quantile(y_all, 0.005))
    y_hi = float(np.quantile(y_all, 0.995))

    fig, ax = plt.subplots(figsize=(3.35, 2.65))
    for label in ["no_risk_change", "beneficial", "harmful"]:
        rows = [row for row in data if row.get("offline_label") == label]
        x = [min(as_float(row, "reprojection_shift_px"), x_max) for row in rows]
        y = [as_float(row, "DeltaH") for row in rows]
        ax.scatter(
            x,
            y,
            s=4 if label == "no_risk_change" else 6,
            color=label_color[label],
            alpha=0.15 if label == "no_risk_change" else 0.32,
            linewidth=0,
            label=label_name[label],
            rasterized=True,
        )
    accepted = [row for row in data if row.get("accepted_by_rule") == "True"]
    ax.scatter(
        [min(as_float(row, "reprojection_shift_px"), x_max) for row in accepted],
        [as_float(row, "DeltaH") for row in accepted],
        s=22,
        facecolors="none",
        edgecolors=CB["black"],
        linewidth=0.45,
        label="Accepted",
    )
    ax.axhline(0, color=CB["black"], lw=0.65)
    ax.set_xlim(0, x_max * 1.03)
    ax.set_ylim(y_lo * 1.08, y_hi * 1.08)
    ax.set_xlabel("Reprojection shift, p90 mean (px)")
    ax.set_ylabel(r"$\Delta H$")
    ax.grid(color="#DDDDDD", lw=0.5)
    ax.legend(loc="lower right", frameon=False, fontsize=6)
    ax.text(0.02, 0.96, "x clipped at p99.5", transform=ax.transAxes, ha="left", va="top", fontsize=6, color=CB["darkgrey"])
    fig.tight_layout()
    save(fig, "direct_writeback_update_space")


def crop_panel(path: Path, box: tuple[int, int, int, int]) -> Image.Image:
    return Image.open(path).convert("RGB").crop(box)


def temporal_triptych(path: Path) -> Image.Image:
    src = Image.open(path).convert("RGB")
    crops = [
        ("-1", src.crop((0, 121, 520, 414))),
        ("0", src.crop((532, 121, 1052, 414))),
        ("+1", src.crop((1064, 121, 1584, 414))),
    ]
    panel_w, panel_h = 172, 293
    canvas = Image.new("RGB", (panel_w * 3 + 4, panel_h), "white")
    draw = ImageDraw.Draw(canvas)
    for idx, (label, im) in enumerate(crops):
        im = im.resize((panel_w, panel_h))
        x = idx * (panel_w + 2)
        canvas.paste(im, (x, 0))
        draw.rectangle((x + 4, 4, x + 42, 22), fill=(255, 255, 255))
        draw.text((x + 10, 7), f"t{label}", fill=(0, 0, 0))
    return canvas


def figure_operational_examples() -> None:
    src = OUT_DIR / "visualizations" / "readme_stage_real_scene_examples"
    panels = [
        (
            "A. Candidate projection",
            crop_panel(src / "stage_02_candidate_extrinsic" / "00_current_vs_candidate_projection.png", (1064, 121, 1584, 414)),
        ),
        (
            "B. Semantic support",
            crop_panel(src / "stage_07_semantic_regions" / "00_semantic_class_and_group_overlay.png", (1064, 121, 1584, 414)),
        ),
        (
            "C. Temporal context",
            temporal_triptych(src / "stage_08_temporal_window" / "00_prev_current_following_real_frames.png"),
        ),
        (
            "D. Harmful after writeback",
            crop_panel(src / "stage_05_effect_labels" / "00_r0_effect_label_examples.png", (0, 156, 520, 414)),
        ),
        (
            "E. Beneficial after writeback",
            crop_panel(src / "stage_05_effect_labels" / "00_r0_effect_label_examples.png", (532, 156, 1052, 414)),
        ),
        (
            "F. Neutral after writeback",
            crop_panel(src / "stage_05_effect_labels" / "00_r0_effect_label_examples.png", (1064, 156, 1584, 414)),
        ),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(6.9, 3.55))
    for ax, (title, img) in zip(axes.ravel(), panels):
        ax.imshow(img)
        ax.set_title(title, loc="left", fontsize=8, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.4)
            spine.set_color("#CCCCCC")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 1.0), w_pad=0.45, h_pad=0.75)
    save(fig, "operational_examples")


def main() -> None:
    figure_problem_definition()
    figure_method_overview()
    figure_strategy_comparison()
    figure_split_stability()
    figure_deferred_candidate_composition()
    figure_safety_recall_pareto()
    figure_contamination_emergence_curve()
    figure_recovery_space_decomposition()
    figure_stage18b_cross_distribution_stability()
    figure_stage18b_minimal_sufficiency_ablation()
    figure_certificate_ablation()
    figure_stage18b_learning_calibration()
    figure_stage18b_boundary_hardness_geometry()
    figure_accepted_deltaH_histogram()
    figure_accepted_pose_reprojection_histograms()
    figure_accepted_deltaH_vs_reprojection_shift()
    figure_direct_writeback_update_space()
    figure_operational_examples()
    print(f"Wrote figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
