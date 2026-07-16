#!/usr/bin/env python3
"""Build AAAI-27 figures from the frozen P2 and P3-v2 audit tables.

The PDF backend uses LaTeX/NewTX so that every embedded figure font is Type 1.
This is intentional: the AAAI-27 author kit rejects Type 3 and CID/Identity-H
fonts, including fonts embedded inside figures.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib as mpl

mpl.use("pdf")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PAPER = Path(__file__).resolve().parent
OUT = PAPER / "figures"
OUT.mkdir(parents=True, exist_ok=True)

P3_METRICS = ROOT / "outputs/aaai_p3_v2_stats/aaai_p3_v2_clustered_metrics.csv"
P3_TOPK = ROOT / "outputs/aaai_p3_v2_stats/aaai_p3_v2_tie_aware_topk.csv"
P2_RISK = ROOT / "outputs/aaai_p2_accepted_set_sensitivity.csv"
P2_MARGIN = ROOT / "outputs/aaai_p2_effect_margin_counts.csv"

MODEL_ORDER = ["logistic", "linear_margin", "gradient_boosted", "small_mlp"]
MODEL_LABELS = ["Logistic", "Linear margin", "Gradient boosted", "Small MLP"]
RISK_TASK = "harmful_vs_safe"
UTILITY_TASK = "beneficial_vs_no_risk"

COLORS = {
    "ink": "#24313A",
    "risk": "#355F8A",
    "risk_light": "#8EB1D0",
    "utility": "#C47A3A",
    "utility_light": "#E5B98F",
    "benefit": "#4E8A67",
    "harm": "#B85450",
    "neutral": "#B9BEC5",
    "legal": "#DCEBE5",
    "offline": "#F4DED9",
    "paper": "#F5F6F7",
    "grid": "#D9DDE1",
}

mpl.rcParams.update(
    {
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{newtxtext,newtxmath}",
        "font.family": "serif",
        "font.serif": ["TeX Gyre Termes", "Times"],
        "font.size": 7.1,
        "axes.titlesize": 8.2,
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": COLORS["ink"],
        "axes.labelcolor": COLORS["ink"],
        "xtick.color": COLORS["ink"],
        "ytick.color": COLORS["ink"],
        "text.color": COLORS["ink"],
        "legend.frameon": False,
        "legend.fontsize": 6.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
    }
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.09,
        1.045,
        rf"\textbf{{{label}}}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.2,
    )


def save_figure(fig: plt.Figure, stem: str) -> list[Path]:
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(pdf)
    plt.close(fig)
    outputs = [pdf]

    conversions = [
        (
            ["pdftocairo", "-q", "-svg", str(pdf), str(OUT / f"{stem}.svg")],
            OUT / f"{stem}.svg",
        ),
        (
            [
                "pdftocairo",
                "-q",
                "-png",
                "-singlefile",
                "-r",
                "350",
                str(pdf),
                str(OUT / stem),
            ],
            OUT / f"{stem}.png",
        ),
        (
            [
                "pdftocairo",
                "-q",
                "-tiff",
                "-singlefile",
                "-tiffcompression",
                "lzw",
                "-r",
                "600",
                str(pdf),
                str(OUT / stem),
            ],
            OUT / f"{stem}.tif",
        ),
    ]
    for command, target in conversions:
        subprocess.run(command, check=True)
        outputs.append(target)
    return outputs


def rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    facecolor: str,
    edgecolor: str,
    fontsize: float = 7.0,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.014,rounding_size=0.018",
            linewidth=0.9,
            facecolor=facecolor,
            edgecolor=edgecolor,
        )
    )
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        linespacing=1.1,
    )


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str | None = None,
    linestyle: str = "-",
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=8.5,
            linewidth=0.9,
            linestyle=linestyle,
            color=color or COLORS["ink"],
        )
    )


def make_problem_figure() -> list[Path]:
    """Candidate-specific decision and audit boundary."""
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.15, 2.72),
        gridspec_kw={"width_ratios": [1.42, 1.0]},
    )
    ax, boundary = axes
    for current in axes:
        current.set_axis_off()

    panel_label(ax, "a")
    ax.text(
        0.48,
        0.95,
        r"\textbf{Candidate-specific pre-writeback question}",
        ha="center",
        va="top",
        fontsize=8.3,
    )
    rounded_box(
        ax,
        0.02,
        0.59,
        0.19,
        0.20,
        "Current extrinsic\n$T_{\\mathrm{base}}$",
        COLORS["paper"],
        COLORS["ink"],
        6.5,
    )
    rounded_box(
        ax,
        0.27,
        0.59,
        0.19,
        0.20,
        "Proposed extrinsic\n$T_{\\mathrm{prop}}$",
        "#F7ECDF",
        COLORS["utility"],
        6.5,
    )
    rounded_box(
        ax,
        0.53,
        0.55,
        0.25,
        0.28,
        "Frozen pre-writeback\nrepresentation\n44 historical features",
        COLORS["legal"],
        COLORS["benefit"],
        6.25,
    )
    arrow(ax, (0.21, 0.69), (0.27, 0.69))
    arrow(ax, (0.46, 0.69), (0.53, 0.69))

    rounded_box(
        ax,
        0.83,
        0.65,
        0.15,
        0.17,
        "Harmful-risk\nranking",
        "#E5EEF6",
        COLORS["risk"],
        6.7,
    )
    rounded_box(
        ax,
        0.83,
        0.39,
        0.15,
        0.17,
        "Strict-benefit\nranking",
        "#F7E9DB",
        COLORS["utility"],
        6.7,
    )
    arrow(ax, (0.78, 0.70), (0.83, 0.73), COLORS["risk"])
    arrow(ax, (0.78, 0.62), (0.83, 0.48), COLORS["utility"])

    rounded_box(
        ax,
        0.12,
        0.10,
        0.28,
        0.18,
        "Keep current\ncalibration",
        COLORS["paper"],
        COLORS["neutral"],
        6.8,
    )
    rounded_box(
        ax,
        0.57,
        0.10,
        0.28,
        0.18,
        "Write candidate\ncalibration",
        COLORS["paper"],
        COLORS["neutral"],
        6.8,
    )
    ax.text(
        0.48,
        0.34,
        r"\textit{Decision precedes the detector effect}",
        ha="center",
        va="center",
        fontsize=7.1,
    )
    arrow(ax, (0.45, 0.31), (0.29, 0.28), COLORS["ink"])
    arrow(ax, (0.51, 0.31), (0.68, 0.28), COLORS["ink"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    panel_label(boundary, "b")
    boundary.text(
        0.5,
        0.95,
        r"\textbf{Execution/evaluation boundary}",
        ha="center",
        va="top",
        fontsize=8.3,
    )
    rounded_box(
        boundary,
        0.03,
        0.49,
        0.42,
        0.34,
        r"\textbf{Available before writeback}"
        "\nSensor observations"
        "\nCurrent/proposed pose"
        "\nProjection/semantic support"
        "\nMulti-camera/temporal cues",
        COLORS["legal"],
        COLORS["benefit"],
        5.65,
    )
    rounded_box(
        boundary,
        0.55,
        0.49,
        0.42,
        0.34,
        r"\textbf{Offline audit only}"
        "\nGround-truth boxes"
        "\nPost-writeback scores"
        "\nEffect labels"
        "\nLabel-aware oracle",
        COLORS["offline"],
        COLORS["harm"],
        5.65,
    )
    boundary.plot(
        [0.50, 0.50],
        [0.43, 0.87],
        color=COLORS["ink"],
        linewidth=0.9,
        linestyle=(0, (3, 2)),
    )
    boundary.text(
        0.5,
        0.36,
        r"\textbf{No post-writeback evidence enters the score}",
        ha="center",
        va="center",
        fontsize=7.0,
        color=COLORS["harm"],
    )
    boundary.text(
        0.5,
        0.18,
        r"Offline counterfactual: "
        r"$\Delta R=R(T_{\mathrm{prop}})-R(T_{\mathrm{base}})$",
        ha="center",
        va="center",
        fontsize=7.1,
    )
    boundary.text(
        0.5,
        0.08,
        r"$\Delta R>0$: harmful \quad "
        r"$\Delta R<0$: beneficial \quad "
        r"$\Delta R=0$: no-risk change",
        ha="center",
        va="center",
        fontsize=6.3,
    )
    boundary.set_xlim(0, 1)
    boundary.set_ylim(0, 1)
    fig.subplots_adjust(wspace=0.08)
    return save_figure(fig, "fig1_problem_and_boundary")


def metric_errorbar(
    ax: plt.Axes,
    frame: pd.DataFrame,
    value: str,
    low: str,
    high: str,
    ylabel: str,
    baseline: float | None = None,
) -> None:
    x = np.arange(len(MODEL_ORDER))
    offsets = {RISK_TASK: -0.12, UTILITY_TASK: 0.12}
    styles = {
        RISK_TASK: (COLORS["risk"], "Harmful vs. safe"),
        UTILITY_TASK: (COLORS["utility"], "Beneficial vs. no-risk"),
    }
    for task in [RISK_TASK, UTILITY_TASK]:
        sub = (
            frame[frame["task"].eq(task)]
            .set_index("model")
            .loc[MODEL_ORDER]
            .reset_index()
        )
        values = sub[value].to_numpy(float)
        lower = values - sub[low].to_numpy(float)
        upper = sub[high].to_numpy(float) - values
        color, label = styles[task]
        ax.errorbar(
            x + offsets[task],
            values,
            yerr=np.vstack([lower, upper]),
            fmt="o",
            markersize=4.0,
            markeredgewidth=0.7,
            markeredgecolor="white",
            color=color,
            ecolor=color,
            elinewidth=1.0,
            capsize=2.0,
            label=label,
            zorder=3,
        )
    if baseline is not None:
        ax.axhline(
            baseline,
            color=COLORS["neutral"],
            linewidth=0.8,
            linestyle=(0, (3, 2)),
            zorder=1,
        )
    ax.set_xticks(x, MODEL_LABELS, rotation=18, ha="right")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.5, zorder=0)


def make_observability_figure() -> list[Path]:
    """Primary clustered statistics and the source/night boundary."""
    metrics = pd.read_csv(P3_METRICS)
    overall = metrics[
        metrics["stratum"].eq("all") & metrics["level"].eq("all")
    ].copy()

    fig = plt.figure(figsize=(7.15, 2.78))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.1, 1.18], wspace=0.40)
    auc_ax = fig.add_subplot(grid[0, 0])
    ap_ax = fig.add_subplot(grid[0, 1])
    strata_ax = fig.add_subplot(grid[0, 2])

    panel_label(auc_ax, "a")
    metric_errorbar(
        auc_ax,
        overall,
        "roc_auc",
        "roc_auc_ci95_low",
        "roc_auc_ci95_high",
        "Clustered pooled ROC--AUC",
        baseline=0.5,
    )
    auc_ax.set_ylim(0.56, 1.015)
    auc_ax.set_title(r"\textbf{Risk--utility separation}", loc="left")
    auc_ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.02))

    panel_label(ap_ax, "b")
    metric_errorbar(
        ap_ax,
        overall,
        "ap_lift_over_prevalence",
        "ap_lift_over_prevalence_ci95_low",
        "ap_lift_over_prevalence_ci95_high",
        "AP lift over class prevalence",
        baseline=1.0,
    )
    ap_ax.set_yscale("log")
    ap_ax.set_ylim(1.0, 13.2)
    ap_ax.set_yticks([1, 2, 4, 8, 12], ["1", "2", "4", "8", "12"])
    ap_ax.set_title(r"\textbf{Imbalance-aware ranking}", loc="left")

    panel_label(strata_ax, "c")
    strata_specs = [
        ("all", "all", "All scenes"),
        ("source", "BEVCalib-natural", "BEVCalib"),
        ("source", "I2PNet-natural", "I2PNet"),
        ("lighting_description", "night_or_dark_mentioned", "Night/dark"),
    ]
    y = np.arange(len(strata_specs))[::-1]
    for task, color, marker, offset in [
        (RISK_TASK, COLORS["risk"], "o", 0.08),
        (UTILITY_TASK, COLORS["utility"], "s", -0.08),
    ]:
        means: list[float] = []
        lows: list[float] = []
        highs: list[float] = []
        for stratum, level, _ in strata_specs:
            sub = metrics[
                metrics["stratum"].eq(stratum)
                & metrics["level"].eq(level)
                & metrics["task"].eq(task)
            ]
            values = sub["roc_auc"].to_numpy(float)
            means.append(float(values.mean()))
            lows.append(float(values.min()))
            highs.append(float(values.max()))
        means_array = np.asarray(means)
        strata_ax.errorbar(
            means_array,
            y + offset,
            xerr=np.vstack(
                [means_array - np.asarray(lows), np.asarray(highs) - means_array]
            ),
            fmt=marker,
            markersize=3.8,
            color=color,
            ecolor=color,
            elinewidth=1.4,
            capsize=2,
            label="Harmful vs. safe" if task == RISK_TASK else "Beneficial vs. no-risk",
        )
    strata_ax.axvline(
        0.5,
        color=COLORS["neutral"],
        linewidth=0.8,
        linestyle=(0, (3, 2)),
    )
    strata_ax.set_xlim(0.52, 1.01)
    strata_ax.set_yticks(y, [label for _, _, label in strata_specs])
    strata_ax.set_xlabel("ROC--AUC range across models")
    strata_ax.grid(axis="x", color=COLORS["grid"], linewidth=0.5)
    strata_ax.set_title(r"\textbf{Source and lighting boundary}", loc="left")
    strata_ax.text(
        0.846,
        y[-1] + 0.34,
        "risk degrades",
        ha="center",
        va="bottom",
        fontsize=6.2,
        color=COLORS["risk"],
    )
    return save_figure(fig, "fig2_observability_statistics")


def make_sensitivity_figure() -> list[Path]:
    """Sample-constrained ranking and effect-definition sensitivity."""
    topk = pd.read_csv(P3_TOPK)
    utility = topk[
        topk["pool"].eq("one_candidate_per_sample")
        & topk["task"].eq(UTILITY_TASK)
        & topk["top_k"].eq(500)
    ].set_index("model").loc[MODEL_ORDER]

    risk_sensitivity = pd.read_csv(P2_RISK).set_index("risk_name")
    margin_sensitivity = pd.read_csv(P2_MARGIN)
    accepted_margin = margin_sensitivity[
        margin_sensitivity["population"].eq("retrospective_controller_accept")
    ].set_index("margin")

    labels = [
        r"$R_0$ sign",
        r"$R_2$ localization",
        r"$R_5$ confidence",
        r"$R_0$, margin .005",
        r"$R_0$, margin .010",
    ]
    sensitivity = np.asarray(
        [
            risk_sensitivity.loc[
                "R0_nuscenes_match_uniform",
                ["beneficial", "harmful", "no_risk_change"],
            ].to_numpy(int),
            risk_sensitivity.loc[
                "R2_strict_localization",
                ["beneficial", "harmful", "no_risk_change"],
            ].to_numpy(int),
            risk_sensitivity.loc[
                "R5_confidence_quality",
                ["beneficial", "harmful", "no_risk_change"],
            ].to_numpy(int),
            accepted_margin.loc[
                0.005, ["beneficial", "harmful", "no_risk_change"]
            ].to_numpy(int),
            accepted_margin.loc[
                0.010, ["beneficial", "harmful", "no_risk_change"]
            ].to_numpy(int),
        ]
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.15, 2.72),
        gridspec_kw={"width_ratios": [1.06, 1.0]},
    )
    topk_ax, sensitivity_ax = axes

    panel_label(topk_ax, "a")
    x = np.arange(len(MODEL_ORDER))
    bottoms = np.zeros(len(MODEL_ORDER))
    for column, label, color in [
        ("beneficial", "Beneficial", COLORS["benefit"]),
        ("harmful", "Harmful", COLORS["harm"]),
        ("no_risk_change", "No-risk change", COLORS["neutral"]),
    ]:
        values = utility[column].to_numpy(int)
        topk_ax.bar(
            x,
            values,
            bottom=bottoms,
            width=0.66,
            color=color,
            label=label,
            linewidth=0,
        )
        bottoms += values
    topk_ax.set_ylim(0, 545)
    topk_ax.set_ylabel("Top-500 candidates")
    topk_labels = MODEL_LABELS.copy()
    topk_labels[1] = r"Linear margin$^\dagger$"
    topk_ax.set_xticks(x, topk_labels, rotation=18, ha="right")
    topk_ax.set_title(
        r"\textbf{One candidate per sample: utility ranking}",
        loc="left",
    )
    topk_ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.50, 1.02))
    for index, row in enumerate(utility.itertuples()):
        topk_ax.text(
            index,
            row.beneficial / 2,
            str(row.beneficial),
            ha="center",
            va="center",
            fontsize=6.2,
            color="white",
        )
        topk_ax.text(
            index,
            row.beneficial + row.harmful + row.no_risk_change / 2,
            str(row.no_risk_change),
            ha="center",
            va="center",
            fontsize=6.2,
        )
    panel_label(sensitivity_ax, "b")
    y = np.arange(len(labels))[::-1]
    left = np.zeros(len(labels))
    for column_index, label, color in [
        (0, "Beneficial", COLORS["benefit"]),
        (1, "Harmful", COLORS["harm"]),
        (2, "No-risk change", COLORS["neutral"]),
    ]:
        values = sensitivity[:, column_index]
        sensitivity_ax.barh(
            y,
            values,
            left=left,
            height=0.62,
            color=color,
            label=label,
            linewidth=0,
        )
        left += values
    sensitivity_ax.set_xlim(0, 342)
    sensitivity_ax.set_xlabel("Rows in the retrospective 332-set")
    sensitivity_ax.set_yticks(y, labels)
    sensitivity_ax.set_title(
        r"\textbf{Composition depends on effect definition}",
        loc="left",
    )
    sensitivity_ax.grid(axis="x", color=COLORS["grid"], linewidth=0.5)
    for row_index, (beneficial, harmful, neutral) in enumerate(sensitivity):
        sensitivity_ax.text(
            beneficial + 4,
            y[row_index],
            f"{beneficial}/{harmful}/{neutral}",
            va="center",
            ha="left",
            fontsize=6.1,
        )
    return save_figure(fig, "fig3_ranking_and_label_sensitivity")


def main() -> None:
    required = [P3_METRICS, P3_TOPK, P2_RISK, P2_MARGIN]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing frozen figure inputs: {missing}")

    outputs: list[Path] = []
    outputs.extend(make_problem_figure())
    outputs.extend(make_observability_figure())
    outputs.extend(make_sensitivity_figure())

    manifest = {
        "schema_version": "calibguard.aaai27.figures.v2",
        "generator": str(Path(__file__).relative_to(ROOT)),
        "font_policy": (
            "LaTeX NewTX Type 1 fonts; final PDFs must pass pdffonts with "
            "no Type 3 and no CID/Identity-H fonts"
        ),
        "inputs": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in required
        },
        "outputs": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in outputs
        },
    }
    manifest_path = PAPER / "figure_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "figures": len(outputs) // 4,
                "files": len(outputs),
                "manifest": str(manifest_path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
