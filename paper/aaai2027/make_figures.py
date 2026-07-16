#!/usr/bin/env python3
"""Generate the leakage-corrected AAAI-27 figure family.

PDF is the publication master.  The script records exact source/output hashes
and uses LaTeX/NewTX so the figure PDFs embed Type 1 fonts accepted by the AAAI
author kit.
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

LINEAGE = PAPER / "feature_lineage_manifest.json"
INCIDENT = ROOT / "outputs/aaai_p3_label_leakage_incident.json"
P2_RISK = ROOT / "outputs/aaai_p2_risk_view_counts.csv"
P2_MARGIN = ROOT / "outputs/aaai_p2_effect_margin_counts.csv"
P3_METRICS = ROOT / "outputs/aaai_p3_v2_stats/aaai_p3_v2_clustered_metrics.csv"
P3_TOPK = ROOT / "outputs/aaai_p3_topk_composition.csv"

MODEL_ORDER = ["logistic", "linear_margin", "gradient_boosted", "small_mlp"]
MODEL_LABELS = ["Logistic", "Linear margin", "Gradient boosted", "Small MLP"]
TASK_ORDER = ["harmful_vs_safe", "beneficial_vs_no_risk"]
TASK_LABELS = ["Harm vs. safe", "Benefit vs. no-risk"]

COLORS = {
    "ink": "#24313A",
    "risk": "#355F8A",
    "risk_light": "#9CBBD4",
    "utility": "#C47A3A",
    "utility_light": "#E7BE98",
    "benefit": "#4E8A67",
    "harm": "#B85450",
    "neutral": "#B9BEC5",
    "legal": "#DCEBE5",
    "tuned": "#F3E2B9",
    "leak": "#F2D0CB",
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
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": COLORS["ink"],
        "axes.labelcolor": COLORS["ink"],
        "xtick.color": COLORS["ink"],
        "ytick.color": COLORS["ink"],
        "text.color": COLORS["ink"],
        "legend.frameon": False,
        "legend.fontsize": 6.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    }
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve()))


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.09,
        1.05,
        rf"\textbf{{{label}}}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
    )


def rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    facecolor: str,
    edgecolor: str,
    *,
    fontsize: float = 6.6,
    linewidth: float = 0.9,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            linewidth=linewidth,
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
        linespacing=1.08,
    )


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str | None = None,
    linestyle: str = "-",
    connectionstyle: str = "arc3",
    linewidth: float = 0.95,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=8.5,
            linewidth=linewidth,
            linestyle=linestyle,
            connectionstyle=connectionstyle,
            color=color or COLORS["ink"],
        )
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


def make_lineage_figure() -> list[Path]:
    lineage = json.loads(LINEAGE.read_text(encoding="utf-8"))
    incident = json.loads(INCIDENT.read_text(encoding="utf-8"))
    counts = {
        classification: sum(
            feature["classification"] == classification
            for feature in lineage["features"]
        )
        for classification in lineage["classifications"]
    }

    fig, ax = plt.subplots(figsize=(7.15, 2.58))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(
        0.50,
        0.975,
        r"\textbf{Legal information follows value lineage, not field naming}",
        ha="center",
        va="top",
        fontsize=8.5,
    )

    rounded_box(
        ax,
        0.015,
        0.55,
        0.15,
        0.22,
        "Current extrinsic\n$T_{\\mathrm{base}}$\n+\nproposal $T_{\\mathrm{prop}}$",
        COLORS["paper"],
        COLORS["ink"],
    )
    rounded_box(
        ax,
        0.215,
        0.55,
        0.18,
        0.22,
        "Pre-writeback evidence\ngeometry, support,\ntemporal and source cues",
        COLORS["legal"],
        COLORS["benefit"],
    )
    rounded_box(
        ax,
        0.45,
        0.55,
        0.17,
        0.22,
        "Leakage-repaired\n43-feature diagnostic\n(no policy threshold)",
        "#E8EEF4",
        COLORS["risk"],
    )
    rounded_box(
        ax,
        0.685,
        0.55,
        0.14,
        0.22,
        "Offline replay\nkeep vs. write",
        COLORS["paper"],
        COLORS["ink"],
    )
    rounded_box(
        ax,
        0.865,
        0.55,
        0.12,
        0.22,
        "Effect labels\nR0--R5",
        "#F7E9E7",
        COLORS["harm"],
    )
    for start, end in [
        ((0.165, 0.66), (0.215, 0.66)),
        ((0.395, 0.66), (0.45, 0.66)),
        ((0.62, 0.66), (0.685, 0.66)),
        ((0.825, 0.66), (0.865, 0.66)),
    ]:
        arrow(ax, start, end)

    rounded_box(
        ax,
        0.40,
        0.23,
        0.22,
        0.16,
        "Historical input:\n\\texttt{coverage\\_category}",
        COLORS["leak"],
        COLORS["harm"],
        fontsize=6.8,
        linewidth=1.1,
    )
    arrow(
        ax,
        (0.93, 0.55),
        (0.62, 0.31),
        color=COLORS["harm"],
        linestyle="--",
        connectionstyle="arc3,rad=-0.18",
        linewidth=1.2,
    )
    arrow(
        ax,
        (0.50, 0.39),
        (0.53, 0.55),
        color=COLORS["harm"],
        linestyle="--",
        linewidth=1.2,
    )
    probe = incident["label_invariance_probe"]
    ax.text(
        0.765,
        0.31,
        "Same non-label inputs:\n"
        f"harmful $\\rightarrow$ {probe['harmful_label_output'].replace('_', r'\_')}\n"
        f"no-risk $\\rightarrow$ {probe['no_risk_label_output'].replace('_', r'\_')}",
        ha="center",
        va="center",
        fontsize=6.1,
        color=COLORS["harm"],
    )
    ax.text(
        0.51,
        0.18,
        r"\textbf{removed}",
        ha="center",
        va="center",
        fontsize=7.0,
        color=COLORS["harm"],
    )
    ax.plot([0.425, 0.595], [0.25, 0.375], color=COLORS["harm"], lw=1.5)

    category_specs = [
        (
            0.02,
            0.04,
            0.23,
            COLORS["legal"],
            COLORS["benefit"],
            f"{counts['row_computation_label_free']} row-computation\nlabel-free fields",
        ),
        (
            0.275,
            0.04,
            0.23,
            COLORS["tuned"],
            "#A47720",
            f"{counts['label_tuned_execution_computable']} historically label-tuned\nbut runtime-computable fields",
        ),
        (
            0.53,
            0.04,
            0.23,
            COLORS["leak"],
            COLORS["harm"],
            f"{counts['direct_label_derived_audit_only']} direct label-derived\nfield (audit-only)",
        ),
    ]
    for x, y, width, face, edge, text in category_specs:
        rounded_box(ax, x, y, width, 0.10, text, face, edge, fontsize=6.2)
    ax.text(
        0.80,
        0.09,
        "Scene grouping and bootstrap\ncannot repair row-level target input.",
        ha="left",
        va="center",
        fontsize=6.4,
    )
    return save_figure(fig, "fig1_lineage_boundary")


def stacked_composition(
    ax: plt.Axes,
    labels: list[str],
    beneficial: np.ndarray,
    harmful: np.ndarray,
    neutral: np.ndarray,
    title: str,
) -> None:
    totals = beneficial + harmful + neutral
    b = beneficial / totals
    h = harmful / totals
    n = neutral / totals
    x = np.arange(len(labels))
    ax.bar(x, b, color=COLORS["benefit"], width=0.68, label="Beneficial")
    ax.bar(x, h, bottom=b, color=COLORS["harm"], width=0.68, label="Harmful")
    ax.bar(
        x,
        n,
        bottom=b + h,
        color=COLORS["neutral"],
        width=0.68,
        label="No-risk",
    )
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    ax.set_ylabel("Composition (\\%)")
    ax.set_title(title, pad=4)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.5, zorder=0)
    for index, (bv, hv, nv) in enumerate(
        zip(beneficial, harmful, neutral, strict=True)
    ):
        ax.text(
            index,
            1.005,
            f"{int(bv)}/{int(hv)}/{int(nv)}",
            ha="center",
            va="bottom",
            fontsize=5.45,
        )


def make_effect_semantics_figure() -> list[Path]:
    risk = pd.read_csv(P2_RISK).set_index("risk_name").loc[
        [
            "R0_nuscenes_match_uniform",
            "R1_nuscenes_nds_recall_quality_proxy",
            "R2_strict_localization",
            "R3_vru_safety",
            "R4_precision_pressure",
            "R5_confidence_quality",
        ]
    ]
    margin = pd.read_csv(P2_MARGIN)
    margin = margin[
        margin["population"].eq("p3_rank0_common_pool")
        & margin["source"].eq("all")
        & margin["margin"].isin([0.0, 0.0025, 0.005, 0.01, 0.02])
    ].sort_values("margin")

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.55))
    stacked_composition(
        axes[0],
        ["R0", "R1", "R2", "R3", "R4", "R5"],
        risk["beneficial"].to_numpy(float),
        risk["harmful"].to_numpy(float),
        risk["no_risk_change"].to_numpy(float),
        "Full BEVCalib population under six risk views",
    )
    panel_label(axes[0], "a")
    stacked_composition(
        axes[1],
        ["0", ".0025", ".005", ".01", ".02"],
        margin["beneficial"].to_numpy(float),
        margin["harmful"].to_numpy(float),
        margin["no_risk_change"].to_numpy(float),
        "Full two-source rank-0 pool under R0 margins",
    )
    panel_label(axes[1], "b")
    axes[1].set_xlabel("Absolute effect margin")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=3,
        columnspacing=1.2,
        handlelength=1.4,
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.84, bottom=0.23, wspace=0.26)
    return save_figure(fig, "fig2_effect_semantics")


def task_color(task: str) -> str:
    return COLORS["risk"] if task == "harmful_vs_safe" else COLORS["utility"]


def metric_panel(
    ax: plt.Axes,
    metrics: pd.DataFrame,
    value: str,
    low: str,
    high: str,
    ylabel: str,
    baseline: float | None = None,
) -> None:
    x = np.arange(len(MODEL_ORDER), dtype=float)
    offsets = {"harmful_vs_safe": -0.10, "beneficial_vs_no_risk": 0.10}
    for task, label in zip(TASK_ORDER, TASK_LABELS, strict=True):
        task_rows = (
            metrics[metrics["task"].eq(task)]
            .set_index("model")
            .loc[MODEL_ORDER]
        )
        values = task_rows[value].to_numpy(float)
        lows = task_rows[low].to_numpy(float)
        highs = task_rows[high].to_numpy(float)
        ax.errorbar(
            x + offsets[task],
            values,
            yerr=np.vstack([values - lows, highs - values]),
            fmt="o",
            ms=4.0,
            capsize=2.2,
            elinewidth=0.9,
            color=task_color(task),
            label=label,
            zorder=3,
        )
    if baseline is not None:
        ax.axhline(
            baseline,
            color=COLORS["neutral"],
            linestyle="--",
            linewidth=0.8,
            zorder=1,
        )
    ax.set_xticks(x, MODEL_LABELS, rotation=24, ha="right")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.5, zorder=0)


def make_corrective_reanalysis_figure() -> list[Path]:
    metrics = pd.read_csv(P3_METRICS)
    if "stratum" in metrics:
        metrics = metrics[metrics["stratum"].eq("all")]
    metrics = metrics[
        metrics["task"].isin(TASK_ORDER) & metrics["model"].isin(MODEL_ORDER)
    ]
    if len(metrics) != 8:
        raise RuntimeError(f"expected eight all-scene learned rows, found {len(metrics)}")

    topk = pd.read_csv(P3_TOPK)
    topk = topk[
        topk["task"].eq("beneficial_vs_no_risk")
        & topk["model"].isin(MODEL_ORDER)
        & topk["top_k"].eq(500)
    ].set_index("model").loc[MODEL_ORDER]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.15, 2.55),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.05]},
    )
    metric_panel(
        axes[0],
        metrics,
        "roc_auc",
        "roc_auc_ci95_low",
        "roc_auc_ci95_high",
        "Pooled OOF ROC--AUC",
        baseline=0.5,
    )
    axes[0].set_ylim(0.49, 0.68)
    axes[0].set_title("Weak separation after leak removal", pad=4)
    panel_label(axes[0], "a")

    metric_panel(
        axes[1],
        metrics,
        "ap_lift_over_prevalence",
        "ap_lift_over_prevalence_ci95_low",
        "ap_lift_over_prevalence_ci95_high",
        "AP / class prevalence",
        baseline=1.0,
    )
    axes[1].set_ylim(0.95, 1.95)
    axes[1].set_title("Limited imbalance-adjusted lift", pad=4)
    panel_label(axes[1], "b")

    x = np.arange(len(MODEL_ORDER))
    b = topk["beneficial"].to_numpy(float)
    h = topk["harmful"].to_numpy(float)
    n = topk["no_risk_change"].to_numpy(float)
    axes[2].bar(x, b, color=COLORS["benefit"], width=0.68, label="Beneficial")
    axes[2].bar(x, h, bottom=b, color=COLORS["harm"], width=0.68, label="Harmful")
    axes[2].bar(
        x,
        n,
        bottom=b + h,
        color=COLORS["neutral"],
        width=0.68,
        label="No-risk",
    )
    axes[2].set_xticks(x, MODEL_LABELS, rotation=24, ha="right")
    axes[2].set_ylim(0, 520)
    axes[2].set_ylabel("Rows in utility top-500")
    axes[2].set_title("No-risk dominates every top-500", pad=4)
    axes[2].grid(axis="y", color=COLORS["grid"], linewidth=0.5, zorder=0)
    panel_label(axes[2], "c")
    for index, (bv, hv, nv) in enumerate(zip(b, h, n, strict=True)):
        axes[2].text(
            index,
            505,
            f"{int(bv)}/{int(hv)}/{int(nv)}",
            ha="center",
            va="bottom",
            fontsize=5.25,
        )

    handles, labels = axes[0].get_legend_handles_labels()
    figure_handles = handles + [
        plt.Rectangle((0, 0), 1, 1, color=COLORS["benefit"]),
        plt.Rectangle((0, 0), 1, 1, color=COLORS["harm"]),
        plt.Rectangle((0, 0), 1, 1, color=COLORS["neutral"]),
    ]
    figure_labels = labels + ["Beneficial", "Harmful", "No-risk"]
    fig.legend(
        figure_handles,
        figure_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.015),
        ncol=5,
        columnspacing=0.8,
        handlelength=1.2,
    )
    fig.subplots_adjust(left=0.065, right=0.995, top=0.83, bottom=0.28, wspace=0.33)
    return save_figure(fig, "fig3_corrective_reanalysis")


def pdf_font_audit(path: Path) -> dict[str, object]:
    process = subprocess.run(
        ["pdffonts", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = [line for line in process.stdout.splitlines()[2:] if line.strip()]
    forbidden = [
        row
        for row in rows
        if "Type 3" in row or "CID" in row or "Identity-H" in row
    ]
    return {
        "font_rows": rows,
        "forbidden_font_rows": forbidden,
        "passed": not forbidden and bool(rows),
    }


def main() -> None:
    required = [LINEAGE, INCIDENT, P2_RISK, P2_MARGIN, P3_METRICS, P3_TOPK]
    missing = [rel(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"missing figure inputs: {missing}")

    outputs: list[Path] = []
    outputs.extend(make_lineage_figure())
    outputs.extend(make_effect_semantics_figure())
    outputs.extend(make_corrective_reanalysis_figure())

    pdf_audits = {
        rel(path): pdf_font_audit(path)
        for path in outputs
        if path.suffix.lower() == ".pdf"
    }
    if not all(audit["passed"] for audit in pdf_audits.values()):
        raise RuntimeError(f"figure font audit failed: {pdf_audits}")

    manifest = {
        "schema_version": "calibguard.aaai27.figures.v3",
        "generator": rel(Path(__file__)),
        "scientific_conclusions": {
            "fig1_lineage_boundary": (
                "the historical target-derived coverage_category violated the "
                "pre-writeback information boundary"
            ),
            "fig2_effect_semantics": (
                "the fixed 332-row interpretation changes with risk view and "
                "minimum-effect margin"
            ),
            "fig3_corrective_reanalysis": (
                "after leak removal both tasks are weak and the predeclared "
                "observability gate fails"
            ),
        },
        "font_policy": (
            "LaTeX NewTX Type 1 fonts; no Type 3, CID, or Identity-H entries"
        ),
        "inputs": {rel(path): sha256(path) for path in required},
        "outputs": {rel(path): sha256(path) for path in outputs},
        "pdf_font_audit": pdf_audits,
    }
    manifest_path = PAPER / "figure_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
