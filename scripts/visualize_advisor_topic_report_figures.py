#!/usr/bin/env python3
"""Draw restrained advisor-topic-report figures from frozen CalibGuard artifacts.

These figures are presentation/report material only. They do not change the
frozen policy, accept new candidates, or introduce a recovery scorer.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image, ImageDraw, ImageFont


def detect_root() -> Path:
    cwd = Path.cwd().resolve()
    if (cwd / "outputs").exists() and (cwd / "reports").exists():
        return cwd
    script_root = Path(__file__).resolve().parents[1]
    if (script_root / "outputs").exists() and (script_root / "reports").exists():
        return script_root
    return cwd


ROOT = detect_root()
OUTPUT_DIR = ROOT / "reports" / "figures" / "advisor_topic_report"
MANIFEST = OUTPUT_DIR / "figure_manifest.json"
QA_REPORT = OUTPUT_DIR / "figure_qa_report.json"
CONTACT_SHEET = OUTPUT_DIR / "contact_sheet.png"

STAGE10_12_REPORT = ROOT / "outputs" / "stage10_12_full_68298_frozen_transfer_report.json"
STAGE10_13_RECOVERY = ROOT / "outputs" / "stage10_13_low_risk_recovery_candidates.csv"
STAGE10_14_HARMFUL = ROOT / "outputs" / "stage10_14_harmful_recovery_pool_autopsy.csv"
STAGE10_14_NO_RISK = ROOT / "outputs" / "stage10_14_no_risk_rwise_decomposition.csv"
STAGE10_15A_SECONDARY = ROOT / "outputs" / "stage10_15a_secondary_risk_proxy_audit.csv"
STAGE10_15A_FRONT = ROOT / "outputs" / "stage10_15a_front_tail_override_audit.csv"
STAGE10_16_SPLIT = ROOT / "outputs" / "stage10_16_full_split_robustness_table.csv"
STAGE10_17_ABLATION = ROOT / "outputs" / "stage10_17_full_baseline_ablation_table.csv"
STAGE12_1_CURVES_JSON = ROOT / "outputs" / "stage12_1_risk_coverage_curves.json"
STAGE12_2_METHOD = ROOT / "outputs" / "stage12_2_method_formalization_report.json"
STAGE12_6_REPORT = ROOT / "outputs" / "stage12_6_cvpr_enhancement_package_report.json"
POLICY_TABLE = ROOT / "outputs" / "stage10_12_full_68298_frozen_policy_table.json"

CJK_FONT_CANDIDATES = [
    Path("/mnt/c/Windows/Fonts/STZHONGS.TTF"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
    Path("/mnt/c/Windows/Fonts/msyh.ttc"),
    Path("/mnt/c/Windows/Fonts/simhei.ttf"),
]
LATIN_FONT_CANDIDATES = [
    Path("/mnt/c/Windows/Fonts/arial.ttf"),
    Path("/usr/share/fonts/truetype/msttcorefonts/Arial.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
]
LATIN_BOLD_FONT_CANDIDATES = [
    Path("/mnt/c/Windows/Fonts/arialbd.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
]
LATIN_ITALIC_FONT_CANDIDATES = [
    Path("/mnt/c/Windows/Fonts/ariali.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"),
]

TITLE_FS = 12
PANEL_TITLE_FS = 10
AXIS_FS = 9.5
TICK_FS = 8.5
ANNOT_FS = 8.5
LEGEND_FS = 8
BOX_FS = 9.5
BOX_FS_SMALL = 8

PRESETS = {
    "flow": {
        "figsize": (10.0, 5.6),
        "adjust": {"left": 0.06, "right": 0.94, "bottom": 0.12, "top": 0.86},
    },
    "report_chart": {
        "figsize": (7.2, 4.0),
        "adjust": {"left": 0.18, "right": 0.94, "bottom": 0.22, "top": 0.82},
    },
    "report_barh": {
        "figsize": (7.2, 3.8),
        "adjust": {"left": 0.23, "right": 0.94, "bottom": 0.22, "top": 0.82},
    },
    "report_wide": {
        "figsize": (7.2, 3.4),
        "adjust": {"left": 0.12, "right": 0.95, "bottom": 0.20, "top": 0.80},
    },
    "report_tall": {
        "figsize": (7.2, 4.4),
        "adjust": {"left": 0.18, "right": 0.95, "bottom": 0.25, "top": 0.82},
    },
}

BG = "#FFFFFF"
INK = "#20242A"
MUTED = "#65717E"
GRID = "#E7EBF0"
HAIRLINE = "#D4DAE2"
PANEL = "#F7F9FB"
BLUE = "#4E79A7"
BLUE_LIGHT = "#EEF4FA"
RED = "#B7655D"
RED_LIGHT = "#F7ECEA"
GRAY = "#9AA3AD"
GRAY_LIGHT = "#F1F3F6"
ORANGE = "#C6904B"
ORANGE_LIGHT = "#F8F0E4"
PURPLE = "#7D6DA8"
PURPLE_LIGHT = "#F1EEF8"

LABELS = {
    "beneficial": "Beneficial",
    "harmful": "Harmful",
    "no_risk_change": "No Improvement",
}
COLORS = {
    "beneficial": BLUE,
    "harmful": RED,
    "no_risk_change": GRAY,
}
METHOD_SHORT = {
    "direct writeback / accept all upstream candidates": "Direct\nWriteback",
    "Stage 10.1 naive Gate F transfer": "Small Rule\nTransfer",
    "positive-only v6 fixed gate": "Multi-camera\nOnly",
    "multicam positive without risk-tail veto": "Without Local\nRisk Filtering",
    "Stage 10.4 intermediate prewriteback rule": "Early\nRule",
    "Stage 10.8 frozen policy full transfer": "Conservative\nStrategy",
}


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_int(value: int | float) -> str:
    return f"{int(round(float(value))):,}"


def fmt_pct(frac: float) -> str:
    return f"{frac * 100:.1f}%"


def clamp01(value: Any) -> float:
    if pd.isna(value):
        return 0.0
    return float(min(max(float(value), 0.0), 1.0))


def setup_style() -> dict[str, str]:
    cjk_path = next((path for path in CJK_FONT_CANDIDATES if path.exists()), None)
    latin_path = next((path for path in LATIN_FONT_CANDIDATES if path.exists()), None)
    latin_bold_path = next((path for path in LATIN_BOLD_FONT_CANDIDATES if path.exists()), None)
    latin_italic_path = next((path for path in LATIN_ITALIC_FONT_CANDIDATES if path.exists()), None)
    if cjk_path is None or latin_path is None:
        raise FileNotFoundError("No usable CJK/Latin report font found")

    for font_path in [latin_path, latin_bold_path, latin_italic_path, cjk_path]:
        if font_path is not None and font_path.exists():
            font_manager.fontManager.addfont(str(font_path))

    latin_family = font_manager.FontProperties(fname=str(latin_path)).get_name()
    cjk_family = font_manager.FontProperties(fname=str(cjk_path)).get_name()
    font_stack = [latin_family, cjk_family, "Arial", "STZhongsong", "DejaVu Sans", "sans-serif"]

    mpl.rcParams.update(
        {
            "font.family": font_stack,
            "font.sans-serif": font_stack,
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "savefig.facecolor": BG,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "font.size": 9.5,
            "axes.titlesize": TITLE_FS,
            "axes.labelsize": AXIS_FS,
            "xtick.labelsize": TICK_FS,
            "ytick.labelsize": TICK_FS,
            "legend.fontsize": LEGEND_FS,
            "legend.frameon": False,
        }
    )
    return {
        "latin": latin_family,
        "latin_path": str(latin_path),
        "cjk": cjk_family,
        "cjk_path": str(cjk_path),
    }


def despine(ax: plt.Axes, grid_axis: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.8)
        ax.set_axisbelow(True)


def bottom_legend(
    fig: plt.Figure,
    handles: list[Any],
    labels: list[str],
    *,
    ncol: int = 3,
    y: float = 0.035,
    fontsize: float = LEGEND_FS,
) -> None:
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        frameon=False,
        fontsize=fontsize,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=1.2,
    )


def warn_overlapping_text(fig: plt.Figure, name: str) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [text for ax in fig.axes for text in ax.texts if text.get_visible()]
    boxes: list[tuple[str, Any]] = []
    for text in texts:
        try:
            label = text.get_text().replace("\n", " ")
            bbox = text.get_window_extent(renderer=renderer).expanded(1.03, 1.08)
            boxes.append((label, bbox))
        except Exception:
            continue
    overlaps: list[tuple[str, str]] = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                overlaps.append((boxes[i][0], boxes[j][0]))
    if overlaps:
        print(f"[overlap warning] {name}: {overlaps[:8]}")


def add_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    wh: tuple[float, float],
    text: str,
    *,
    fc: str,
    ec: str,
    color: str = INK,
    fontsize: float = BOX_FS,
    weight: str = "normal",
    linestyle: str = "solid",
) -> None:
    patch = FancyBboxPatch(
        xy,
        wh[0],
        wh[1],
        boxstyle="round,pad=0.015,rounding_size=0.018",
        fc=fc,
        ec=ec,
        lw=1.2,
        linestyle=linestyle,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + wh[0] / 2,
        xy[1] + wh[1] / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=color,
        fontweight=weight,
        linespacing=1.15,
    )


def add_card(
    ax: plt.Axes,
    xy: tuple[float, float],
    wh: tuple[float, float],
    title: str,
    subtitle: str | None = None,
    *,
    fc: str,
    ec: str,
    title_color: str = INK,
    lw: float = 1.1,
    title_fontsize: float | None = None,
    subtitle_fontsize: float = 7.5,
) -> None:
    patch = FancyBboxPatch(
        xy,
        wh[0],
        wh[1],
        boxstyle="round,pad=0.018,rounding_size=0.025",
        fc=fc,
        ec=ec,
        lw=lw,
    )
    ax.add_patch(patch)
    if title_fontsize is None:
        title_fontsize = ANNOT_FS if subtitle else BOX_FS
    ax.text(
        xy[0] + wh[0] / 2,
        xy[1] + wh[1] * (0.67 if subtitle else 0.50),
        title,
        ha="center",
        va="center",
        fontsize=title_fontsize,
        fontweight="bold",
        color=title_color,
        linespacing=0.92,
    )
    if subtitle:
        ax.text(
            xy[0] + wh[0] / 2,
            xy[1] + wh[1] * 0.24,
            subtitle,
            ha="center",
            va="center",
            fontsize=subtitle_fontsize,
            color=MUTED,
        )


def add_container(
    ax: plt.Axes,
    xy: tuple[float, float],
    wh: tuple[float, float],
    title: str,
    *,
    fc: str = PANEL,
    ec: str = HAIRLINE,
) -> None:
    patch = FancyBboxPatch(
        xy,
        wh[0],
        wh[1],
        boxstyle="round,pad=0.025,rounding_size=0.030",
        fc=fc,
        ec=ec,
        lw=1.2,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + 0.035,
        xy[1] + wh[1] - 0.055,
        title,
        ha="left",
        va="center",
        fontsize=BOX_FS,
        fontweight="bold",
        color=INK,
    )


def add_down_arrow(ax: plt.Axes, x: float, y0: float, y1: float) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x, y0),
            (x, y1),
            arrowstyle="-|>",
            mutation_scale=11,
            lw=1.0,
            color=MUTED,
            shrinkA=3,
            shrinkB=3,
        )
    )


def add_arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=14,
            lw=1.3,
            color=MUTED,
            shrinkA=4,
            shrinkB=4,
        )
    )


def save_pub(
    fig: plt.Figure,
    name: str,
    *,
    sources: list[str],
    note: str,
    manifest: list[dict[str, Any]],
    preset: str = "report_chart",
    crop: bool = False,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT_DIR / Path(name).stem
    style = PRESETS[preset]
    fig.set_size_inches(*style["figsize"], forward=True)
    fig.subplots_adjust(**style["adjust"])
    warn_overlapping_text(fig, name)
    bbox = "tight" if crop else None
    pad = 0.08 if crop else None
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches=bbox, pad_inches=pad)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches=bbox, pad_inches=pad)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches=bbox, pad_inches=pad)
    fig.savefig(
        stem.with_suffix(".tiff"),
        dpi=300,
        bbox_inches=bbox,
        pad_inches=pad,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)
    manifest.append(
        {
            "figure": rel(stem.with_suffix(".png")),
            "exports": {
                "png": rel(stem.with_suffix(".png")),
                "svg": rel(stem.with_suffix(".svg")),
                "pdf": rel(stem.with_suffix(".pdf")),
                "tiff": rel(stem.with_suffix(".tiff")),
            },
            "preset": preset,
            "size_inches": style["figsize"],
            "crop": crop,
            "bbox_inches": "tight" if crop else None,
            "sources": sources,
            "note": note,
        }
    )


def clean_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in OUTPUT_DIR.glob("fig*"):
        if path.suffix.lower() in {".png", ".svg", ".pdf", ".tiff"}:
            path.unlink()


def iter_policy_rows(path: Path):
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8") as handle:
        buffer = ""
        while '"rows"' not in buffer:
            chunk = handle.read(65536)
            if not chunk:
                raise RuntimeError(f"Could not find rows array in {path}")
            buffer += chunk
        rows_pos = buffer.index('"rows"')
        array_start = buffer.index("[", rows_pos) + 1
        buffer = buffer[array_start:]
        while True:
            buffer = buffer.lstrip()
            if buffer.startswith(","):
                buffer = buffer[1:].lstrip()
            if buffer.startswith("]"):
                return
            try:
                row, end = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                chunk = handle.read(65536)
                if not chunk:
                    raise
                buffer += chunk
                continue
            yield row
            buffer = buffer[end:]


def load_accept_examples() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in iter_policy_rows(POLICY_TABLE):
        if row.get("stage10_9_policy_bucket") != "R0_safe_accept":
            continue
        evidence = row.get("primary_evidence", {})
        rows.append(
            {
                "multicam_positive": evidence.get("multicam_positive_v6_1", 0),
                "safe_transition": evidence.get("safe_transition_support", 0),
                "target_structure_support": evidence.get("target_structure_support", 0),
                "low_confidence": evidence.get("low_confidence_semantic_ratio", 0),
                "front_top1_risk": row.get("front_top1_risk", 0),
                "front_boundary_damage_tail": row.get("front_boundary_damage_tail", 0),
                "support_camera_count_ge_0_20": evidence.get("support_camera_count_ge_0_20", row.get("support_camera_count_ge_0_20", 0)),
            }
        )
    if not rows:
        raise RuntimeError("No R0_safe_accept rows found in frozen policy table")
    return pd.DataFrame(rows)


def fig01_problem_definition(manifest: list[dict[str, Any]], stage12_6: dict[str, Any]) -> None:
    main = stage12_6["main_result"]
    fig, ax = plt.subplots()
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(
        0.50,
        0.92,
        "Problem Setting",
        ha="center",
        va="center",
        fontsize=TITLE_FS,
        fontweight="bold",
        color=INK,
    )

    add_card(
        ax,
        (0.32, 0.80),
        (0.36, 0.08),
        "Extrinsic Drift",
        "vehicle operation",
        fc=GRAY_LIGHT,
        ec=GRAY,
    )
    add_down_arrow(ax, 0.50, 0.80, 0.73)

    add_card(
        ax,
        (0.32, 0.65),
        (0.36, 0.08),
        "Upstream Calibration Candidate",
        fc=GRAY_LIGHT,
        ec=GRAY,
    )
    add_down_arrow(ax, 0.50, 0.65, 0.57)

    add_container(
        ax,
        (0.18, 0.34),
        (0.64, 0.24),
        "Pre-writeback Risk Guard",
        fc="#FAFBFC",
        ec=BLUE,
    )
    add_card(
        ax,
        (0.23, 0.385),
        (0.25, 0.105),
        "Allowed Before Writeback",
        "sensor / geometry / temporal",
        fc=BLUE_LIGHT,
        ec=BLUE,
        title_color=BLUE,
    )
    add_card(
        ax,
        (0.52, 0.385),
        (0.25, 0.105),
        "Forbidden Before Writeback",
        "GT / mAP / detections",
        fc=RED_LIGHT,
        ec=RED,
        title_color=RED,
    )

    add_down_arrow(ax, 0.50, 0.34, 0.28)
    add_card(
        ax,
        (0.30, 0.185),
        (0.40, 0.09),
        "Decision",
        "Accept / Defer / Diagnose",
        fc=GRAY_LIGHT,
        ec=GRAY,
    )

    badge = FancyBboxPatch(
        (0.74, 0.205),
        0.10,
        0.055,
        boxstyle="round,pad=0.010,rounding_size=0.018",
        fc=BLUE_LIGHT,
        ec=BLUE,
        lw=0.9,
    )
    ax.add_patch(badge)
    ax.text(
        0.79,
        0.233,
        f"{main['beneficial']}/{main['harmful']}/{main['no_risk_change']}",
        ha="center",
        va="center",
        fontsize=7,
        color=BLUE,
        fontweight="bold",
    )
    save_pub(
        fig,
        "fig01_problem_definition.png",
        sources=[rel(STAGE12_6_REPORT), rel(STAGE12_2_METHOD)],
        note="Problem-setting diagram with writeback guard position and information boundary.",
        manifest=manifest,
        preset="flow",
        crop=True,
    )


def fig02_candidate_pool(manifest: list[dict[str, Any]], stage12_1: dict[str, Any]) -> None:
    counts = stage12_1["full_pool_label_counts"]
    keys = ["beneficial", "harmful", "no_risk_change"]
    values = np.array([counts[key] for key in keys], dtype=float)
    total = values.sum()
    fig, ax = plt.subplots()
    y = np.arange(3)
    ax.barh(y, values, color=[COLORS[k] for k in keys], height=0.50)
    ax.set_yticks(y, [LABELS[k].replace("\n", " ") for k in keys])
    ax.invert_yaxis()
    ax.set_xlabel("Number of Candidates", fontsize=AXIS_FS)
    ax.set_title("Full Candidate Pool Composition", fontsize=TITLE_FS, fontweight="bold", pad=8)
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.set_xlim(0, values.max() * 1.16)
    for i, value in enumerate(values):
        ax.text(value + values.max() * 0.018, i, f"{fmt_int(value)}  {fmt_pct(value / total)}", va="center", fontsize=ANNOT_FS)
    despine(ax, "x")
    save_pub(
        fig,
        "fig02_candidate_pool_composition.png",
        sources=[rel(STAGE12_1_CURVES_JSON)],
        note="Horizontal bar chart only; no duplicate donut chart.",
        manifest=manifest,
        preset="report_barh",
    )


def fig03_direct_vs_conservative(manifest: list[dict[str, Any]], ablation: pd.DataFrame) -> None:
    keep = [
        "direct writeback / accept all upstream candidates",
        "Stage 10.8 frozen policy full transfer",
    ]
    df = ablation[ablation["method"].isin(keep)].copy()
    df["short"] = df["method"].map({"direct writeback / accept all upstream candidates": "Direct Writeback", "Stage 10.8 frozen policy full transfer": "Conservative Strategy"})
    df["order"] = df["method"].map({keep[0]: 0, keep[1]: 1})
    df = df.sort_values("order")
    rows = df.set_index("short")[["accepted_rows", "beneficial", "harmful", "no_risk_change"]].to_dict("index")

    fig, ax = plt.subplots()
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Direct Writeback vs Conservative Strategy", fontsize=TITLE_FS, fontweight="bold", pad=8)
    key_y = 0.84
    for i, (label, color) in enumerate([("Beneficial", BLUE), ("Harmful", RED), ("No Significant Improvement", GRAY)]):
        x = 0.18 + i * 0.22
        ax.add_patch(Rectangle((x, key_y - 0.015), 0.025, 0.03, fc=color, ec=color))
        ax.text(x + 0.035, key_y, label, va="center", fontsize=LEGEND_FS)

    row_specs = [
        ("Direct Writeback", "Direct Writeback", 0.58),
        ("Conservative Strategy", "Conservative Strategy", 0.28),
    ]
    for display, key, y in row_specs:
        row = rows[key]
        total = row["accepted_rows"]
        add_box(ax, (0.04, y - 0.07), (0.31, 0.14), display, fc=PANEL, ec=HAIRLINE, weight="bold", fontsize=BOX_FS)
        ax.text(0.39, y + 0.060, f"{fmt_int(row['beneficial'])} / {fmt_int(row['harmful'])} / {fmt_int(row['no_risk_change'])}", ha="left", va="center", fontsize=AXIS_FS, fontweight="bold")
        ax.text(0.39, y - 0.060, f"total {fmt_int(total)}", ha="left", va="center", fontsize=ANNOT_FS, color=MUTED)
        x0, width = 0.70, 0.25
        left = x0
        for data_key in ["beneficial", "harmful", "no_risk_change"]:
            value = row[data_key]
            frac = value / total if total else 0
            if frac <= 0:
                continue
            ax.add_patch(Rectangle((left, y - 0.045), width * frac, 0.09, fc=COLORS[data_key], ec=BG, lw=0.8))
            left += width * frac
        ax.add_patch(Rectangle((x0, y - 0.045), width, 0.09, fill=False, ec=HAIRLINE, lw=0.8))
    save_pub(
        fig,
        "fig03_direct_vs_conservative.png",
        sources=[rel(STAGE10_17_ABLATION)],
        note="Core result comparison without log-scaled stacked bars.",
        manifest=manifest,
        preset="report_wide",
    )


def fig04_method_overview(manifest: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots()
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(
        0.5,
        0.91,
        "Pre-writeback Risk Control Framework",
        ha="center",
        va="center",
        fontsize=TITLE_FS,
        fontweight="bold",
        color=INK,
    )

    add_card(
        ax,
        (0.06, 0.52),
        (0.22, 0.16),
        "Candidate +\nSensor Evidence",
        "writeback-before only",
        fc=GRAY_LIGHT,
        ec=GRAY,
        title_color=INK,
        title_fontsize=BOX_FS,
        subtitle_fontsize=BOX_FS_SMALL,
    )

    add_container(
        ax,
        (0.36, 0.38),
        (0.30, 0.36),
        "Risk Guard",
        fc="#FAFBFC",
        ec=BLUE,
    )

    evidence_specs = [
        ("Positive Evidence", "support", BLUE_LIGHT, BLUE),
        ("Risk Evidence", "veto", RED_LIGHT, RED),
        ("Temporal Evidence", "consistency", GRAY_LIGHT, GRAY),
    ]
    ys = [0.585, 0.49, 0.395]
    for y, (title, subtitle, fc, ec) in zip(ys, evidence_specs, strict=True):
        add_card(
            ax,
            (0.405, y),
            (0.21, 0.075),
            title,
            subtitle,
            fc=fc,
            ec=ec,
            title_color=ec,
            title_fontsize=8.2,
            subtitle_fontsize=6.8,
            lw=0.9,
        )

    decision_specs = [
        ("ACCEPT", "332 / 0 / 0", BLUE_LIGHT, BLUE),
        ("DEFER", "evidence gap", ORANGE_LIGHT, ORANGE),
        ("DIAGNOSE", "risk pattern", PURPLE_LIGHT, PURPLE),
    ]
    for y, (title, subtitle, fc, ec) in zip(ys, decision_specs, strict=True):
        add_card(
            ax,
            (0.75, y),
            (0.18, 0.075),
            title,
            subtitle,
            fc=fc,
            ec=ec,
            title_color=ec,
            title_fontsize=8.0,
            subtitle_fontsize=6.8,
            lw=0.9,
        )

    ax.add_patch(
        FancyArrowPatch(
            (0.28, 0.60),
            (0.36, 0.535),
            arrowstyle="-|>",
            mutation_scale=11,
            lw=1.0,
            color=MUTED,
            shrinkA=4,
            shrinkB=4,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (0.66, 0.535),
            (0.75, 0.535),
            arrowstyle="-|>",
            mutation_scale=11,
            lw=1.0,
            color=MUTED,
            shrinkA=4,
            shrinkB=4,
        )
    )

    ax.plot([0.08, 0.92], [0.25, 0.25], color=MUTED, lw=0.8, ls=(0, (4, 4)))
    ax.text(
        0.50,
        0.215,
        "audit only: labels / mAP / NDS, not used before writeback",
        ha="center",
        va="center",
        fontsize=BOX_FS_SMALL,
        color=MUTED,
    )
    save_pub(
        fig,
        "fig04_method_overview.png",
        sources=[rel(STAGE12_2_METHOD), rel(STAGE12_6_REPORT)],
        note="Horizontal method overview with central pre-writeback risk guard.",
        manifest=manifest,
        preset="flow",
        crop=True,
    )


def fig05_evidence_profiles(
    manifest: list[dict[str, Any]],
    accept_examples: pd.DataFrame,
    recovery: pd.DataFrame,
    harmful: pd.DataFrame,
    no_risk: pd.DataFrame,
) -> None:
    positive_metrics = ["Multi-camera", "Temporal", "Structure"]
    risk_metrics = ["Front-view Risk", "Boundary Damage"]
    accepted = accept_examples.assign(
        positive_score=(
            accept_examples["multicam_positive"]
            + accept_examples["safe_transition"]
            + accept_examples["target_structure_support"]
        )
        / 3,
        risk_score=(accept_examples["front_top1_risk"] + accept_examples["front_boundary_damage_tail"]) / 2,
    ).sort_values(["positive_score", "risk_score"], ascending=[False, True]).head(3)

    accepted_positive = [
        accepted["multicam_positive"].map(clamp01).mean(),
        accepted["safe_transition"].map(clamp01).mean(),
        accepted["target_structure_support"].map(clamp01).mean(),
    ]
    accepted_risk = [
        accepted["front_top1_risk"].map(clamp01).mean(),
        accepted["front_boundary_damage_tail"].map(clamp01).mean(),
    ]

    def profile(row: pd.Series) -> tuple[list[float], list[float]]:
        positive = [
            clamp01(row.get("multicam_positive_v6_1", row.get("multicam_positive_strength", 0))),
            clamp01(row.get("safe_transition_support", 0)),
            clamp01(row.get("target_structure_support", 0)),
        ]
        risk = [
            clamp01(row.get("front_risk_tail", 0)),
            clamp01(row.get("front_damage_tail", row.get("front_boundary_damage_tail", 0))),
        ]
        return positive, risk

    deferred_rows = [
        ("Deferred Beneficial", recovery[recovery["R0_label_for_audit"].eq("beneficial")].sort_values("target_structure_support", ascending=False).iloc[0], BLUE),
        ("Deferred Harmful", harmful.sort_values("front_risk_tail", ascending=False).iloc[0], RED),
        ("Deferred No Improvement", no_risk[no_risk["no_risk_decomposition"].eq("secondary_risk_no_risk")].sort_values("front_risk_tail", ascending=False).iloc[0], GRAY),
    ]

    fig = plt.figure()
    gs = fig.add_gridspec(
        2,
        2,
        left=0.18,
        right=0.96,
        bottom=0.24,
        top=0.80,
        hspace=0.58,
        wspace=0.38,
    )
    fig.suptitle("Evidence Profile Contrast", fontsize=TITLE_FS, fontweight="bold", y=0.94)
    ax_ap = fig.add_subplot(gs[0, 0])
    ax_dp = fig.add_subplot(gs[0, 1])
    ax_ar = fig.add_subplot(gs[1, 0])
    ax_dr = fig.add_subplot(gs[1, 1])

    y_pos = np.arange(len(positive_metrics))
    ax_ap.barh(y_pos, accepted_positive, color=BLUE, height=0.46)
    ax_ap.set_yticks(y_pos, positive_metrics)
    ax_ap.invert_yaxis()
    ax_ap.set_xlim(0, 1)
    ax_ap.set_title("Accepted: Positive", fontsize=PANEL_TITLE_FS, fontweight="bold", pad=5)
    ax_ap.tick_params(axis="both", labelsize=TICK_FS)
    despine(ax_ap, "x")

    offsets = [-0.22, 0.0, 0.22]
    for offset, (label, row, color) in zip(offsets, deferred_rows, strict=True):
        positive, _ = profile(row)
        ax_dp.barh(y_pos + offset, positive, height=0.18, color=color, label=label)
    ax_dp.set_yticks(y_pos, positive_metrics)
    ax_dp.set_yticklabels([])
    ax_dp.tick_params(axis="both", labelsize=TICK_FS)
    ax_dp.tick_params(axis="y", labelleft=False)
    ax_dp.invert_yaxis()
    ax_dp.set_xlim(0, 1)
    ax_dp.set_title("Deferred: Positive", fontsize=PANEL_TITLE_FS, fontweight="bold", pad=5)
    despine(ax_dp, "x")

    y_risk = np.arange(len(risk_metrics))
    ax_ar.barh(y_risk, accepted_risk, color=RED, height=0.42, alpha=0.78)
    ax_ar.set_yticks(y_risk, risk_metrics)
    ax_ar.invert_yaxis()
    ax_ar.set_xlim(0, 1)
    ax_ar.set_title("Accepted: Risk", fontsize=PANEL_TITLE_FS, fontweight="bold", pad=5)
    ax_ar.tick_params(axis="both", labelsize=TICK_FS)
    despine(ax_ar, "x")

    for offset, (label, row, color) in zip(offsets, deferred_rows, strict=True):
        _, risk = profile(row)
        ax_dr.barh(y_risk + offset, risk, height=0.18, color=color, label=label)
    ax_dr.set_yticks(y_risk, risk_metrics)
    ax_dr.set_yticklabels([])
    ax_dr.tick_params(axis="both", labelsize=TICK_FS)
    ax_dr.tick_params(axis="y", labelleft=False)
    ax_dr.invert_yaxis()
    ax_dr.set_xlim(0, 1)
    ax_dr.set_title("Deferred: Risk", fontsize=PANEL_TITLE_FS, fontweight="bold", pad=5)
    despine(ax_dr, "x")

    handles, legend_labels = ax_dp.get_legend_handles_labels()
    bottom_legend(fig, handles, legend_labels, ncol=3, y=0.055, fontsize=7.5)

    save_pub(
        fig,
        "fig05_evidence_profile_contrast.png",
        sources=[rel(POLICY_TABLE), rel(STAGE10_13_RECOVERY), rel(STAGE10_14_HARMFUL), rel(STAGE10_14_NO_RISK)],
        note="Grouped evidence bars; positive and risk axes are separated.",
        manifest=manifest,
        preset="report_tall",
    )


def fig06_decision_regions(manifest: list[dict[str, Any]], stage10_12: dict[str, Any]) -> None:
    buckets = stage10_12["overall_policy_bucket_counts"]
    fig, ax = plt.subplots()
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(
        0.50,
        0.91,
        "Pre-writeback Decision Map",
        ha="center",
        va="center",
        fontsize=TITLE_FS,
        fontweight="bold",
        color=INK,
    )

    regions = [
        ("ACCEPT", buckets["R0_safe_accept"]["rows"], (0.18, 0.56), (0.29, 0.18), BLUE_LIGHT, BLUE),
        ("RISK CONFLICT", buckets["risk_conflict_defer"]["rows"], (0.55, 0.56), (0.29, 0.18), RED_LIGHT, RED),
        ("INSUFFICIENT\nEVIDENCE", buckets["defer"]["rows"], (0.18, 0.30), (0.29, 0.18), GRAY_LIGHT, GRAY),
        ("SECONDARY\nRISK", buckets["secondary_risk_defer"]["rows"], (0.55, 0.30), (0.29, 0.18), ORANGE_LIGHT, ORANGE),
    ]
    for title, count, xy, wh, fc, ec in regions:
        add_card(
            ax,
            xy,
            wh,
            title,
            fmt_int(count),
            fc=fc,
            ec=ec,
            title_color=ec,
            title_fontsize=9.0,
            subtitle_fontsize=8.0,
            lw=1.1,
        )

    add_card(
        ax,
        (0.64, 0.15),
        (0.20, 0.105),
        "DIAGNOSE",
        fmt_int(buckets["reject_diagnostic"]["rows"]),
        fc=PURPLE_LIGHT,
        ec=PURPLE,
        title_color=PURPLE,
        title_fontsize=8.0,
        subtitle_fontsize=7.2,
        lw=1.0,
    )

    origin = (0.14, 0.09)
    ax.add_patch(
        FancyArrowPatch(
            origin,
            (0.89, 0.09),
            arrowstyle="-|>",
            mutation_scale=12,
            lw=1.0,
            color=MUTED,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            origin,
            (0.14, 0.80),
            arrowstyle="-|>",
            mutation_scale=12,
            lw=1.0,
            color=MUTED,
        )
    )
    ax.text(0.515, 0.035, "Risk Evidence", ha="center", va="center", fontsize=AXIS_FS, color=MUTED, fontweight="bold")
    ax.text(0.075, 0.49, "Positive Evidence", ha="center", va="center", fontsize=AXIS_FS, color=MUTED, fontweight="bold", rotation=90)
    save_pub(
        fig,
        "fig06_decision_regions.png",
        sources=[rel(STAGE10_12_REPORT)],
        note="Decision map with four soft regions and a diagnostic corner card.",
        manifest=manifest,
        preset="flow",
        crop=True,
    )


def fig07_strategy_comparison(manifest: list[dict[str, Any]], ablation: pd.DataFrame) -> None:
    keep = list(METHOD_SHORT)
    df = ablation[ablation["method"].isin(keep)].copy()
    df["short"] = df["method"].map(METHOD_SHORT)
    df["order"] = df["method"].map({method: i for i, method in enumerate(keep)})
    df = df.sort_values("order")
    labels = df["short"].tolist()
    y = np.arange(len(df))
    fig = plt.figure()
    gs = fig.add_gridspec(
        1,
        2,
        left=0.16,
        right=0.96,
        bottom=0.22,
        top=0.78,
        width_ratios=[0.90, 1.10],
        wspace=0.38,
    )
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    fig.suptitle("Strategy Comparison", fontsize=TITLE_FS, fontweight="bold", y=0.94)

    ax1.barh(y, df["accepted_rows"], color=GRAY, height=0.48)
    ax1.set_yticks(y, labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Accepted Candidates", fontsize=AXIS_FS)
    ax1.set_title("Accepted Count", fontsize=PANEL_TITLE_FS, fontweight="bold", pad=6)
    ax1.tick_params(axis="both", labelsize=TICK_FS)
    ax1.set_xlim(0, float(df["accepted_rows"].max()) * 1.18)
    for yi, total in zip(y, df["accepted_rows"], strict=True):
        ax1.text(total + float(df["accepted_rows"].max()) * 0.015, yi, fmt_int(total), va="center", fontsize=ANNOT_FS)
    despine(ax1, "x")

    ax2.axis("off")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_title("Misaccepted Cases", fontsize=PANEL_TITLE_FS, fontweight="bold", pad=8)
    ax2.text(0.05, 0.82, "Strategy", fontsize=LEGEND_FS, fontweight="bold", color=MUTED)
    ax2.text(0.64, 0.82, "Harmful", fontsize=LEGEND_FS, fontweight="bold", color=RED, ha="center")
    ax2.text(0.87, 0.84, "No\nImprove", fontsize=LEGEND_FS, fontweight="bold", color=GRAY, ha="center", va="center", linespacing=0.95)
    summary_rows = [
        ("Direct\nWriteback", "direct writeback / accept all upstream candidates"),
        ("Without Risk\nFiltering", "multicam positive without risk-tail veto"),
        ("Conservative\nStrategy", "Stage 10.8 frozen policy full transfer"),
    ]
    by_method = ablation.set_index("method")
    for i, (label, method) in enumerate(summary_rows):
        row_y = 0.65 - i * 0.22
        row = by_method.loc[method]
        fc = BLUE_LIGHT if method == "Stage 10.8 frozen policy full transfer" else PANEL
        ec = BLUE if method == "Stage 10.8 frozen policy full transfer" else HAIRLINE
        ax2.add_patch(Rectangle((0.03, row_y - 0.075), 0.92, 0.15, fc=fc, ec=ec, lw=0.9))
        ax2.text(0.06, row_y, label, fontsize=ANNOT_FS, fontweight="bold", va="center")
        ax2.text(0.64, row_y, fmt_int(row["harmful"]), fontsize=9, fontweight="bold", color=RED, ha="center", va="center")
        ax2.text(0.87, row_y, fmt_int(row["no_risk_change"]), fontsize=9, fontweight="bold", color=GRAY, ha="center", va="center")
    save_pub(
        fig,
        "fig07_strategy_comparison.png",
        sources=[rel(STAGE10_17_ABLATION)],
        note="Accepted count plot plus compact harmful/no-improvement summary; no composition subplot.",
        manifest=manifest,
        preset="report_wide",
    )


def fig08_split_stability(manifest: list[dict[str, Any]], split: pd.DataFrame) -> None:
    names = [
        ("day", "Daytime"),
        ("night", "Night"),
        ("rain", "Rain/Wet Road"),
        ("normal", "Normal Weather"),
        ("scene_split_A", "Scene A"),
        ("scene_split_B", "Scene B"),
        ("scene_split_C", "Scene C"),
        ("scene_split_D", "Scene D"),
        ("high_candidate_magnitude", "Large Perturbation"),
        ("low_candidate_magnitude", "Small Perturbation"),
        ("target_rich", "Dense Targets"),
        ("target_sparse", "Sparse Targets"),
    ]
    order = {key: i for i, (key, _) in enumerate(names)}
    label_map = dict(names)
    df = split[split["split_name"].isin(order)].copy()
    df["order"] = df["split_name"].map(order)
    df["label"] = df["split_name"].map(label_map)
    df = df.sort_values("order")

    y = np.arange(len(df))
    fig, ax = plt.subplots()
    ax.hlines(y, 0, df["beneficial"], color=GRID, lw=1.6)
    ax.scatter(df["beneficial"], y, s=90, color=BLUE, zorder=4)
    ax.set_yticks(y, df["label"])
    ax.invert_yaxis()
    ax.set_xlabel("Accepted Beneficial Candidates", fontsize=AXIS_FS)
    ax.set_title("Stability Across Representative Splits", fontsize=TITLE_FS, fontweight="bold", pad=8)
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.set_xlim(0, float(df["beneficial"].max()) * 1.18)
    for yi, value in zip(y, df["beneficial"], strict=True):
        ax.text(value + 4, yi, str(int(value)), va="center", fontsize=ANNOT_FS)
    despine(ax, "x")
    save_pub(
        fig,
        "fig08_split_stability.png",
        sources=[rel(STAGE10_16_SPLIT)],
        note="Horizontal dot plot only.",
        manifest=manifest,
        preset="report_barh",
    )


def fig09_recovery_pool(manifest: list[dict[str, Any]], recovery: pd.DataFrame) -> None:
    counts = recovery["R0_label_for_audit"].value_counts().reindex(["beneficial", "harmful", "no_risk_change"]).fillna(0).astype(int)
    total = int(counts.sum())
    fig, ax = plt.subplots()
    left = 0
    small_label_offsets = {"beneficial": 0.0, "harmful": total * 0.22}
    for key in ["beneficial", "harmful", "no_risk_change"]:
        value = int(counts[key])
        ax.barh([0], [value], left=left, color=COLORS[key], height=0.50)
        label = f"{LABELS[key]}\n{value} / {fmt_pct(value / total)}"
        if value / total >= 0.18:
            ax.text(left + value / 2, 0, label, ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        else:
            center = left + value / 2
            ax.annotate(
                label,
                xy=(center, 0.28),
                xytext=(center + small_label_offsets[key], 0.66),
                ha="center",
                va="bottom",
                fontsize=BOX_FS_SMALL,
                color=COLORS[key],
                fontweight="bold",
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 1.0},
            )
        left += value
    ax.set_yticks([0], ["Recovery Set"])
    ax.set_xlabel("Number of Candidates", fontsize=AXIS_FS)
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.set_xlim(0, total * 1.12)
    ax.set_ylim(-0.55, 1.18)
    ax.set_title("Recovery Pool Composition", fontsize=TITLE_FS, fontweight="bold", pad=8)
    despine(ax, "x")
    save_pub(
        fig,
        "fig09_recovery_pool_composition.png",
        sources=[rel(STAGE10_13_RECOVERY)],
        note="Single stacked bar for deferred-pool recovery candidates.",
        manifest=manifest,
        preset="report_wide",
    )


def fig10_secondary_risk(manifest: list[dict[str, Any]], no_risk: pd.DataFrame, secondary: pd.DataFrame, front: pd.DataFrame) -> None:
    counts = no_risk["no_risk_decomposition"].value_counts()
    panel_a_labels = ["Secondary-risk\nNo Improvement", "Near-neutral"]
    panel_a_values = [int(counts.get("secondary_risk_no_risk", 0)), int(counts.get("true_neutral_no_risk", 0))]

    sec = secondary[secondary["evidence_family"].str.startswith("combined")].iloc[0]
    fr = front[front["evidence_family"].str.startswith("combined")].iloc[0]
    panel_b_labels = [
        "Explained\nSecondary",
        "Explained\nHarmful",
        "Protected\nSecondary",
        "Protected\nFront-view",
    ]
    panel_b_values = [
        int(sec["explained_secondary_risk_no_risk"]),
        int(fr["explained_harmful"]),
        int(sec["retained_beneficial"]),
        int(fr["retained_beneficial"]),
    ]

    fig = plt.figure()
    gs = fig.add_gridspec(1, 2, left=0.16, right=0.96, bottom=0.22, top=0.80, wspace=0.52, width_ratios=[0.90, 1.10])
    fig.suptitle("Secondary Risk Decomposition", fontsize=TITLE_FS, fontweight="bold", y=0.94)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    y_a = np.arange(len(panel_a_labels))
    ax1.barh(y_a, panel_a_values, color=[GRAY, GRAY_LIGHT], edgecolor=[GRAY, GRAY], height=0.48)
    ax1.set_yticks(y_a, panel_a_labels)
    ax1.invert_yaxis()
    ax1.set_title("No-improvement Decomposition", fontsize=PANEL_TITLE_FS, fontweight="bold", pad=6)
    ax1.set_xlabel("Candidates", fontsize=AXIS_FS)
    ax1.set_xlim(0, max(panel_a_values) * 1.24)
    for yi, value in zip(y_a, panel_a_values, strict=True):
        ax1.text(value + max(panel_a_values) * 0.035, yi, str(value), va="center", fontsize=ANNOT_FS, fontweight="bold")
    ax1.tick_params(axis="both", labelsize=TICK_FS)
    despine(ax1, "x")

    y_b = np.arange(len(panel_b_labels))
    ax2.barh(y_b, panel_b_values, color=[GRAY, RED, BLUE, BLUE], height=0.48)
    ax2.set_yticks(y_b, panel_b_labels)
    ax2.invert_yaxis()
    ax2.set_title("Evidence Audit", fontsize=PANEL_TITLE_FS, fontweight="bold", pad=6)
    ax2.set_xlabel("Candidates", fontsize=AXIS_FS)
    ax2.set_xlim(0, max(panel_b_values) * 1.24)
    for yi, value in zip(y_b, panel_b_values, strict=True):
        ax2.text(value + max(panel_b_values) * 0.035, yi, str(value), va="center", fontsize=ANNOT_FS, fontweight="bold")
    ax2.tick_params(axis="both", labelsize=TICK_FS)
    despine(ax2, "x")
    save_pub(
        fig,
        "fig10_secondary_risk_decomposition.png",
        sources=[rel(STAGE10_14_NO_RISK), rel(STAGE10_15A_SECONDARY), rel(STAGE10_15A_FRONT)],
        note="Two-panel decomposition with audit-only boundary.",
        manifest=manifest,
        preset="report_chart",
    )


def make_contact_sheet(manifest: list[dict[str, Any]], font_info: dict[str, str]) -> None:
    images: list[tuple[Image.Image, str]] = []
    for item in manifest:
        path = ROOT / item["figure"]
        image = Image.open(path).convert("RGB")
        image.thumbnail((520, 292), Image.Resampling.LANCZOS)
        images.append((image.copy(), path.name))

    cols = 2
    cell_w, cell_h = 590, 365
    rows = math.ceil(len(images) / cols)
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype(font_info["latin_path"], 18)
    except OSError:
        font = ImageFont.load_default()
    for idx, (thumb, label) in enumerate(images):
        r, c = divmod(idx, cols)
        x = c * cell_w + (cell_w - thumb.width) // 2
        y = r * cell_h + 18
        sheet.paste(thumb, (x, y))
        draw.text((c * cell_w + 24, r * cell_h + 322), label, fill=(80, 88, 98), font=font)
    sheet.save(CONTACT_SHEET)


def write_qa(manifest: list[dict[str, Any]], font_info: dict[str, str]) -> None:
    QA_REPORT.write_text(
        json.dumps(
            {
                "backend": "Python/matplotlib only",
                "font_family": {
                    "Chinese": font_info["cjk"],
                    "English": font_info["latin"],
                },
                "font_policy": "English text uses Arial first; Chinese glyphs fall back to STZhongsong.",
                "editable_text_exports": "svg.fonttype=none; pdf.fonttype=42",
                "formats_per_figure": ["png", "svg", "pdf", "tiff"],
                "figure_count": len(manifest),
                "layout_policy": "Mixed presets: flow diagrams use flow size; report charts use report_chart/report_barh/report_wide/report_tall.",
                "legend_policy": "Bar, scatter, and region figures avoid axis-internal legends; legends use figure-level whitespace or direct segment labels.",
                "figure_efficiency_policy": "Redundant composition panels are replaced by compact direct summaries when the main claim is about clean acceptance versus misaccepted cases.",
                "concept_figure_policy": "Problem, method, and decision figures use dedicated flow presets, card/container helpers, and tight crop.",
                "dpi": 300,
                "export_policy": "Concept figures fig01/fig04/fig06 use bbox_inches=tight with small padding; statistical figures keep bbox_inches=None for stable chart proportions.",
                "overlap_check": "warn_overlapping_text runs before each export and reports visible axis-text collisions.",
                "data_loading": "Python streaming parser for the large policy table; no jq dependency.",
                "core_conclusion": "The current evidence supports a high-precision safe writeback subset, not high-recall automatic online update.",
                "report_figure_set": [
                    "problem definition",
                    "candidate pool composition",
                    "direct writeback vs conservative strategy",
                    "method overview",
                    "evidence profile contrast",
                    "decision regions",
                    "strategy comparison",
                    "split stability",
                    "recovery pool composition",
                    "secondary risk decomposition",
                ],
                "ppt_core_subset": ["fig01", "fig02", "fig04", "fig03_or_fig07", "fig06", "fig09"],
                "review_risks": [
                    "332/0/0 is a low-recall high-precision result.",
                    "Night split has only 2 accepted samples.",
                    "Stage 10.15A evidence is audit-only and does not train a recovery scorer.",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    font_info = setup_style()
    clean_output_dir()
    manifest: list[dict[str, Any]] = []

    stage10_12 = read_json(STAGE10_12_REPORT)
    stage12_1 = read_json(STAGE12_1_CURVES_JSON)
    stage12_6 = read_json(STAGE12_6_REPORT)
    ablation = pd.read_csv(STAGE10_17_ABLATION)
    split = pd.read_csv(STAGE10_16_SPLIT)
    recovery = pd.read_csv(STAGE10_13_RECOVERY)
    harmful = pd.read_csv(STAGE10_14_HARMFUL)
    no_risk = pd.read_csv(STAGE10_14_NO_RISK)
    secondary = pd.read_csv(STAGE10_15A_SECONDARY)
    front = pd.read_csv(STAGE10_15A_FRONT)
    accept_examples = load_accept_examples()

    fig01_problem_definition(manifest, stage12_6)
    fig02_candidate_pool(manifest, stage12_1)
    fig03_direct_vs_conservative(manifest, ablation)
    fig04_method_overview(manifest)
    fig05_evidence_profiles(manifest, accept_examples, recovery, harmful, no_risk)
    fig06_decision_regions(manifest, stage10_12)
    fig07_strategy_comparison(manifest, ablation)
    fig08_split_stability(manifest, split)
    fig09_recovery_pool(manifest, recovery)
    fig10_secondary_risk(manifest, no_risk, secondary, front)

    make_contact_sheet(manifest, font_info)
    write_qa(manifest, font_info)
    MANIFEST.write_text(
        json.dumps(
            {
                "schema_version": "calibguard.advisor_topic_report_figures.v9",
                "ready": True,
                "figure_count": len(manifest),
                "backend": "python_matplotlib",
                "contact_sheet": rel(CONTACT_SHEET),
                "qa_report": rel(QA_REPORT),
                "claim_boundary": "Redrawn from frozen Stage 10/12 artifacts. Accepted set remains 332/0/0; no policy, threshold, or scorer change is introduced.",
                "figures": manifest,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"ready": True, "figures": len(manifest), "manifest": rel(MANIFEST)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
