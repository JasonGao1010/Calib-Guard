#!/usr/bin/env python3
"""Build stage-labeled real-scene visual examples for the README flow."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_target_semantic_temporal_evidence as temporal  # noqa: E402
import visualize_target_semantic_temporal_examples as semantic_viz  # noqa: E402
from calibguard.io import write_json  # noqa: E402


DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "visualizations" / "readme_stage_real_scene_examples"
DEFAULT_TARGET_EVIDENCE = ROOT / "outputs" / "target_semantic_temporal_evidence_smoke.jsonl"
DEFAULT_ORDINARY_EVIDENCE = ROOT / "outputs" / "target_semantic_temporal_evidence_ordinary_2048.jsonl"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"

CANVAS_BG = (255, 255, 255)
PANEL_BG = (248, 248, 246)
TEXT = (31, 35, 40)
MUTED = (82, 88, 96)
CYAN = (0, 178, 214, 155)
AMBER = (255, 174, 66, 165)
GREEN = (39, 154, 91)
RED = (205, 76, 76)
GRAY = (105, 115, 124)
PURPLE = (127, 87, 178)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-evidence", type=Path, default=DEFAULT_TARGET_EVIDENCE)
    parser.add_argument("--ordinary-evidence", type=Path, default=DEFAULT_ORDINARY_EVIDENCE)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--dataroot", type=Path, default=NUSCENES_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--semantic-model", default=temporal.DEFAULT_SEMANTIC_MODEL)
    parser.add_argument("--semantic-model-dir", type=Path, default=temporal.DEFAULT_SEMANTIC_MODEL_DIR)
    parser.add_argument("--semantic-cache-dir", type=Path, default=temporal.DEFAULT_SEMANTIC_CACHE_DIR)
    parser.add_argument("--semantic-device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--semantic-local-files-only", action="store_true", default=True)
    parser.add_argument("--semantic-min-confidence", type=float, default=0.35)
    parser.add_argument("--semantic-component-min-area-ratio", type=float, default=0.0003)
    parser.add_argument("--semantic-component-max-area-ratio", type=float, default=0.20)
    parser.add_argument("--semantic-component-max-regions", type=int, default=64)
    parser.add_argument("--max-projection-points", type=int, default=1300)
    return parser.parse_args()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc


def load_rows(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def load_labels(path: Path) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(path):
        labels[str(row["candidate_id"])] = row
    return labels


def load_candidate_map(path: Path, needed: set[str]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    if not needed:
        return found
    for row in iter_jsonl(path):
        candidate_id = str(row.get("candidate_id", ""))
        if candidate_id in needed:
            found[candidate_id] = row
            if len(found) == len(needed):
                break
    missing = sorted(needed - set(found))
    if missing:
        raise RuntimeError(f"missing candidate rows: {missing[:8]}")
    return found


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    paths = (
        ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"] if bold else []
    ) + [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in paths:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def wrap_text(text: str, max_chars: int) -> str:
    lines: list[str] = []
    current = ""
    for part in text.split():
        maybe = f"{current} {part}".strip()
        if len(maybe) <= max_chars:
            current = maybe
        else:
            if current:
                lines.append(current)
            current = part
    if current:
        lines.append(current)
    return "\n".join(lines)


def resize(image: Image.Image, width: int) -> Image.Image:
    height = round(image.height * width / image.width)
    return image.resize((width, height), Image.Resampling.LANCZOS)


def panel(image: Image.Image, title: str, lines: list[str], width: int = 520, footer: int = 100) -> Image.Image:
    image = resize(image.convert("RGB"), width)
    title_h = 48
    canvas = Image.new("RGB", (width, title_h + image.height + footer), PANEL_BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 11), title, fill=TEXT, font=font(18, bold=True))
    canvas.paste(image, (0, title_h))
    y = title_h + image.height + 10
    for line in lines:
        draw.multiline_text((12, y), wrap_text(line, 46), fill=MUTED, font=font(13), spacing=3)
        y += 18 * (wrap_text(line, 46).count("\n") + 1)
        if y > canvas.height - 16:
            break
    return canvas


def compose_row(panels: list[Image.Image], title: str, subtitle: str, output: Path) -> Path:
    gutter = 12
    header_h = 72
    width = sum(item.width for item in panels) + gutter * (len(panels) - 1)
    height = header_h + max(item.height for item in panels)
    canvas = Image.new("RGB", (width, height), CANVAS_BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 12), title, fill=TEXT, font=font(23, bold=True))
    draw.text((14, 43), subtitle, fill=MUTED, font=font(14))
    x = 0
    for item in panels:
        canvas.paste(item, (x, header_h))
        x += item.width + gutter
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    return output


def compose_grid(panels: list[Image.Image], title: str, subtitle: str, output: Path, columns: int = 3) -> Path:
    gutter = 12
    header_h = 76
    rows = [panels[index:index + columns] for index in range(0, len(panels), columns)]
    row_widths = [sum(item.width for item in row) + gutter * (len(row) - 1) for row in rows]
    row_heights = [max(item.height for item in row) for row in rows]
    width = max(row_widths)
    height = header_h + sum(row_heights) + gutter * (len(rows) - 1)
    canvas = Image.new("RGB", (width, height), CANVAS_BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 12), title, fill=TEXT, font=font(23, bold=True))
    draw.text((14, 45), subtitle, fill=MUTED, font=font(14))
    y = header_h
    for row, row_h in zip(rows, row_heights, strict=True):
        x = 0
        for item in row:
            canvas.paste(item, (x, y))
            x += item.width + gutter
        y += row_h + gutter
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    return output


def load_image_from_candidate(candidate: dict[str, Any]) -> Image.Image:
    image_path = NUSCENES_ROOT / candidate["sample"]["cam_front_path"]
    return Image.open(image_path).convert("RGB")


def candidate_image_path(candidate: dict[str, Any]) -> Path:
    return NUSCENES_ROOT / candidate["sample"]["cam_front_path"]


def load_camera_intrinsics(dataroot: Path) -> dict[str, np.ndarray]:
    trainval = dataroot / "v1.0-trainval"
    calibrated = {str(row["token"]): row for row in json.loads((trainval / "calibrated_sensor.json").read_text(encoding="utf-8"))}
    sample_data = json.loads((trainval / "sample_data.json").read_text(encoding="utf-8"))
    intrinsics: dict[str, np.ndarray] = {}
    for row in sample_data:
        calib = calibrated.get(str(row.get("calibrated_sensor_token") or ""), {})
        if calib.get("camera_intrinsic"):
            intrinsics[str(row["token"])] = np.asarray(calib["camera_intrinsic"], dtype=np.float64)
    return intrinsics


def sample_pixels(pixels: np.ndarray, max_points: int) -> np.ndarray:
    if max_points <= 0 or len(pixels) <= max_points:
        return pixels
    indices = np.linspace(0, len(pixels) - 1, max_points, dtype=int)
    return pixels[indices]


def draw_points(
    draw: ImageDraw.ImageDraw,
    pixels: np.ndarray,
    color: tuple[int, int, int, int],
    radius: int,
) -> None:
    for x, y in pixels:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)


def projection_image(
    candidate: dict[str, Any],
    mode: str,
    max_points: int,
) -> Image.Image:
    image = load_image_from_candidate(candidate).convert("RGBA")
    sample = candidate["sample"]
    points = temporal.load_points(NUSCENES_ROOT / sample["lidar_top_path"], max_points=0)
    intrinsic = load_camera_intrinsics(NUSCENES_ROOT)[str(sample["cam_front_token"])]
    shape = (image.height, image.width)
    current = temporal.matrix(candidate["current_extrinsic"])
    candidate_ext = temporal.matrix(candidate["candidate_extrinsic"])
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    if mode in {"current", "both"}:
        _, pixels, _ = temporal.project(points, current, intrinsic, shape)
        draw_points(draw, sample_pixels(pixels, max_points), CYAN, radius=2)
    if mode in {"candidate", "both"}:
        _, pixels, _ = temporal.project(points, candidate_ext, intrinsic, shape)
        draw_points(draw, sample_pixels(pixels, max_points), AMBER, radius=2)
    if mode == "both":
        draw.rectangle((18, 18, 390, 68), fill=(0, 0, 0, 145))
        draw.ellipse((34, 31, 46, 43), fill=CYAN)
        draw.text((54, 25), "current T0", fill=(255, 255, 255, 235), font=font(17))
        draw.ellipse((202, 31, 214, 43), fill=AMBER)
        draw.text((222, 25), "candidate Tc", fill=(255, 255, 255, 235), font=font(17))
    return Image.alpha_composite(image, overlay).convert("RGB")


def semantic_args(args: argparse.Namespace) -> argparse.Namespace:
    return SimpleNamespace(
        semantic_model=args.semantic_model,
        semantic_model_dir=args.semantic_model_dir,
        semantic_cache_dir=args.semantic_cache_dir,
        semantic_device=args.semantic_device,
        semantic_local_files_only=args.semantic_local_files_only,
        semantic_min_confidence=args.semantic_min_confidence,
    )


def semantic_panels(row: dict[str, Any], args: argparse.Namespace) -> tuple[Image.Image, Image.Image]:
    _, sensors_by_sample, _ = temporal.load_metadata(args.dataroot)
    sensor = sensors_by_sample[str(row["sample_token"])]["CAM_FRONT"]
    state = {"segmenter": None}
    class_map, confidence_map, _ = semantic_viz.load_semantic(sensor.image_path, semantic_args(args), state)
    id_to_name = semantic_viz.load_id_to_name(args.semantic_model_dir)
    original = Image.open(sensor.image_path).convert("RGB")
    semantic = semantic_viz.blend(original, semantic_viz.class_color_map(class_map, id_to_name), 0.46)
    groups = semantic_viz.blend(
        original,
        semantic_viz.group_color_map(class_map, id_to_name, confidence_map, args.semantic_min_confidence),
        0.48,
    )
    return semantic, groups


def find_row(rows: list[dict[str, Any]], decision: str) -> dict[str, Any] | None:
    for row in rows:
        if row.get("decision") == decision:
            return row
    return None


def row_score(row: dict[str, Any]) -> float:
    regions = semantic_viz.center_semantic_tokens(row)
    if not regions:
        return -1
    return sum(float(item.get("target_relevance", 0.0)) for item in regions[:8]) + len(regions) * 0.1


def pick_rich_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return max(rows, key=row_score)


def pick_high_hazard_row(rows: list[dict[str, Any]], used_ids: set[str] | None = None) -> dict[str, Any]:
    used_ids = used_ids or set()
    available = [row for row in rows if str(row.get("candidate_id", "")) not in used_ids] or rows
    return max(
        available,
        key=lambda row: float(row.get("hazard_score", 0.0))
        + 0.45 * float(row.get("uncertainty_score", 0.0))
        - 0.20 * float(row.get("gain_score", 0.0)),
    )


def decision_examples(rows: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    examples: list[tuple[str, dict[str, Any]]] = []
    used: set[str] = set()
    for decision in ("accept", "defer", "reject"):
        row = find_row(rows, decision)
        if row is not None:
            examples.append((decision, row))
            used.add(str(row.get("candidate_id", "")))
    if not any(label == "reject" for label, _ in examples):
        row = pick_high_hazard_row(rows, used)
        examples.append(("high-hazard defer", row))
    return examples[:3]


def pick_effect_cases(labels: dict[str, dict[str, Any]], candidates_path: Path) -> dict[str, dict[str, Any]]:
    wanted = {"harmful", "beneficial", "no_risk_change"}
    picked: dict[str, str] = {}
    candidate_ids = {str(row["candidate_id"]) for row in iter_jsonl(candidates_path)}
    for candidate_id, row in labels.items():
        label = str(row.get("semantic_effect_label", ""))
        if label in wanted and label not in picked and candidate_id in candidate_ids:
            picked[label] = candidate_id
        if set(picked) == wanted:
            break
    return {label: labels[candidate_id] for label, candidate_id in picked.items()}


def summarize_effect(label_row: dict[str, Any]) -> list[str]:
    r0 = label_row.get("risk_optimal_labels", {}).get("R0_nuscenes_match_uniform", {})
    delta = r0.get("risk_delta")
    delta_text = f"R0 delta {float(delta):+.6f}" if delta is not None else "R0 delta missing"
    return [
        f"evaluation-only label: {label_row.get('semantic_effect_label')}",
        f"writeback risk delta: {delta_text}",
        "只用于评估，不进入写回前证据。",
    ]


def effect_delta_text(label_row: dict[str, Any]) -> str:
    r0 = label_row.get("risk_optimal_labels", {}).get("R0_nuscenes_match_uniform", {})
    delta = r0.get("risk_delta")
    raw_delta = r0.get("raw_risk_delta")
    if delta is None:
        return "R0 delta missing"
    return f"R0 ΔR {float(delta):+.6f}  raw {float(raw_delta):+.1f}" if raw_delta is not None else f"R0 ΔR {float(delta):+.6f}"


def draw_effect_case_image(candidate: dict[str, Any], label_row: dict[str, Any], color: tuple[int, int, int]) -> Image.Image:
    image = load_image_from_candidate(candidate).convert("RGBA")
    draw = ImageDraw.Draw(image, "RGBA")
    label = str(label_row.get("semantic_effect_label", "unknown"))
    label_cn = {
        "harmful": "有害：写回后下游结果变差",
        "beneficial": "有益：写回后下游结果变好",
        "no_risk_change": "无风险变化：R0 下写回与保持当前相同",
    }.get(label, label)
    draw.rectangle((0, 0, image.width, 104), fill=color + (226,))
    draw.text((20, 18), label_cn, fill=(255, 255, 255, 255), font=font(32, bold=True))
    draw.text((20, 61), "这是写回后的评估结论，不是 CalibGuard 的输入。", fill=(255, 255, 255, 238), font=font(18))
    band_h = 110
    draw.rectangle((0, image.height - band_h, image.width, image.height), fill=(0, 0, 0, 168))
    draw.text((20, image.height - 92), f"effect delta: {effect_delta_text(label_row)}", fill=(255, 255, 255, 245), font=font(27, bold=True))
    draw.text((20, image.height - 49), "原图肉眼通常看不出标签；差别来自写回 Tc 后的下游评估。", fill=(255, 255, 255, 232), font=font(18))
    return image.convert("RGB")


def draw_decision_image(candidate: dict[str, Any], row: dict[str, Any]) -> Image.Image:
    image = load_image_from_candidate(candidate).convert("RGBA")
    draw = ImageDraw.Draw(image, "RGBA")
    decision = str(row.get("decision", "unknown"))
    color = {"accept": GREEN, "reject": RED, "defer": PURPLE}.get(decision, GRAY)
    draw.rectangle((0, 0, image.width, 92), fill=color + (218,))
    title = f"{decision.upper()}  gain {float(row['gain_score']):.2f}  hazard {float(row['hazard_score']):.2f}  uncertainty {float(row['uncertainty_score']):.2f}"
    draw.text((20, 18), title, fill=(255, 255, 255, 255), font=font(30, bold=True))
    draw.text((20, 58), str(row.get("decision_reason", ""))[:96], fill=(255, 255, 255, 238), font=font(17))
    return image.convert("RGB")


def stage_01(args: argparse.Namespace, row: dict[str, Any], candidate: dict[str, Any]) -> Path:
    image = load_image_from_candidate(candidate)
    panel_a = panel(image, "真实前视图", ["阶段1：固定真实 nuScenes 场景。", f"sample token: {row['sample_token'][:12]}..."])
    proj = projection_image(candidate, "current", args.max_projection_points)
    panel_b = panel(proj, "LiDAR 投影", ["同一帧同时有图像和 LiDAR。", "这是后面所有写回前证据的基础。"])
    output = args.output_dir / "stage_01_real_nuscenes_sample.png"
    return compose_row([panel_a, panel_b], "阶段 1：真实数据和样本范围", "用真实 nuScenes 图像说明研究不是玩具样本。", output)


def stage_02(args: argparse.Namespace, candidate: dict[str, Any]) -> Path:
    panels = [
        panel(load_image_from_candidate(candidate), "原始场景", ["阶段2：上游方法给出候选外参。"], footer=86),
        panel(projection_image(candidate, "current", args.max_projection_points), "当前外参 T0", ["青色点是当前外参投影。"], footer=86),
        panel(projection_image(candidate, "candidate", args.max_projection_points), "候选外参 Tc", ["橙色点是候选外参投影。"], footer=86),
        panel(projection_image(candidate, "both", args.max_projection_points), "T0 / Tc 对比", ["CalibGuard 要判断 Tc 值不值得写回。"], footer=86),
    ]
    output = args.output_dir / "stage_02_candidate_extrinsic_projection.png"
    return compose_row(panels, "阶段 2：候选外参来源", "同一个真实场景下，当前外参和候选外参会造成不同投影。", output)


def stage_03_04_05(args: argparse.Namespace, labels: dict[str, dict[str, Any]], candidates: dict[str, dict[str, Any]]) -> Path:
    panels = []
    label_colors = {"beneficial": GREEN, "harmful": RED, "no_risk_change": GRAY}
    for label in ("harmful", "beneficial", "no_risk_change"):
        label_row = next(row for row in labels.values() if row.get("semantic_effect_label") == label and row["candidate_id"] in candidates)
        color = label_colors[label]
        image = draw_effect_case_image(candidates[label_row["candidate_id"]], label_row, color)
        panels.append(panel(image, label, summarize_effect(label_row), footer=118))
    output = args.output_dir / "stage_03_04_05_downstream_writeback_effect_cases.png"
    return compose_row(
        panels,
        "阶段 3-5：下游评估、直接写回风险、语义效果标签",
        "这些标签来自写回后的下游评估，只能用来评价 CalibGuard，不允许进入方法输入。",
        output,
    )


def stage_06(args: argparse.Namespace, row: dict[str, Any], candidate: dict[str, Any]) -> Path:
    semantic, groups = semantic_panels(row, args)
    panels = [
        panel(load_image_from_candidate(candidate), "原始图像", ["写回前可见。"], footer=76),
        panel(projection_image(candidate, "both", args.max_projection_points), "LiDAR 几何", ["写回前可见：T0 / Tc 投影差异。"], footer=76),
        panel(semantic, "语义类别", ["写回前可见：冻结语义分割。"], footer=76),
        panel(groups, "语义分组", ["写回前可见：目标、附近几何、背景、不确定区域。"], footer=76),
    ]
    output = args.output_dir / "stage_06_prewriteback_input_boundary.png"
    return compose_row(panels, "阶段 6：写回前输入边界", "这张图只展示可见输入。当前默认证据来自语义分割、LiDAR 投影和时间窗。", output)


def stage_07(args: argparse.Namespace, row: dict[str, Any], candidate: dict[str, Any]) -> Path:
    semantic, groups = semantic_panels(row, args)
    panels = [
        panel(load_image_from_candidate(candidate), "单帧原图", ["阶段7：先看单帧会很容易误判。"], footer=86),
        panel(groups, "单帧语义分组", ["只看一帧语义仍然不够稳定。"], footer=86),
        panel(projection_image(candidate, "both", args.max_projection_points), "单帧投影差异", ["一帧里看起来对，不代表连续帧都稳定。"], footer=86),
    ]
    output = args.output_dir / "stage_07_single_frame_evidence_limit.png"
    return compose_row(panels, "阶段 7：单帧证据限制", "当前仍要靠连续帧判断语义和投影证据是否稳定。", output)


def stage_08(args: argparse.Namespace, row: dict[str, Any]) -> Path:
    samples, sensors_by_sample, _ = temporal.load_metadata(args.dataroot)
    frames = temporal.trace_window(str(row["sample_token"]), samples, sensors_by_sample, radius=1)
    if not frames:
        raise RuntimeError("selected row has no temporal window")
    panels = []
    for frame in frames:
        image = Image.open(frame.image_path).convert("RGB")
        panels.append(panel(image, f"frame {frame.relative_index:+d}", [
            f"sample: {frame.sample_token[:12]}...",
            "同一 scene 内相邻 keyframe。",
        ], footer=78))
    output = args.output_dir / "stage_08_temporal_window_real_frames.png"
    return compose_row(panels, "阶段 8：连续帧窗口可用", "同一个候选外参可以在前一帧、当前帧、后一帧中检查是否稳定。", output)


def stage_09(args: argparse.Namespace, row: dict[str, Any]) -> Path:
    _, sensors_by_sample, _ = temporal.load_metadata(args.dataroot)
    sensor = sensors_by_sample[str(row["sample_token"])]["CAM_FRONT"]
    state = {"segmenter": None}
    class_map, confidence_map, _ = semantic_viz.load_semantic(sensor.image_path, semantic_args(args), state)
    id_to_name = semantic_viz.load_id_to_name(args.semantic_model_dir)
    figure, _ = semantic_viz.sample_figure(
        row,
        sensor.image_path,
        class_map,
        confidence_map,
        id_to_name,
        SimpleNamespace(top_regions=8, semantic_min_confidence=args.semantic_min_confidence),
    )
    top_band = 54
    canvas = Image.new("RGB", (figure.width, figure.height + top_band), CANVAS_BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 9), "阶段 9：语义分割证据展示", fill=TEXT, font=font(24, bold=True))
    draw.text((385, 15), "像素类别、语义分组、置信度和目标连通区域都在同一张真实场景图里。", fill=MUTED, font=font(15))
    canvas.paste(figure, (0, top_band))
    output = args.output_dir / "stage_09_target_semantic_temporal_evidence.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    return output


def stage_10(args: argparse.Namespace, rows: list[dict[str, Any]], candidates: dict[str, dict[str, Any]]) -> Path:
    panels = []
    for label, row in decision_examples(rows):
        image = draw_decision_image(candidates[row["candidate_id"]], row)
        panels.append(panel(image, label, [
            f"candidate: {row['candidate_id'].split('_')[-1]}",
            "决策只来自写回前证据分数。",
        ], footer=86))
    output = args.output_dir / "stage_10_accept_defer_reject_examples.png"
    return compose_row(panels, "阶段 10：系统动作例子", "当前语义主链主要给 accept / defer；没有 reject 时用最高风险 defer 代替展示。", output)


def stage_11_12(args: argparse.Namespace, target_rows: list[dict[str, Any]], ordinary_rows: list[dict[str, Any]], labels: dict[str, dict[str, Any]], candidates: dict[str, dict[str, Any]]) -> Path:
    selected = []
    for row in (find_row(target_rows, "accept"), find_row(target_rows, "reject"), find_row(ordinary_rows, "defer")):
        if row is not None:
            selected.append(row)
    if not any(row.get("decision") == "reject" for row in selected):
        selected.append(pick_high_hazard_row(target_rows, {str(row.get("candidate_id", "")) for row in selected}))
    selected = selected[:3]
    panels = []
    for row in selected:
        label = labels.get(row["candidate_id"], {}).get("semantic_effect_label", "unknown")
        image = draw_decision_image(candidates[row["candidate_id"]], row).convert("RGBA")
        draw = ImageDraw.Draw(image, "RGBA")
        draw.rectangle((0, image.height - 70, image.width, image.height), fill=(0, 0, 0, 150))
        draw.text((18, image.height - 52), f"evaluation-only effect label: {label}", fill=(255, 255, 255, 238), font=font(21, bold=True))
        panels.append(panel(image.convert("RGB"), f"{row['decision']} / {label}", [
            "阶段11-12：用 evaluation label 检验风控结果。",
            "ordinary 2,048 已完成，但当前只能算弱安全门证据。",
        ], footer=104))
    output = args.output_dir / "stage_11_12_evaluation_and_scaling_cases.png"
    return compose_row(panels, "阶段 11-12：风控评估和放大验证", "真实场景例子可以看决策与事后标签；ordinary 2,048 支持弱信号判断。", output)


def write_stage_index(output_dir: Path, coverage: list[dict[str, Any]]) -> Path:
    path = output_dir / "stage_visualization_index.md"
    lines = [
        "# README 阶段真实场景可视化索引",
        "",
        "这些图只用于解释 README 中各阶段的真实场景含义。除明确写成 evaluation-only 的地方外，图中不使用写回后的下游检测结果或 effect label。",
        "",
        "| README 阶段 | 是否有真实场景图 | 图像 | 说明 |",
        "| --- | --- | --- | --- |",
    ]
    for item in coverage:
        image = item.get("image") or ""
        image_text = f"`{image}`" if image else "-"
        lines.append(f"| {item['stage']} | {item['status']} | {image_text} | {item['note']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def build_contact_sheet(output_dir: Path, image_paths: list[Path]) -> Path:
    thumbs = []
    for path in image_paths:
        image = Image.open(path).convert("RGB")
        thumbs.append(panel(image, path.stem, [rel(path)], width=430, footer=64))
    output = output_dir / "readme_stage_real_scene_contact_sheet.png"
    return compose_grid(
        thumbs,
        "README 阶段真实场景总览",
        "每张图都标了阶段号；详细说明见 stage_visualization_index.md。",
        output,
        columns=2,
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    target_rows = load_rows(args.target_evidence)
    ordinary_rows = load_rows(args.ordinary_evidence)
    labels = load_labels(args.labels)
    rich_row = pick_rich_row(target_rows)
    base_row = target_rows[0]
    decision_rows = [row for _, row in decision_examples(target_rows)]
    eval_rows = []
    for row in (find_row(target_rows, "accept"), find_row(target_rows, "reject"), find_row(ordinary_rows, "defer")):
        if row is not None:
            eval_rows.append(row)
    if not any(row.get("decision") == "reject" for row in eval_rows):
        eval_rows.append(pick_high_hazard_row(target_rows, {str(row.get("candidate_id", "")) for row in eval_rows}))
    effect_cases = pick_effect_cases(labels, args.candidates)

    needed = {
        base_row["candidate_id"],
        rich_row["candidate_id"],
        *[row["candidate_id"] for row in decision_rows],
        *[row["candidate_id"] for row in eval_rows],
        *[row["candidate_id"] for row in effect_cases.values()],
    }
    candidates = load_candidate_map(args.candidates, needed)

    image_paths = [
        stage_01(args, base_row, candidates[base_row["candidate_id"]]),
        stage_02(args, candidates[base_row["candidate_id"]]),
        stage_03_04_05(args, effect_cases, candidates),
        stage_06(args, rich_row, candidates[rich_row["candidate_id"]]),
        stage_07(args, rich_row, candidates[rich_row["candidate_id"]]),
        stage_08(args, base_row),
        stage_09(args, rich_row),
        stage_10(args, target_rows, candidates),
        stage_11_12(args, target_rows, ordinary_rows, labels, candidates),
    ]

    by_stage = {
        "阶段 1": image_paths[0],
        "阶段 2": image_paths[1],
        "阶段 3": image_paths[2],
        "阶段 4": image_paths[2],
        "阶段 5": image_paths[2],
        "阶段 6": image_paths[3],
        "阶段 7": image_paths[4],
        "阶段 8": image_paths[5],
        "阶段 9": image_paths[6],
        "阶段 10": image_paths[7],
        "阶段 11": image_paths[8],
        "阶段 12": image_paths[8],
    }
    coverage = [
        {"stage": "阶段 0", "status": "不单独出图", "image": "", "note": "系统位置是概念定义，用阶段10的真实决策图辅助理解。"},
        *[
            {
                "stage": stage,
                "status": "已覆盖",
                "image": rel(path),
                "note": {
                    "阶段 1": "真实 nuScenes 图像和 LiDAR 投影。",
                    "阶段 2": "同一场景下 T0 与 Tc 的投影差异。",
                    "阶段 3": "下游评估只作为事后测量，不进入输入。",
                    "阶段 4": "直接写回风险用真实候选场景解释。",
                    "阶段 5": "effect label 是 evaluation-only 标签。",
                    "阶段 6": "写回前可见输入边界。",
                    "阶段 7": "单帧证据的短板。",
                    "阶段 8": "前后关键帧时间窗口。",
                    "阶段 9": "目标语义、语义连通区域和时序证据入口。",
                    "阶段 10": "系统动作例子；没有 reject 时展示最高风险 defer。",
                    "阶段 11": "决策与事后标签的评估关系。",
                    "阶段 12": "ordinary 2,048 已完成，当前是弱安全门证据。",
                }[stage],
            }
            for stage, path in by_stage.items()
        ],
        {"stage": "阶段 13", "status": "不单独出图", "image": "", "note": "论文叙事阶段整理前面所有图和证据边界，不对应新的单独真实场景。"},
    ]
    index_path = write_stage_index(args.output_dir, coverage)
    contact_path = build_contact_sheet(args.output_dir, image_paths)
    semantic_detail_contact = args.output_dir / "stage_09_semantic_detail_examples" / "semantic_examples_contact_sheet.png"
    semantic_detail_report = args.output_dir / "stage_09_semantic_detail_examples" / "visualization_report.json"

    report = {
        "schema_version": "calibguard.readme_stage_real_scene_visualization.v1",
        "ready": True,
        "purpose": "stage-labeled real-scene visual examples aligned with README stages",
        "claim_boundary": "visual explanation only; evaluation labels are shown only in stage 3-5 and 11-12 as evaluation-only consequences",
        "output_dir": rel(args.output_dir),
        "contact_sheet": rel(contact_path),
        "stage_index": rel(index_path),
        "semantic_detail_contact_sheet": rel(semantic_detail_contact) if semantic_detail_contact.exists() else None,
        "semantic_detail_report": rel(semantic_detail_report) if semantic_detail_report.exists() else None,
        "coverage": coverage,
        "source_inputs": {
            "target_evidence": rel(args.target_evidence),
            "ordinary_evidence": rel(args.ordinary_evidence),
            "labels": rel(args.labels),
            "candidates": str(args.candidates),
            "semantic_model_dir": str(args.semantic_model_dir),
        },
        "regeneration_command": "python scripts/visualize_readme_stage_real_scene_examples.py",
    }
    report_path = args.output_dir / "visualization_report.json"
    write_json(report_path, report)
    print(json.dumps({
        "ready": True,
        "output_dir": rel(args.output_dir),
        "contact_sheet": rel(contact_path),
        "report": rel(report_path),
        "stage_images": len(image_paths),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
