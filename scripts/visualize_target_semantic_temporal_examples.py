#!/usr/bin/env python3
"""Visualize target-semantic temporal evidence on real nuScenes images."""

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
from calibguard.io import write_json  # noqa: E402


DEFAULT_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_smoke.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "visualizations" / "readme_stage_real_scene_examples" / "stage_09_semantic_detail_examples"

PANEL_WIDTH = 520
TITLE_BAND = 44
FOOTER_BAND = 112
GUTTER = 10

CLASS_COLORS = {
    "road": (128, 64, 128),
    "sidewalk": (244, 35, 232),
    "building": (70, 70, 70),
    "wall": (102, 102, 156),
    "fence": (190, 153, 153),
    "pole": (153, 153, 153),
    "traffic light": (250, 170, 30),
    "traffic sign": (220, 220, 0),
    "vegetation": (107, 142, 35),
    "terrain": (152, 251, 152),
    "sky": (70, 130, 180),
    "person": (220, 20, 60),
    "rider": (255, 0, 0),
    "car": (0, 0, 142),
    "truck": (0, 0, 70),
    "bus": (0, 60, 100),
    "train": (0, 80, 100),
    "motorcycle": (0, 0, 230),
    "bicycle": (119, 11, 32),
}

GROUP_COLORS = {
    "target_object": (35, 155, 86),
    "target_adjacent_geometry": (230, 126, 34),
    "background_low_value": (96, 125, 139),
    "uncertain": (142, 68, 173),
}

GROUP_DISPLAY = {
    "target_object": "目标区域",
    "target_adjacent_geometry": "邻近结构",
    "background_low_value": "低价值背景",
    "uncertain": "不确定区域",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--dataroot", type=Path, default=temporal.NUSCENES_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-examples", type=int, default=6)
    parser.add_argument("--top-regions", type=int, default=8)
    parser.add_argument("--semantic-model", default=temporal.DEFAULT_SEMANTIC_MODEL)
    parser.add_argument("--semantic-model-dir", type=Path, default=temporal.DEFAULT_SEMANTIC_MODEL_DIR)
    parser.add_argument("--semantic-cache-dir", type=Path, default=temporal.DEFAULT_SEMANTIC_CACHE_DIR)
    parser.add_argument("--semantic-device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--semantic-local-files-only", action="store_true", default=True)
    parser.add_argument("--semantic-min-confidence", type=float, default=0.35)
    parser.add_argument("--semantic-component-min-area-ratio", type=float, default=0.0003)
    parser.add_argument("--semantic-component-max-area-ratio", type=float, default=0.20)
    parser.add_argument("--semantic-component-max-regions", type=int, default=64)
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


def load_id_to_name(model_dir: Path) -> dict[int, str]:
    config_path = model_dir / "config.json"
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    return {int(key): str(value) for key, value in payload["id2label"].items()}


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def center_semantic_tokens(row: dict[str, Any]) -> list[dict[str, Any]]:
    sample_token = str(row.get("sample_token", ""))
    regions = [
        token
        for token in row.get("top_local_tokens", [])
        if int(token.get("frame_offset", 0)) == 0 and str(token.get("sample_token", "")) == sample_token
    ]
    return sorted(regions, key=lambda item: float(item.get("target_relevance", 0.0)), reverse=True)


def row_score(row: dict[str, Any]) -> float:
    regions = center_semantic_tokens(row)
    if not regions:
        return -1.0
    score = 0.0
    classes = set()
    for region in regions:
        semantic = region.get("semantic", {})
        group = str(semantic.get("dominant_group", "uncertain"))
        klass = str(semantic.get("dominant_class", "unknown"))
        classes.add(klass)
        relevance = float(region.get("target_relevance", 0.0))
        confidence = float(semantic.get("semantic_confidence", 0.0))
        if group == "target_object":
            score += 4.0 + relevance + 0.5 * confidence
        elif group == "target_adjacent_geometry":
            score += 1.6 + 0.8 * relevance + 0.3 * confidence
        else:
            score += 0.25 * relevance
    return score + 0.25 * len(classes)


def select_rows(rows: list[dict[str, Any]], max_examples: int) -> list[dict[str, Any]]:
    best_by_sample: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_token = str(row.get("sample_token", ""))
        if not sample_token or not center_semantic_tokens(row):
            continue
        if sample_token not in best_by_sample or row_score(row) > row_score(best_by_sample[sample_token]):
            best_by_sample[sample_token] = row

    ranked = sorted(best_by_sample.values(), key=row_score, reverse=True)
    selected: list[dict[str, Any]] = []
    used_classes: set[str] = set()

    for wanted_group in ("target_object", "target_adjacent_geometry"):
        for row in ranked:
            if len(selected) >= max_examples:
                return selected
            if row in selected:
                continue
            regions = center_semantic_tokens(row)
            classes = {str(region.get("semantic", {}).get("dominant_class", "")) for region in regions}
            groups = {str(region.get("semantic", {}).get("dominant_group", "")) for region in regions}
            if wanted_group in groups and not classes.issubset(used_classes):
                selected.append(row)
                used_classes |= classes

    for row in ranked:
        if len(selected) >= max_examples:
            break
        if row not in selected:
            selected.append(row)
    return selected


def resize(image: Image.Image, width: int = PANEL_WIDTH) -> Image.Image:
    height = round(image.height * (width / image.width))
    return image.resize((width, height), Image.Resampling.LANCZOS)


def class_color_map(class_map: np.ndarray, id_to_name: dict[int, str]) -> np.ndarray:
    colors = np.zeros((*class_map.shape, 3), dtype=np.uint8)
    for class_id, class_name in id_to_name.items():
        colors[class_map == class_id] = CLASS_COLORS.get(class_name, (120, 120, 120))
    return colors


def group_color_map(
    class_map: np.ndarray,
    id_to_name: dict[int, str],
    confidence_map: np.ndarray | None = None,
    min_confidence: float = 0.35,
) -> np.ndarray:
    colors = np.zeros((*class_map.shape, 3), dtype=np.uint8)
    for class_id, class_name in id_to_name.items():
        group = temporal.class_group(class_name)
        colors[class_map == class_id] = GROUP_COLORS.get(group, GROUP_COLORS["uncertain"])
    if confidence_map is not None:
        colors[confidence_map < float(min_confidence)] = GROUP_COLORS["uncertain"]
    return colors


def confidence_color_map(confidence_map: np.ndarray, min_confidence: float) -> np.ndarray:
    confidence = np.clip(confidence_map.astype(np.float32), 0.0, 1.0)
    colors = np.zeros((*confidence.shape, 3), dtype=np.uint8)
    low = confidence < float(min_confidence)
    high_score = np.clip((confidence - float(min_confidence)) / max(1e-6, 1.0 - float(min_confidence)), 0.0, 1.0)
    colors[..., 0] = np.asarray(230 * (1.0 - high_score) + 38 * high_score, dtype=np.uint8)
    colors[..., 1] = np.asarray(126 * (1.0 - high_score) + 166 * high_score, dtype=np.uint8)
    colors[..., 2] = np.asarray(34 * (1.0 - high_score) + 91 * high_score, dtype=np.uint8)
    colors[low] = GROUP_COLORS["uncertain"]
    return colors


def blend(base: Image.Image, colors: np.ndarray, alpha: float) -> Image.Image:
    base_arr = np.asarray(base.convert("RGB"), dtype=np.float32)
    color_arr = colors.astype(np.float32)
    mixed = np.clip(base_arr * (1.0 - alpha) + color_arr * alpha, 0, 255).astype(np.uint8)
    return Image.fromarray(mixed, mode="RGB")


def summarize_classes(
    class_map: np.ndarray,
    id_to_name: dict[int, str],
    confidence_map: np.ndarray | None = None,
    min_confidence: float = 0.35,
    limit: int = 5,
) -> list[str]:
    total = int(class_map.size)
    if confidence_map is None:
        valid = np.ones(class_map.shape, dtype=bool)
    else:
        valid = confidence_map >= float(min_confidence)
    counts = Counter(int(value) for value in class_map[valid].reshape(-1))
    lines = []
    for class_id, count in counts.most_common(limit):
        name = id_to_name.get(class_id, f"class_{class_id}")
        lines.append(f"{name}: {100.0 * count / max(1, total):.1f}%")
    if confidence_map is not None:
        low_count = int((~valid).sum())
        if low_count:
            lines.append(f"low-confidence: {100.0 * low_count / max(1, total):.1f}%")
    return lines


def summarize_groups(
    class_map: np.ndarray,
    id_to_name: dict[int, str],
    confidence_map: np.ndarray | None = None,
    min_confidence: float = 0.35,
) -> list[str]:
    total = int(class_map.size)
    counts: Counter[str] = Counter()
    if confidence_map is None:
        valid = np.ones(class_map.shape, dtype=bool)
    else:
        valid = confidence_map >= float(min_confidence)
        counts["uncertain"] += int((~valid).sum())
    for class_id, count in Counter(int(value) for value in class_map[valid].reshape(-1)).items():
        counts[temporal.class_group(id_to_name.get(class_id, f"class_{class_id}"))] += count
    labels = [
        ("target_object", "target objects"),
        ("target_adjacent_geometry", "adjacent geometry"),
        ("background_low_value", "background"),
        ("uncertain", "uncertain"),
    ]
    return [f"{label}: {100.0 * counts.get(group, 0) / max(1, total):.1f}%" for group, label in labels]


def confidence_summary(confidence_map: np.ndarray, min_confidence: float) -> list[str]:
    values = confidence_map.reshape(-1).astype(np.float32)
    low_ratio = float(np.mean(values < float(min_confidence)))
    return [
        f"mean confidence: {float(np.mean(values)):.3f}",
        f"p10 confidence: {float(np.quantile(values, 0.10)):.3f}",
        f"low-confidence pixels: {100.0 * low_ratio:.1f}%",
        "purple = uncertain input to CalibGuard",
    ]


def target_mask(class_map: np.ndarray, confidence_map: np.ndarray, id_to_name: dict[int, str], min_confidence: float) -> np.ndarray:
    mask = np.zeros(class_map.shape, dtype=bool)
    high_confidence = confidence_map >= float(min_confidence)
    for class_id, class_name in id_to_name.items():
        if temporal.class_group(class_name) == "target_object":
            mask |= (class_map == class_id) & high_confidence
    return mask


def dominant_component_class(
    class_map: np.ndarray,
    component_mask: np.ndarray,
    id_to_name: dict[int, str],
) -> str:
    counts = Counter(int(value) for value in class_map[component_mask])
    if not counts:
        return "target"
    class_id, _ = counts.most_common(1)[0]
    return id_to_name.get(class_id, f"class_{class_id}")


def draw_semantic_components(
    image: Image.Image,
    class_map: np.ndarray,
    confidence_map: np.ndarray,
    id_to_name: dict[int, str],
    min_confidence: float,
    max_components: int = 8,
) -> tuple[Image.Image, list[str]]:
    import cv2

    original = resize(image).convert("RGBA")
    sx = original.width / image.width
    sy = original.height / image.height
    mask = target_mask(class_map, confidence_map, id_to_name, min_confidence)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    components = []
    image_area = max(1, int(mask.size))
    min_area = max(1, int(0.0003 * image_area))
    for component_id in range(1, count):
        x, y, w, h, area = [int(value) for value in stats[component_id]]
        if area < min_area:
            continue
        components.append((area, x, y, w, h, component_id))
    components.sort(reverse=True)

    overlay = Image.new("RGBA", original.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    lines: list[str] = []
    colors = [
        (39, 154, 91),
        (46, 134, 193),
        (230, 126, 34),
        (142, 68, 173),
        (17, 122, 101),
        (192, 57, 43),
        (127, 140, 141),
        (125, 60, 152),
    ]
    for rank, (area, x, y, w, h, component_id) in enumerate(components[:max_components], start=1):
        color = colors[(rank - 1) % len(colors)]
        box = (x * sx, y * sy, (x + w) * sx, (y + h) * sy)
        component = labels == component_id
        component_small = Image.fromarray(component.astype(np.uint8) * 255, mode="L").resize(
            original.size,
            Image.Resampling.NEAREST,
        )
        edge = (np.asarray(component_small, dtype=np.uint8) > 0) & ~erode_bool(
            np.asarray(component_small, dtype=np.uint8) > 0
        )
        edge = dilate_bool(edge, 2)
        edge_overlay = np.zeros((original.height, original.width, 4), dtype=np.uint8)
        edge_overlay[edge] = np.asarray([color[0], color[1], color[2], 245], dtype=np.uint8)
        original = Image.alpha_composite(original, Image.fromarray(edge_overlay, mode="RGBA"))
        draw = ImageDraw.Draw(original, "RGBA")
        draw.rectangle(box, outline=color + (230,), width=2)
        label = f"#{rank}"
        draw.rectangle((box[0], max(0, box[1] - 21), box[0] + 42, max(20, box[1])), fill=color + (220,))
        draw.text((box[0] + 5, max(0, box[1] - 19)), label, fill=(255, 255, 255, 255), font=font(13))
        class_name = dominant_component_class(class_map, component, id_to_name)
        lines.append(f"#{rank} {class_name}: {100.0 * area / image_area:.1f}%")

    if not components:
        lines = ["no high-confidence target component"]
    return original.convert("RGB"), lines[:5]


def erode_bool(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    result = mask.copy()
    height, width = mask.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            result &= padded[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
    return result


def dilate_bool(mask: np.ndarray, iterations: int) -> np.ndarray:
    result = np.asarray(mask, dtype=bool)
    for _ in range(max(0, iterations)):
        padded = np.pad(result, 1, mode="constant", constant_values=False)
        height, width = result.shape
        grown = np.zeros_like(result)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                grown |= padded[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
        result = grown
    return result


def make_panel(image: Image.Image, title: str, lines: list[str], swatches: list[tuple[str, tuple[int, int, int]]] | None = None) -> Image.Image:
    title_font = font(17)
    text_font = font(13)
    canvas = Image.new("RGB", (PANEL_WIDTH, TITLE_BAND + image.height + FOOTER_BAND), (248, 248, 246))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), title, fill=(28, 31, 35), font=title_font)
    canvas.paste(image.convert("RGB"), (0, TITLE_BAND))
    y = TITLE_BAND + image.height + 10
    if swatches:
        x = 12
        for label, color in swatches:
            draw.rounded_rectangle((x, y + 2, x + 12, y + 14), radius=2, fill=color)
            draw.text((x + 17, y), label, fill=(45, 49, 54), font=text_font)
            x += 118
        y += 24
    for line in lines[:5]:
        draw.text((12, y), line, fill=(54, 58, 63), font=text_font)
        y += 18
    return canvas


def compose_semantic_grid(panels: list[Image.Image], title: str, subtitle: str) -> Image.Image:
    columns = 3
    rows = [panels[index:index + columns] for index in range(0, len(panels), columns)]
    header_h = 72
    width = PANEL_WIDTH * columns + GUTTER * (columns - 1)
    row_heights = [max(panel.height for panel in row) for row in rows]
    height = header_h + sum(row_heights) + GUTTER * (len(rows) - 1)
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 12), title, fill=(25, 28, 32), font=font(22))
    draw.text((14, 43), subtitle, fill=(78, 82, 88), font=font(13))
    y = header_h
    for row, row_h in zip(rows, row_heights, strict=True):
        x = 0
        for panel in row:
            canvas.paste(panel, (x, y))
            x += PANEL_WIDTH + GUTTER
        y += row_h + GUTTER
    return canvas


def load_semantic(
    image_path: Path,
    args: argparse.Namespace,
    state: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, str]:
    model_id = str(args.semantic_model_dir)
    cache_path = temporal.semantic_cache_path(image_path, model_id, args.semantic_cache_dir)
    if cache_path.exists():
        payload = np.load(cache_path)
        return payload["classes"].astype(np.int16), payload["confidence"].astype(np.float32), str(cache_path)

    if state.get("segmenter") is None:
        segment_args = SimpleNamespace(
            semantic_device=args.semantic_device,
            semantic_model=args.semantic_model,
            semantic_model_dir=args.semantic_model_dir,
            semantic_local_files_only=args.semantic_local_files_only,
        )
        state["segmenter"] = temporal.build_segmenter(segment_args)
    segment_args = SimpleNamespace(disable_semantic_cache=False, semantic_cache_dir=args.semantic_cache_dir)
    class_map, confidence_map = temporal.segment_image(image_path, state["segmenter"], segment_args)
    return class_map, confidence_map, str(temporal.semantic_cache_path(image_path, state["segmenter"].model_id, args.semantic_cache_dir))


def sample_figure(
    row: dict[str, Any],
    image_path: Path,
    class_map: np.ndarray,
    confidence_map: np.ndarray,
    id_to_name: dict[int, str],
    args: argparse.Namespace,
) -> tuple[Image.Image, dict[str, Any]]:
    original = Image.open(image_path).convert("RGB")
    regions = center_semantic_tokens(row)
    min_confidence = float(getattr(args, "semantic_min_confidence", 0.35))
    class_overlay = resize(blend(original, class_color_map(class_map, id_to_name), alpha=0.46))
    group_overlay = resize(blend(original, group_color_map(class_map, id_to_name, confidence_map, min_confidence), alpha=0.48))
    confidence_overlay = resize(blend(original, confidence_color_map(confidence_map, min_confidence), alpha=0.54))
    component_overlay, component_lines = draw_semantic_components(
        original,
        class_map,
        confidence_map,
        id_to_name,
        min_confidence,
    )

    top_classes = summarize_classes(class_map, id_to_name, confidence_map, min_confidence)
    group_lines = summarize_groups(class_map, id_to_name, confidence_map, min_confidence)

    panels = [
        make_panel(resize(original), "A. 真实 CAM_FRONT 图像", [f"sample: {row.get('sample_token', '')[:12]}..."]),
        make_panel(class_overlay, "B. 像素类别分割", top_classes),
        make_panel(
            group_overlay,
            "C. CalibGuard 语义分组",
            group_lines,
            swatches=[
                ("目标", GROUP_COLORS["target_object"]),
                ("结构", GROUP_COLORS["target_adjacent_geometry"]),
                ("背景", GROUP_COLORS["background_low_value"]),
                ("不确定", GROUP_COLORS["uncertain"]),
            ],
        ),
        make_panel(confidence_overlay, "D. 置信度与不确定区域", confidence_summary(confidence_map, min_confidence)),
        make_panel(component_overlay, "E. 目标连通区域骨架", component_lines),
    ]
    canvas = compose_semantic_grid(
        panels,
        "真实场景语义分割展示",
        "同一帧依次展示原图、像素类别、语义分组、置信度和目标连通区域。",
    )

    metadata = {
        "sample_token": row.get("sample_token", ""),
        "candidate_id": row.get("candidate_id", ""),
        "image_path": str(image_path),
        "top_classes": top_classes,
        "group_summary": group_lines,
        "confidence_summary": confidence_summary(confidence_map, min_confidence),
        "target_component_summary": component_lines,
        "center_semantic_token_count": len(regions),
    }
    return canvas, metadata


def build_contact_sheet(figures: list[Image.Image]) -> Image.Image:
    if not figures:
        raise RuntimeError("no figures to compose")
    header_h = 64
    width = max(figure.width for figure in figures)
    height = header_h + sum(figure.height for figure in figures) + GUTTER * (len(figures) - 1)
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 16), "Target-semantic temporal evidence: real semantic examples", fill=(25, 28, 32), font=font(22))
    draw.text((16, 42), "Each row uses one real nuScenes CAM_FRONT frame. No effect labels are shown.", fill=(78, 82, 88), font=font(13))
    y = header_h
    for figure in figures:
        canvas.paste(figure, (0, y))
        y += figure.height + GUTTER
    return canvas


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = list(iter_jsonl(args.evidence))
    selected = select_rows(rows, args.max_examples)
    if not selected:
        raise RuntimeError(f"no visualizable center-frame semantic rows found in {args.evidence}")

    _, sensors_by_sample, _ = temporal.load_metadata(args.dataroot)
    id_to_name = load_id_to_name(args.semantic_model_dir)
    state: dict[str, Any] = {"segmenter": None}
    figures: list[Image.Image] = []
    examples: list[dict[str, Any]] = []

    for index, row in enumerate(selected, start=1):
        sample_token = str(row["sample_token"])
        sensor = sensors_by_sample.get(sample_token, {}).get("CAM_FRONT")
        if sensor is None:
            continue
        class_map, confidence_map, cache_path = load_semantic(sensor.image_path, args, state)
        figure, metadata = sample_figure(
            row,
            sensor.image_path,
            class_map,
            confidence_map,
            id_to_name,
            args,
        )
        output_path = args.output_dir / f"semantic_example_{index:02d}_{sample_token[:8]}.png"
        figure.save(output_path)
        metadata["figure_path"] = rel(output_path)
        metadata["semantic_cache_path"] = cache_path
        examples.append(metadata)
        figures.append(figure)

    contact_sheet = build_contact_sheet(figures)
    contact_path = args.output_dir / "semantic_examples_contact_sheet.png"
    contact_sheet.save(contact_path)

    report = {
        "schema_version": "calibguard.stage9_paired_semantic_temporal_visualization.v2",
        "ready": True,
        "purpose": "human inspection of real semantic segmentation and scored target semantic components",
        "claim_boundary": (
            "visual inspection only; no detector effect labels, downstream predictions, or writeback targets "
            "are used in the panels"
        ),
        "evidence_input": rel(args.evidence),
        "semantic_model_dir": str(args.semantic_model_dir),
        "semantic_cache_dir": str(args.semantic_cache_dir),
        "contact_sheet": rel(contact_path),
        "examples": examples,
        "regeneration_command": (
            "python scripts/visualize_target_semantic_temporal_examples.py "
            f"--evidence {rel(args.evidence)} --max-examples {args.max_examples}"
        ),
    }
    report_path = args.output_dir / "visualization_report.json"
    write_json(report_path, report)

    print(json.dumps({"ready": True, "contact_sheet": rel(contact_path), "report": rel(report_path), "examples": len(examples)}, indent=2))


if __name__ == "__main__":
    main()
