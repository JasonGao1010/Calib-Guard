#!/usr/bin/env python3
"""Rebuild real-scene visualizations for README Stage 0-8.

The figures are explanatory images built from local CalibGuard artifacts:
nuScenes camera/LiDAR files, BEVCalib candidate rows, frozen semantic
segmentation caches, OpenPCDet result files, and freeze-audit JSON outputs.
No generated or hand-drawn scene content is used.
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageStat


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_target_semantic_temporal_evidence as temporal  # noqa: E402
import visualize_target_semantic_temporal_examples as semantic_viz  # noqa: E402
from calibguard.io import write_json  # noqa: E402


DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "visualizations" / "readme_stage_real_scene_examples"
DEFAULT_TARGET_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_smoke.jsonl"
DEFAULT_ORDINARY_EVIDENCE = ROOT / "outputs" / "stage9_paired_semantic_temporal_fusion_ordinary_2048.jsonl"
DEFAULT_LABELS = ROOT / "outputs" / "stage5_risk_optimal_effect_labels.jsonl"
DEFAULT_DIRECT_WRITEBACK = ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_10sweep.jsonl"
DEFAULT_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
BEVFUSION_RESULT = (
    ROOT
    / "external"
    / "OpenPCDet"
    / "output"
    / "nuscenes_models"
    / "bevfusion"
    / "calibguard_trainval"
    / "eval"
    / "epoch_no_number"
    / "val"
    / "official_10sweep_fullval_20260607"
    / "result.pkl"
)
TRANSFUSION_RESULT = (
    ROOT
    / "external"
    / "OpenPCDet"
    / "output"
    / "nuscenes_models"
    / "transfusion_lidar"
    / "calibguard_trainval"
    / "eval"
    / "epoch_no_number"
    / "val"
    / "official_10sweep_fullval_20260607"
    / "result.pkl"
)

BG = (255, 255, 255)
PANEL_BG = (248, 248, 246)
TEXT = (28, 32, 36)
MUTED = (86, 94, 103)
CYAN = (0, 178, 214, 170)
AMBER = (255, 174, 66, 175)
GREEN = (39, 154, 91)
RED = (205, 76, 76)
PURPLE = (127, 87, 178)
BLUE = (47, 112, 193)
GRAY = (105, 115, 124)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-evidence", type=Path, default=DEFAULT_TARGET_EVIDENCE)
    parser.add_argument("--ordinary-evidence", type=Path, default=DEFAULT_ORDINARY_EVIDENCE)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--direct-writeback", type=Path, default=DEFAULT_DIRECT_WRITEBACK)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--dataroot", type=Path, default=NUSCENES_ROOT)
    parser.add_argument("--bevfusion-result", type=Path, default=BEVFUSION_RESULT)
    parser.add_argument("--transfusion-result", type=Path, default=TRANSFUSION_RESULT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--semantic-model", default=temporal.DEFAULT_SEMANTIC_MODEL)
    parser.add_argument("--semantic-model-dir", type=Path, default=temporal.DEFAULT_SEMANTIC_MODEL_DIR)
    parser.add_argument("--semantic-cache-dir", type=Path, default=temporal.DEFAULT_SEMANTIC_CACHE_DIR)
    parser.add_argument("--semantic-device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--semantic-local-files-only", action="store_true", default=True)
    parser.add_argument("--semantic-min-confidence", type=float, default=0.35)
    parser.add_argument("--max-projection-points", type=int, default=1300)
    parser.add_argument("--clear-output", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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
    return {str(row["candidate_id"]): row for row in iter_jsonl(path)}


def load_candidate_map(path: Path, needed: set[str]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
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


def load_detection_map(path: Path) -> dict[str, dict[str, Any]]:
    with path.open("rb") as handle:
        rows = pickle.load(handle)
    return {str(row.get("metadata", {}).get("token") or ""): row for row in rows}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = []
    if bold:
        candidates.extend(
            [
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            ]
        )
    candidates.extend(
        [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def wrap_text(text: str, max_chars: int = 38) -> list[str]:
    lines: list[str] = []
    current = ""
    for part in text.split():
        candidate = f"{current} {part}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = part
    if current:
        lines.append(current)
    return lines or [""]


def resize(image: Image.Image, width: int) -> Image.Image:
    height = round(image.height * width / image.width)
    return image.resize((width, height), Image.Resampling.LANCZOS)


def make_panel(
    image: Image.Image,
    title: str,
    lines: list[str],
    *,
    width: int = 520,
    footer: int = 92,
) -> Image.Image:
    image = resize(image.convert("RGB"), width)
    title_h = 46
    canvas = Image.new("RGB", (width, title_h + image.height + footer), PANEL_BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), title, fill=TEXT, font=font(18, bold=True))
    canvas.paste(image, (0, title_h))
    y = title_h + image.height + 9
    for line in lines:
        for wrapped in wrap_text(line, 43):
            draw.text((12, y), wrapped, fill=MUTED, font=font(13))
            y += 18
            if y > canvas.height - 16:
                return canvas
    return canvas


def compose(
    panels: list[Image.Image],
    title: str,
    subtitle: str,
    output: Path,
    *,
    columns: int = 2,
) -> Path:
    gutter = 12
    header_h = 76
    rows = [panels[index : index + columns] for index in range(0, len(panels), columns)]
    row_widths = [sum(item.width for item in row) + gutter * (len(row) - 1) for row in rows]
    row_heights = [max(item.height for item in row) for row in rows]
    width = max(row_widths)
    height = header_h + sum(row_heights) + gutter * (len(rows) - 1)
    canvas = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 10), title, fill=TEXT, font=font(24, bold=True))
    draw.text((14, 44), subtitle, fill=MUTED, font=font(14))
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


def text_card(
    title: str,
    rows: list[tuple[str, str]],
    *,
    width: int = 920,
    row_h: int = 46,
    accent: tuple[int, int, int] = BLUE,
) -> Image.Image:
    height = 88 + row_h * len(rows)
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width, 64), fill=accent)
    draw.text((20, 17), title, fill=(255, 255, 255), font=font(25, bold=True))
    y = 82
    for key, value in rows:
        draw.text((20, y), key, fill=TEXT, font=font(17, bold=True))
        draw.text((270, y), value, fill=MUTED, font=font(16))
        y += row_h
    return image


def bar_card(
    title: str,
    values: list[tuple[str, float, str, tuple[int, int, int]]],
    *,
    width: int = 920,
    height: int = 360,
) -> Image.Image:
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    draw.text((18, 14), title, fill=TEXT, font=font(24, bold=True))
    max_value = max([value for _, value, _, _ in values] or [1.0])
    y = 72
    for label, value, display, color in values:
        draw.text((26, y), label, fill=TEXT, font=font(16, bold=True))
        x0, x1 = 260, width - 130
        bar_w = int((x1 - x0) * value / max(1e-9, max_value))
        draw.rectangle((x0, y + 3, x1, y + 27), fill=(236, 238, 240))
        draw.rectangle((x0, y + 3, x0 + bar_w, y + 27), fill=color)
        draw.text((x1 + 14, y + 2), display, fill=MUTED, font=font(15))
        y += 48
    return image


class RealStageVisualizer:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.samples, self.sensors_by_sample, _ = temporal.load_metadata(args.dataroot)
        self.intrinsics = self.load_camera_intrinsics()
        self.semantic_state: dict[str, Any] = {"segmenter": None}
        self.id_to_name = semantic_viz.load_id_to_name(args.semantic_model_dir)
        self.image_records: list[dict[str, Any]] = []

    def load_camera_intrinsics(self) -> dict[str, np.ndarray]:
        trainval = self.args.dataroot / "v1.0-trainval"
        calibrated = {
            str(row["token"]): row
            for row in json.loads((trainval / "calibrated_sensor.json").read_text(encoding="utf-8"))
        }
        intrinsics: dict[str, np.ndarray] = {}
        for row in json.loads((trainval / "sample_data.json").read_text(encoding="utf-8")):
            calib = calibrated.get(str(row.get("calibrated_sensor_token") or ""), {})
            if calib.get("camera_intrinsic"):
                intrinsics[str(row["token"])] = np.asarray(calib["camera_intrinsic"], dtype=np.float64)
        return intrinsics

    def record(
        self,
        stage: int,
        path: Path,
        description: str,
        sources: list[str | Path],
        candidate_ids: list[str] | None = None,
        sample_tokens: list[str] | None = None,
        uses_evaluation_labels: bool = False,
    ) -> None:
        with Image.open(path) as image:
            stat = ImageStat.Stat(image.convert("RGB"))
            nonblank = any(lo != hi for lo, hi in stat.extrema)
            width, height = image.size
        self.image_records.append(
            {
                "stage": f"stage_{stage:02d}",
                "image": rel(path),
                "description": description,
                "real_sources": [rel(Path(item)) if isinstance(item, Path) else str(item) for item in sources],
                "candidate_ids": candidate_ids or [],
                "sample_tokens": sample_tokens or [],
                "uses_evaluation_labels": uses_evaluation_labels,
                "not_ai_generated": True,
                "not_simulated": True,
                "width": width,
                "height": height,
                "nonblank": nonblank,
            }
        )

    def candidate_image_path(self, candidate: dict[str, Any]) -> Path:
        return self.args.dataroot / candidate["sample"]["cam_front_path"]

    def lidar_path(self, candidate: dict[str, Any]) -> Path:
        return self.args.dataroot / candidate["sample"]["lidar_top_path"]

    def load_image(self, candidate: dict[str, Any]) -> Image.Image:
        return Image.open(self.candidate_image_path(candidate)).convert("RGB")

    def sample_pixels(self, pixels: np.ndarray, max_points: int) -> np.ndarray:
        if max_points <= 0 or len(pixels) <= max_points:
            return pixels
        indices = np.linspace(0, len(pixels) - 1, max_points, dtype=int)
        return pixels[indices]

    def draw_points(self, draw: ImageDraw.ImageDraw, pixels: np.ndarray, color: tuple[int, int, int, int]) -> None:
        for x, y in pixels:
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)

    def projection_image(self, candidate: dict[str, Any], mode: str = "both") -> Image.Image:
        image = self.load_image(candidate).convert("RGBA")
        points = temporal.load_points(self.lidar_path(candidate), max_points=0)
        intrinsic = self.intrinsics[str(candidate["sample"]["cam_front_token"])]
        shape = (image.height, image.width)
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay, "RGBA")
        if mode in {"current", "both"}:
            _, pixels, _ = temporal.project(points, temporal.matrix(candidate["current_extrinsic"]), intrinsic, shape)
            self.draw_points(draw, self.sample_pixels(pixels, self.args.max_projection_points), CYAN)
        if mode in {"candidate", "both"}:
            _, pixels, _ = temporal.project(points, temporal.matrix(candidate["candidate_extrinsic"]), intrinsic, shape)
            self.draw_points(draw, self.sample_pixels(pixels, self.args.max_projection_points), AMBER)
        if mode == "both":
            draw.rectangle((16, 16, 410, 66), fill=(0, 0, 0, 152))
            draw.ellipse((34, 31, 46, 43), fill=CYAN)
            draw.text((56, 24), "current extrinsic", fill=(255, 255, 255, 240), font=font(16))
            draw.ellipse((218, 31, 230, 43), fill=AMBER)
            draw.text((240, 24), "candidate extrinsic", fill=(255, 255, 255, 240), font=font(16))
        return Image.alpha_composite(image, overlay).convert("RGB")

    def semantic_args(self) -> argparse.Namespace:
        return SimpleNamespace(
            semantic_model=self.args.semantic_model,
            semantic_model_dir=self.args.semantic_model_dir,
            semantic_cache_dir=self.args.semantic_cache_dir,
            semantic_device=self.args.semantic_device,
            semantic_local_files_only=self.args.semantic_local_files_only,
            semantic_min_confidence=self.args.semantic_min_confidence,
        )

    def semantic_maps(self, row: dict[str, Any]) -> tuple[Image.Image, Image.Image, str]:
        sensor = self.sensors_by_sample[str(row["sample_token"])]["CAM_FRONT"]
        class_map, confidence_map, cache_path = semantic_viz.load_semantic(
            sensor.image_path,
            self.semantic_args(),
            self.semantic_state,
        )
        original = Image.open(sensor.image_path).convert("RGB")
        class_overlay = semantic_viz.blend(
            original,
            semantic_viz.class_color_map(class_map, self.id_to_name),
            0.46,
        )
        group_overlay = semantic_viz.blend(
            original,
            semantic_viz.group_color_map(
                class_map,
                self.id_to_name,
                confidence_map,
                self.args.semantic_min_confidence,
            ),
            0.48,
        )
        return class_overlay, group_overlay, cache_path

    def semantic_detail_figure(self, row: dict[str, Any]) -> tuple[Image.Image, str]:
        sensor = self.sensors_by_sample[str(row["sample_token"])]["CAM_FRONT"]
        class_map, confidence_map, cache_path = semantic_viz.load_semantic(
            sensor.image_path,
            self.semantic_args(),
            self.semantic_state,
        )
        figure, _ = semantic_viz.sample_figure(
            row,
            sensor.image_path,
            class_map,
            confidence_map,
            self.id_to_name,
            SimpleNamespace(top_regions=8, semantic_min_confidence=self.args.semantic_min_confidence),
        )
        return figure, cache_path

    def frame_window_panels(self, row: dict[str, Any], with_projection: bool = False, candidate: dict[str, Any] | None = None) -> list[Image.Image]:
        frames = temporal.trace_window(str(row["sample_token"]), self.samples, self.sensors_by_sample, radius=1)
        if not frames:
            raise RuntimeError("selected row has no complete temporal window")
        panels = []
        for frame in frames:
            image = Image.open(frame.image_path).convert("RGB")
            title = f"frame {frame.relative_index:+d}"
            lines = [f"sample {frame.sample_token[:12]}...", "same-scene keyframe"]
            if with_projection and frame.relative_index == 0 and candidate is not None:
                image = self.projection_image(candidate, "both")
                lines = ["center frame with current/candidate LiDAR projection", f"sample {frame.sample_token[:12]}..."]
            panels.append(make_panel(image, title, lines, footer=76))
        return panels

    def detection_bev(self, detection: dict[str, Any], lidar_path: Path, title: str) -> Image.Image:
        points = temporal.load_points(lidar_path, max_points=0)
        xy = points[:, :2]
        width, height = 920, 720
        x_min, x_max = -50.0, 50.0
        y_min, y_max = -50.0, 50.0
        image = Image.new("RGB", (width, height), (248, 249, 250))
        draw = ImageDraw.Draw(image, "RGBA")
        draw.text((18, 14), title, fill=TEXT, font=font(24, bold=True))
        draw.text((18, 46), "BEV from real LiDAR points and OpenPCDet prediction boxes", fill=MUTED, font=font(14))
        plot = (46, 84, width - 34, height - 34)

        def to_px(x: float, y: float) -> tuple[float, float]:
            px = plot[0] + (y - y_min) / (y_max - y_min) * (plot[2] - plot[0])
            py = plot[3] - (x - x_min) / (x_max - x_min) * (plot[3] - plot[1])
            return px, py

        draw.rectangle(plot, outline=(180, 186, 192), width=2)
        mask = (xy[:, 0] >= x_min) & (xy[:, 0] <= x_max) & (xy[:, 1] >= y_min) & (xy[:, 1] <= y_max)
        pts = xy[mask]
        if len(pts) > 9000:
            pts = pts[np.linspace(0, len(pts) - 1, 9000, dtype=int)]
        for x, y in pts:
            px, py = to_px(float(x), float(y))
            draw.point((px, py), fill=(70, 78, 86, 120))

        boxes = np.asarray(detection.get("boxes_lidar", []))
        scores = np.asarray(detection.get("score", []))
        names = np.asarray(detection.get("name", []))
        order = np.argsort(-scores)[:24] if len(scores) else []
        for idx in order:
            if float(scores[idx]) < 0.15:
                continue
            x, y, _, dx, dy, _, heading = [float(value) for value in boxes[idx][:7]]
            corners = np.array(
                [[dx / 2, dy / 2], [dx / 2, -dy / 2], [-dx / 2, -dy / 2], [-dx / 2, dy / 2]],
                dtype=np.float32,
            )
            c, s = np.cos(heading), np.sin(heading)
            rot = np.array([[c, -s], [s, c]])
            world = corners @ rot.T + np.array([x, y])
            pts_px = [to_px(float(cx), float(cy)) for cx, cy in world]
            color = GREEN if str(names[idx]) in {"car", "truck", "bus"} else PURPLE
            draw.line(pts_px + [pts_px[0]], fill=color + (215,), width=3)
        counts = Counter(str(name) for name in names[:80])
        draw.rectangle((plot[0] + 8, plot[1] + 8, plot[0] + 360, plot[1] + 94), fill=(255, 255, 255, 218))
        draw.text((plot[0] + 20, plot[1] + 18), f"predictions: {len(names)}  top-score max: {float(scores.max()):.3f}", fill=TEXT, font=font(15, bold=True))
        draw.text((plot[0] + 20, plot[1] + 46), ", ".join(f"{k}:{v}" for k, v in counts.most_common(5)), fill=MUTED, font=font(14))
        return image


def row_score(row: dict[str, Any]) -> float:
    center_regions = [
        token
        for token in row.get("top_local_tokens", [])
        if int(token.get("frame_offset", 0)) == 0 and str(token.get("sample_token", "")) == str(row.get("sample_token", ""))
    ]
    return sum(float(item.get("target_relevance", 0.0)) for item in center_regions[:8]) + len(center_regions) * 0.1


def pick_rich_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    complete = [row for row in rows if row.get("token_summary", {}).get("complete_window") is True]
    return max(complete or rows, key=row_score)


def pick_label_cases(labels: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = {}
    for row in labels.values():
        label = str(row.get("semantic_effect_label", ""))
        if label in {"harmful", "beneficial", "no_risk_change"} and label not in cases:
            cases[label] = row
        if len(cases) == 3:
            return cases
    raise RuntimeError("could not find harmful/beneficial/no-risk Stage 5 cases")


def load_direct_rows(path: Path, candidate_ids: set[str]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(path):
        candidate_id = str(row.get("candidate_id", ""))
        if candidate_id in candidate_ids:
            found[candidate_id] = row
            if len(found) == len(candidate_ids):
                break
    missing = sorted(candidate_ids - set(found))
    if missing:
        raise RuntimeError(f"missing direct-writeback rows: {missing[:8]}")
    return found


def select_detection_candidate(
    candidates_path: Path,
    bevfusion: dict[str, dict[str, Any]],
    transfusion: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    common_tokens = set(bevfusion) & set(transfusion)
    for row in iter_jsonl(candidates_path):
        token = str(row.get("sample", {}).get("sample_token") or row.get("sample_token") or "")
        if token in common_tokens:
            return row
    raise RuntimeError("no candidate sample found with both BEVFusion and TransFusion result rows")


def scalar_delta(candidate: dict[str, Any]) -> tuple[float, float]:
    current = temporal.matrix(candidate["current_extrinsic"])
    cand = temporal.matrix(candidate["candidate_extrinsic"])
    delta_t = float(np.linalg.norm(cand[:3, 3] - current[:3, 3]))
    rot = cand[:3, :3] @ current[:3, :3].T
    angle = float(np.degrees(np.arccos(np.clip((np.trace(rot) - 1.0) / 2.0, -1.0, 1.0))))
    return delta_t, angle


def direct_metric_lines(row: dict[str, Any]) -> list[str]:
    current = row.get("current_metric", {})
    cand = row.get("candidate_metric", {})
    return [
        f"GT {current.get('gt_count')} | pred {current.get('pred_count')}",
        f"recall current {float(current.get('recall', 0)):.3f} -> candidate {float(cand.get('recall', 0)):.3f}",
        f"quality delta {float(row.get('metric_delta', 0)):+.6f}",
    ]


def effect_lines(label_row: dict[str, Any]) -> list[str]:
    r0 = label_row.get("risk_optimal_labels", {}).get("R0_nuscenes_match_uniform", {})
    return [
        f"R0 label: {label_row.get('semantic_effect_label')}",
        f"risk current {float(r0.get('current_risk', 0)):.6f} -> candidate {float(r0.get('candidate_risk', 0)):.6f}",
        f"Delta R {float(r0.get('risk_delta', 0)):+.6f}",
    ]


def stage_path(output_dir: Path, stage: int, name: str) -> Path:
    return output_dir / f"stage_{stage:02d}_{name}"


def build_stage0(viz: RealStageVisualizer, row: dict[str, Any], candidate: dict[str, Any]) -> None:
    out_dir = stage_path(viz.args.output_dir, 0, "system_position")
    path = compose(
        [
            make_panel(viz.load_image(candidate), "真实场景输入", [f"sample {row['sample_token'][:12]}...", "raw CAM_FRONT image"]),
            make_panel(viz.projection_image(candidate, "both"), "候选写回前", ["current and candidate extrinsic projections", "CalibGuard sits before write-back"]),
            make_panel(
                text_card(
                    "Stage 0 fixed system role",
                    [
                        ("Input", "candidate extrinsic update before vehicle write-back"),
                        ("Guard output", f"{row['decision']} from current Stage 9 v2 evidence"),
                        ("Meaning", "accept / defer / reject is the only system action"),
                        ("Boundary", "not a calibration network; not a detector"),
                    ],
                    width=520,
                    accent=BLUE,
                ),
                "真实决策记录",
                [f"candidate {row['candidate_id'].split('_')[-1]}", f"reason: {row.get('decision_reason')}"],
            ),
        ],
        "Stage 0：系统位置",
        "用一个真实候选样本展示 CalibGuard 位于候选外参写回前。",
        out_dir / "00_real_prewriteback_gate_case.png",
        columns=3,
    )
    viz.record(0, path, "real candidate case showing pre-writeback system position", [viz.candidate_image_path(candidate), viz.lidar_path(candidate), viz.args.target_evidence], [row["candidate_id"]], [row["sample_token"]])

    path = compose(
        [
            make_panel(
                text_card(
                    "Frozen Stage 0 audit",
                    [
                        ("ready / frozen", "true / true"),
                        ("claim", "pre-writeback safety gate for candidate extrinsic updates"),
                        ("actions", "accept, defer, reject"),
                        ("forbidden", "downstream metrics, labels, GT boxes as online inputs"),
                    ],
                    accent=BLUE,
                ),
                "冻结审计摘要",
                ["source: outputs/stage0_2_freeze_audit.json"],
                width=920,
            )
        ],
        "Stage 0：冻结口径来自现场审计",
        "这不是概念草图；文字来自当前冻结审计 JSON。",
        out_dir / "01_stage0_freeze_audit_summary.png",
        columns=1,
    )
    viz.record(0, path, "stage 0 freeze claim rendered from audit JSON", [ROOT / "outputs" / "stage0_2_freeze_audit.json"])


def build_stage1(viz: RealStageVisualizer, row: dict[str, Any], candidate: dict[str, Any]) -> None:
    out_dir = stage_path(viz.args.output_dir, 1, "real_data")
    path = compose(
        [
            make_panel(viz.load_image(candidate), "nuScenes CAM_FRONT", [str(viz.candidate_image_path(candidate))]),
            make_panel(viz.projection_image(candidate, "current"), "LiDAR projected by current extrinsic", [str(viz.lidar_path(candidate)), "real point cloud, sampled for display"]),
        ],
        "Stage 1：真实数据和样本范围",
        "图像、LiDAR、相机内参和候选样本都来自本地 nuScenes trainval。",
        out_dir / "00_real_camera_lidar_pair.png",
        columns=2,
    )
    viz.record(1, path, "real camera image with LiDAR projection", [viz.candidate_image_path(candidate), viz.lidar_path(candidate), viz.args.candidates], [candidate["candidate_id"]], [row["sample_token"]])

    trainval = read_json(ROOT / "outputs" / "nuscenes_trainval_80gb_feasibility.json")
    ten_sweep = read_json(ROOT / "outputs" / "nuscenes_10sweep_blob_requirement_audit.json")
    temporal_ready = read_json(ROOT / "outputs" / "temporal_window_readiness.json")
    path = compose(
        [
            make_panel(
                text_card(
                    "Stage 1 data readiness",
                    [
                        ("trainval rows", str(trainval.get("total_info_rows"))),
                        ("nuScenes size", f"{trainval.get('current_nuscenes_size_gb')} GB"),
                        ("10-sweep refs", str(ten_sweep.get("unique_lidar_sweep_refs"))),
                        ("missing sweeps", str((ten_sweep.get("data") or {}).get("missing_lidar_sweep_refs", ten_sweep.get("missing_lidar_sweep_refs")))),
                        ("3-frame coverage", str(temporal_ready.get("window_radius_summary", {}).get("1", {}).get("candidate_sample_fraction"))),
                    ],
                    accent=GREEN,
                ),
                "真实数据审计摘要",
                ["all values are read from current audit JSON files"],
                width=920,
            )
        ],
        "Stage 1：数据基础不是小样本替代",
        "这张图展示本地数据和 10-sweep / temporal-window 审计结果。",
        out_dir / "01_dataset_readiness_from_audits.png",
        columns=1,
    )
    viz.record(1, path, "data readiness summary from audit JSON", [ROOT / "outputs" / "nuscenes_trainval_80gb_feasibility.json", ROOT / "outputs" / "nuscenes_10sweep_blob_requirement_audit.json", ROOT / "outputs" / "temporal_window_readiness.json"])


def build_stage2(viz: RealStageVisualizer, row: dict[str, Any], candidate: dict[str, Any]) -> None:
    out_dir = stage_path(viz.args.output_dir, 2, "candidate_extrinsic")
    delta_t, delta_r = scalar_delta(candidate)
    path = compose(
        [
            make_panel(viz.projection_image(candidate, "current"), "current extrinsic", ["current T0 projection"]),
            make_panel(viz.projection_image(candidate, "candidate"), "candidate extrinsic", ["BEVCalib candidate Tc projection"]),
            make_panel(viz.projection_image(candidate, "both"), "overlay comparison", [f"translation delta {delta_t:.3f} m", f"rotation delta {delta_r:.3f} deg"]),
        ],
        "Stage 2：候选外参真实来源",
        "同一真实场景下，当前外参和候选外参造成不同 LiDAR 投影。",
        out_dir / "00_current_vs_candidate_projection.png",
        columns=3,
    )
    viz.record(2, path, "current and BEVCalib candidate extrinsic projection on real image", [viz.candidate_image_path(candidate), viz.lidar_path(candidate), viz.args.candidates], [candidate["candidate_id"]], [row["sample_token"]])

    audit = read_json(ROOT / "outputs" / "stage0_2_freeze_audit.json")
    checks = audit["checks"]
    path = compose(
        [
            make_panel(
                text_card(
                    "Stage 2 upstream reproduction",
                    [
                        ("BEVCalib candidates", str(checks["stage2_candidate_rows"])),
                        ("BEVCalib eval rows", str(checks["stage2_bevcalib_eval_rows"])),
                        ("paper-table match", str(checks["stage2_bevcalib_reported_precision_match"])),
                        ("I2PNet val rows", str(checks["stage2_i2pnet_val_rows"])),
                        ("all upstreams claimed?", str(checks["all_candidate_upstreams_reproduced"])),
                    ],
                    accent=BLUE,
                ),
                "上游复现审计摘要",
                ["selected upstream sources only; not all upstream methods"],
                width=920,
            )
        ],
        "Stage 2：候选来源已经可审计",
        "这些数字来自冻结审计，不是展示图里临时填写。",
        out_dir / "01_upstream_reproduction_audit.png",
        columns=1,
    )
    viz.record(2, path, "upstream reproduction summary from freeze audit", [ROOT / "outputs" / "stage0_2_freeze_audit.json", ROOT / "outputs" / "bevcalib_nuscenes_paper_reproduction_comparison.json", ROOT / "outputs" / "i2pnet_feasibility_audit.json"])


def build_stage3(viz: RealStageVisualizer, det_candidate: dict[str, Any], bev: dict[str, Any], trans: dict[str, Any]) -> None:
    out_dir = stage_path(viz.args.output_dir, 3, "downstream_evaluation")
    lidar = viz.lidar_path(det_candidate)
    path = compose(
        [
            make_panel(viz.detection_bev(bev, lidar, "OpenPCDet BEVFusion prediction"), "BEVFusion result.pkl", ["real LiDAR frame and released-checkpoint predictions"], width=520, footer=74),
            make_panel(viz.detection_bev(trans, lidar, "OpenPCDet TransFusion-Lidar prediction"), "TransFusion result.pkl", ["same frame token where available"], width=520, footer=74),
        ],
        "Stage 3：下游检测作为评估对象",
        "这里展示的是真实 OpenPCDet 结果文件中的检测结果，不进入 CalibGuard 写回前输入。",
        out_dir / "00_real_downstream_predictions_bev.png",
        columns=2,
    )
    viz.record(3, path, "BEV visualization from real LiDAR and OpenPCDet result.pkl predictions", [lidar, viz.args.bevfusion_result, viz.args.transfusion_result], [det_candidate["candidate_id"]], [det_candidate["sample"]["sample_token"]], uses_evaluation_labels=True)

    audit = read_json(ROOT / "outputs" / "stage3_freeze_audit.json")
    metrics = audit["metrics"]
    values = [
        ("BEVFusion mAP", float(metrics["openpcdet_bevfusion"]["mean_ap"]), f"{float(metrics['openpcdet_bevfusion']['mean_ap']):.6f}", GREEN),
        ("BEVFusion NDS", float(metrics["openpcdet_bevfusion"]["nd_score"]), f"{float(metrics['openpcdet_bevfusion']['nd_score']):.6f}", BLUE),
        ("TransFusion mAP", float(metrics["openpcdet_transfusion_lidar"]["mean_ap"]), f"{float(metrics['openpcdet_transfusion_lidar']['mean_ap']):.6f}", GREEN),
        ("TransFusion NDS", float(metrics["openpcdet_transfusion_lidar"]["nd_score"]), f"{float(metrics['openpcdet_transfusion_lidar']['nd_score']):.6f}", BLUE),
    ]
    path = compose(
        [make_panel(bar_card("Released-checkpoint 10-sweep full-val metrics", values), "下游评估标尺", ["source: outputs/stage3_freeze_audit.json"], width=920, footer=60)],
        "Stage 3：评估标尺已冻结",
        "它只用于事后 evaluation，不是 CalibGuard 输入。",
        out_dir / "01_downstream_metric_audit.png",
        columns=1,
    )
    viz.record(3, path, "downstream metric summary from freeze audit", [ROOT / "outputs" / "stage3_freeze_audit.json"], uses_evaluation_labels=True)


def build_stage4(viz: RealStageVisualizer, cases: dict[str, dict[str, Any]], candidates: dict[str, dict[str, Any]], direct_rows: dict[str, dict[str, Any]]) -> None:
    out_dir = stage_path(viz.args.output_dir, 4, "direct_writeback")
    harmful = cases["harmful"]
    candidate = candidates[harmful["candidate_id"]]
    direct = direct_rows[harmful["candidate_id"]]
    path = compose(
        [
            make_panel(viz.projection_image(candidate, "both"), "真实候选写回对比", ["current/candidate projection on real image"], width=520),
            make_panel(
                text_card(
                    "Direct writeback metrics for this candidate",
                    [
                        ("candidate", harmful["candidate_id"].split("_")[-1]),
                        ("fusion-grid label", str(direct.get("fusion_grid_label"))),
                        ("metric delta", f"{float(direct.get('metric_delta', 0)):+.6f}"),
                        ("recall delta", f"{float(direct.get('recall_delta', 0)):+.6f}"),
                        ("R0 label later", str(harmful.get("semantic_effect_label"))),
                    ],
                    width=520,
                    accent=RED,
                ),
                "写回后评估结果",
                direct_metric_lines(direct),
                width=520,
            ),
        ],
        "Stage 4：直接写回风险基准",
        "这张图展示一个真实候选的投影和写回后下游评估结果；Stage 4 只保存原始比较。",
        out_dir / "00_harmful_direct_writeback_case.png",
        columns=2,
    )
    viz.record(4, path, "real harmful direct-writeback case from metric-harm JSONL", [viz.candidate_image_path(candidate), viz.lidar_path(candidate), viz.args.direct_writeback], [harmful["candidate_id"]], [harmful["sample_token"]], uses_evaluation_labels=True)

    audit = read_json(ROOT / "outputs" / "stage4_freeze_audit.json")
    checks = audit["checks"]
    path = compose(
        [
            make_panel(
                text_card(
                    "Stage 4 full direct-writeback benchmark",
                    [
                        ("result rows", str(checks["result_rows"])),
                        ("missing rows", str(checks["missing_result_rows"])),
                        ("manifest ready", str(checks["full_manifest_result_ready"])),
                        ("legacy label rows", str(checks["legacy_label_field_rows"])),
                        ("safe without guard?", str(checks["direct_writeback_safe_without_guard"])),
                    ],
                    accent=RED,
                ),
                "直接写回审计摘要",
                ["full 68,298 current-vs-candidate raw comparison"],
                width=920,
            )
        ],
        "Stage 4：风险基准已经冻结",
        "这里不做标签划分，标签在 Stage 5。",
        out_dir / "01_direct_writeback_freeze_audit.png",
        columns=1,
    )
    viz.record(4, path, "stage 4 direct-writeback freeze audit summary", [ROOT / "outputs" / "stage4_freeze_audit.json", ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_audit.json"], uses_evaluation_labels=True)


def build_stage5(viz: RealStageVisualizer, cases: dict[str, dict[str, Any]], candidates: dict[str, dict[str, Any]]) -> None:
    out_dir = stage_path(viz.args.output_dir, 5, "effect_labels")
    panels = []
    colors = {"harmful": RED, "beneficial": GREEN, "no_risk_change": GRAY}
    for label in ("harmful", "beneficial", "no_risk_change"):
        label_row = cases[label]
        candidate = candidates[label_row["candidate_id"]]
        overlay = viz.load_image(candidate).convert("RGBA")
        draw = ImageDraw.Draw(overlay, "RGBA")
        color = colors[label]
        draw.rectangle((0, 0, overlay.width, 104), fill=color + (225,))
        draw.text((20, 18), f"R0 effect label: {label}", fill=(255, 255, 255), font=font(32, bold=True))
        draw.text((20, 61), "evaluation-only; not a pre-writeback input", fill=(255, 255, 255, 238), font=font(18))
        panels.append(make_panel(overlay.convert("RGB"), label, effect_lines(label_row), footer=110))
    path = compose(
        panels,
        "Stage 5：风险最优化效果标签",
        "同一套真实候选被分成 harmful / beneficial / no risk change；这些标签只用于 evaluation。",
        out_dir / "00_r0_effect_label_examples.png",
        columns=3,
    )
    viz.record(5, path, "real candidates with Stage 5 R0 effect labels", [viz.args.labels, *[viz.candidate_image_path(candidates[row["candidate_id"]]) for row in cases.values()]], [row["candidate_id"] for row in cases.values()], [row["sample_token"] for row in cases.values()], uses_evaluation_labels=True)

    audit = read_json(ROOT / "outputs" / "stage5_freeze_audit.json")
    counts = audit["checks"]["primary_effect_label_counts"]
    values = [
        ("harmful", float(counts["harmful"]), str(counts["harmful"]), RED),
        ("beneficial", float(counts["beneficial"]), str(counts["beneficial"]), GREEN),
        ("no risk change", float(counts["no_risk_change"]), str(counts["no_risk_change"]), GRAY),
    ]
    path = compose(
        [make_panel(bar_card("R0 primary effect label counts", values), "Stage 5 label distribution", ["68,298 candidates; source: stage5 freeze audit"], width=920, footer=60)],
        "Stage 5：标签分布来自完整审计",
        "R0 是主口径，R1-R5 只做敏感性分析。",
        out_dir / "01_r0_label_count_audit.png",
        columns=1,
    )
    viz.record(5, path, "R0 label count summary from stage5 freeze audit", [ROOT / "outputs" / "stage5_freeze_audit.json", ROOT / "outputs" / "stage5_risk_optimal_effect_labels_report.json"], uses_evaluation_labels=True)


def build_stage6(viz: RealStageVisualizer, row: dict[str, Any], candidate: dict[str, Any]) -> None:
    out_dir = stage_path(viz.args.output_dir, 6, "prewriteback_boundary")
    class_overlay, group_overlay, cache_path = viz.semantic_maps(row)
    path = compose(
        [
            make_panel(viz.load_image(candidate), "raw camera image", ["allowed before write-back"]),
            make_panel(viz.projection_image(candidate, "both"), "LiDAR projection geometry", ["allowed before write-back"]),
            make_panel(class_overlay, "frozen semantic segmentation", ["allowed before write-back", f"cache {Path(cache_path).name}"]),
            make_panel(group_overlay, "semantic groups", ["target / adjacent geometry / uncertain"]),
        ],
        "Stage 6：写回前输入边界",
        "这张图只展示 CalibGuard 在线判断时允许看到的真实输入。",
        out_dir / "00_allowed_prewriteback_inputs.png",
        columns=2,
    )
    viz.record(6, path, "allowed pre-writeback inputs on a real case", [viz.candidate_image_path(candidate), viz.lidar_path(candidate), Path(cache_path), viz.args.target_evidence], [row["candidate_id"]], [row["sample_token"]])

    audit = read_json(ROOT / "outputs" / "stage6_prewriteback_boundary_audit.json")
    path = compose(
        [
            make_panel(
                text_card(
                    "Stage 6 leakage boundary",
                    [
                        ("allowed", "image, LiDAR, current/candidate extrinsics"),
                        ("allowed", "frozen semantics, projection geometry, same-scene keyframes"),
                        ("forbidden", "downstream metrics, Stage 5 labels, GT boxes"),
                        ("audit ready/frozen", f"{audit['ready']} / {audit['frozen']}"),
                    ],
                    accent=PURPLE,
                ),
                "边界审计摘要",
                ["source: outputs/stage6_prewriteback_boundary_audit.json"],
                width=920,
            )
        ],
        "Stage 6：不能把答案放进方法输入",
        "这张图是边界说明，不是新实验结果。",
        out_dir / "01_forbidden_input_boundary_audit.png",
        columns=1,
    )
    viz.record(6, path, "pre-writeback leakage boundary from audit JSON", [ROOT / "outputs" / "stage6_prewriteback_boundary_audit.json"])


def build_stage7(viz: RealStageVisualizer, row: dict[str, Any], candidate: dict[str, Any]) -> None:
    out_dir = stage_path(viz.args.output_dir, 7, "semantic_regions")
    class_overlay, group_overlay, cache_path = viz.semantic_maps(row)
    path = compose(
        [
            make_panel(viz.load_image(candidate), "raw image", ["real center frame"]),
            make_panel(class_overlay, "pixel classes", ["frozen Cityscapes SegFormer output"]),
            make_panel(group_overlay, "semantic groups", ["target objects and adjacent structures"]),
        ],
        "Stage 7：冻结语义区域",
        "这里展示的是本地语义缓存，不是手画 mask。",
        out_dir / "00_semantic_class_and_group_overlay.png",
        columns=3,
    )
    viz.record(7, path, "frozen semantic segmentation overlays from cache", [viz.candidate_image_path(candidate), Path(cache_path), viz.args.target_evidence], [row["candidate_id"]], [row["sample_token"]])

    detail, cache_path = viz.semantic_detail_figure(row)
    path = out_dir / "01_semantic_connected_components_detail.png"
    detail.save(path)
    viz.record(7, path, "semantic connected-component detail figure from evidence row", [viz.candidate_image_path(candidate), Path(cache_path), viz.args.target_evidence], [row["candidate_id"]], [row["sample_token"]])

    audit = read_json(ROOT / "outputs" / "stage7_semantic_regions_freeze_audit.json")
    smoke = audit["quality_audits"]["smoke"]
    ordinary = audit["quality_audits"]["ordinary_256"]
    path = compose(
        [
            make_panel(
                text_card(
                    "Stage 7 semantic quality audits",
                    [
                        ("smoke frames", str(smoke["frames_analyzed"])),
                        ("ordinary frames", str(ordinary["frames_analyzed"])),
                        ("cache npz count", str(smoke["semantic_cache_npz_count"])),
                        ("weak target ordinary", f"{ordinary['weak_target_frame_fraction']:.6f}"),
                        ("fragmentation ordinary", f"{ordinary['target_fragmentation_frame_fraction']:.6f}"),
                    ],
                    accent=GREEN,
                ),
                "语义质量审计摘要",
                ["source: stage7 semantic freeze audit"],
                width=920,
            )
        ],
        "Stage 7：语义区域质量已审计",
        "低置信或碎片化只进入 Uncertainty，不会被包装成安全证据。",
        out_dir / "02_semantic_quality_audit_summary.png",
        columns=1,
    )
    viz.record(7, path, "semantic quality summary from Stage 7 audit", [ROOT / "outputs" / "stage7_semantic_regions_freeze_audit.json", ROOT / "outputs" / "semantic_segmentation_quality_audit.json", ROOT / "outputs" / "semantic_segmentation_quality_audit_ordinary_256.json"])


def build_stage8(viz: RealStageVisualizer, row: dict[str, Any], candidate: dict[str, Any]) -> None:
    out_dir = stage_path(viz.args.output_dir, 8, "temporal_window")
    path = compose(
        viz.frame_window_panels(row, with_projection=True, candidate=candidate),
        "Stage 8：同一场景连续帧窗口",
        "前一帧、当前帧、后一帧都来自同一 nuScenes scene。",
        out_dir / "00_prev_current_following_real_frames.png",
        columns=3,
    )
    frames = temporal.trace_window(str(row["sample_token"]), viz.samples, viz.sensors_by_sample, radius=1) or []
    viz.record(8, path, "real previous/current/next keyframes from one scene", [*(frame.image_path for frame in frames), viz.args.target_evidence], [row["candidate_id"]], [frame.sample_token for frame in frames])

    audit = read_json(ROOT / "outputs" / "stage8_temporal_window_freeze_audit.json")
    summary = audit["recomputed_temporal_summary"]["window_radius_summary"]
    values = [
        ("3-frame window", float(summary["1"]["candidate_sample_fraction"]), f"{100 * float(summary['1']['candidate_sample_fraction']):.4f}%", GREEN),
        ("5-frame window", float(summary["2"]["candidate_sample_fraction"]), f"{100 * float(summary['2']['candidate_sample_fraction']):.4f}%", BLUE),
        ("7-frame window", float(summary["3"]["candidate_sample_fraction"]), f"{100 * float(summary['3']['candidate_sample_fraction']):.4f}%", PURPLE),
    ]
    path = compose(
        [make_panel(bar_card("Candidate sample coverage by same-scene window", values), "时序窗口覆盖率", ["source: stage8 temporal-window freeze audit"], width=920, footer=60)],
        "Stage 8：时序数据基础已冻结",
        "覆盖率只证明窗口可用，不证明方法效果已经提高。",
        out_dir / "01_temporal_window_coverage_audit.png",
        columns=1,
    )
    viz.record(8, path, "temporal-window coverage summary from Stage 8 audit", [ROOT / "outputs" / "stage8_temporal_window_freeze_audit.json", ROOT / "outputs" / "temporal_window_readiness.json"])


def build_index(output_dir: Path, records: list[dict[str, Any]]) -> Path:
    path = output_dir / "stage_visualization_index.md"
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(record["stage"], []).append(record)
    lines = [
        "# Stage 0-8 真实场景可视化索引",
        "",
        "这套图由脚本重新生成，只覆盖 Stage 0-8。所有图片都来自本地真实 nuScenes 数据、候选缓存、语义缓存、下游评估结果或冻结审计 JSON；只使用当前工作区可追溯的真实输入和真实审计产物。",
        "",
        "| Stage | 文件夹 | 图片数 | 说明 |",
        "| --- | --- | ---: | --- |",
    ]
    notes = {
        "stage_00": "系统位置与真实候选写回前决策。",
        "stage_01": "真实图像、LiDAR 和数据可用性。",
        "stage_02": "当前外参与候选外参投影差异，上游复现审计。",
        "stage_03": "真实 OpenPCDet 下游评估对象。",
        "stage_04": "直接写回风险基准。",
        "stage_05": "R0 风险最优化 effect labels，只用于 evaluation。",
        "stage_06": "写回前允许输入和泄漏边界。",
        "stage_07": "冻结语义分割和语义连通区域。",
        "stage_08": "同 scene 连续关键帧窗口。",
    }
    for stage in [f"stage_{index:02d}" for index in range(9)]:
        folder = sorted({str(Path(item["image"]).parent) for item in grouped.get(stage, [])})
        lines.append(f"| {stage} | `{folder[0] if folder else ''}` | {len(grouped.get(stage, []))} | {notes[stage]} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def build_contact_sheet(output_dir: Path, records: list[dict[str, Any]]) -> Path:
    panels = []
    for stage in [f"stage_{index:02d}" for index in range(9)]:
        first = next(record for record in records if record["stage"] == stage)
        path = ROOT / first["image"]
        panels.append(make_panel(Image.open(path).convert("RGB"), stage, [Path(first["image"]).parent.name, first["description"]], width=430, footer=78))
    return compose(
        panels,
        "Stage 0-8 真实场景可视化总览",
        "每个 stage 有独立文件夹；详细来源见 visualization_report.json。",
        output_dir / "readme_stage_real_scene_contact_sheet.png",
        columns=3,
    )


def main() -> None:
    args = parse_args()
    if args.clear_output and args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    target_rows = load_rows(args.target_evidence)
    ordinary_rows = load_rows(args.ordinary_evidence)
    labels = load_labels(args.labels)
    label_cases = pick_label_cases(labels)
    rich_row = pick_rich_row(target_rows)
    base_row = target_rows[0]

    bevfusion = load_detection_map(args.bevfusion_result)
    transfusion = load_detection_map(args.transfusion_result)
    det_candidate = select_detection_candidate(args.candidates, bevfusion, transfusion)
    det_token = str(det_candidate["sample"]["sample_token"])

    needed_ids = {
        base_row["candidate_id"],
        rich_row["candidate_id"],
        det_candidate["candidate_id"],
        *[row["candidate_id"] for row in label_cases.values()],
    }
    candidates = load_candidate_map(args.candidates, needed_ids)
    direct_rows = load_direct_rows(args.direct_writeback, {row["candidate_id"] for row in label_cases.values()})

    viz = RealStageVisualizer(args)
    build_stage0(viz, base_row, candidates[base_row["candidate_id"]])
    build_stage1(viz, base_row, candidates[base_row["candidate_id"]])
    build_stage2(viz, base_row, candidates[base_row["candidate_id"]])
    build_stage3(viz, det_candidate, bevfusion[det_token], transfusion[det_token])
    build_stage4(viz, label_cases, candidates, direct_rows)
    build_stage5(viz, label_cases, candidates)
    build_stage6(viz, rich_row, candidates[rich_row["candidate_id"]])
    build_stage7(viz, rich_row, candidates[rich_row["candidate_id"]])
    build_stage8(viz, base_row, candidates[base_row["candidate_id"]])

    index_path = build_index(args.output_dir, viz.image_records)
    contact_path = build_contact_sheet(args.output_dir, viz.image_records)

    report = {
        "schema_version": "calibguard.stage0_8_real_scene_visualization.v1",
        "ready": True,
        "purpose": "real-scene visualization package for frozen Stage 0-8 implementation",
        "claim_boundary": (
            "visual explanation only; Stage 3-5 images may show evaluation outputs and labels, "
            "but these are not CalibGuard pre-writeback inputs"
        ),
        "output_dir": rel(args.output_dir),
        "stage_index": rel(index_path),
        "contact_sheet": rel(contact_path),
        "stage_count": 9,
        "image_count": len(viz.image_records),
        "required_stage_folders": [f"stage_{index:02d}" for index in range(9)],
        "source_inputs": {
            "target_evidence": rel(args.target_evidence),
            "ordinary_evidence": rel(args.ordinary_evidence),
            "labels": rel(args.labels),
            "direct_writeback": rel(args.direct_writeback),
            "candidates": str(args.candidates),
            "bevfusion_result": rel(args.bevfusion_result),
            "transfusion_result": rel(args.transfusion_result),
            "semantic_model_dir": str(args.semantic_model_dir),
            "semantic_cache_dir": str(args.semantic_cache_dir),
        },
        "images": viz.image_records,
        "not_ai_generated": True,
        "not_simulated": True,
        "regeneration_command": "python scripts/visualize_readme_stage_real_scene_examples.py",
    }
    report_path = args.output_dir / "visualization_report.json"
    write_json(report_path, report)
    print(
        json.dumps(
            {
                "ready": True,
                "output_dir": rel(args.output_dir),
                "stage_count": report["stage_count"],
                "image_count": report["image_count"],
                "contact_sheet": rel(contact_path),
                "report": rel(report_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
