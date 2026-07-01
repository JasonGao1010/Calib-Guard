#!/usr/bin/env python3
"""Build Stage10.24 qualitative certificate and ambiguity case panels.

This audit is read-only with respect to the frozen policy.  It selects cases
only from the Stage10.19 locked audit and the Stage10.23 ambiguous-pair chain,
then renders real nuScenes CAM_FRONT images with current/candidate projection
overlays and pre-update evidence summaries.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import textwrap
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageStat


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage10_23_defer_boundary as stage10_23  # noqa: E402
import audit_stage18a_cvpr_closure_package as stage18a  # noqa: E402
import run_target_semantic_temporal_evidence as temporal  # noqa: E402
import visualize_target_semantic_temporal_examples as semantic_viz  # noqa: E402


OUTPUTS = ROOT / "outputs"
PAPER_FIGURES = ROOT / "paper" / "cvpr2027" / "figures"
VIS_DIR = OUTPUTS / "visualizations" / "stage10_24_qualitative_cases"
CARD_DIR = VIS_DIR / "cards"

DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
CANDIDATE_MANIFEST = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"

LOCKED_AUDIT = OUTPUTS / "stage10_19_final_locked_candidate_audit.jsonl"
POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
UPDATE_SPACE = OUTPUTS / "stage10_20_direct_writeback_update_space.csv"
STAGE10_23_PAIRS = OUTPUTS / "stage10_23_ambiguous_case_pairs.jsonl"

MANIFEST = OUTPUTS / "stage10_24_qualitative_case_manifest.json"
AUDIT_MD = OUTPUTS / "stage10_24_qualitative_case_audit.md"
METADATA_CSV = OUTPUTS / "stage10_24_case_metadata.csv"
PANELS_JSONL = OUTPUTS / "stage10_24_case_panels.jsonl"

MAIN_FIG = PAPER_FIGURES / "stage10_24_qualitative_certificate_panel.pdf"
MAIN_PNG = PAPER_FIGURES / "stage10_24_qualitative_certificate_panel.png"
PAIR_FIG = PAPER_FIGURES / "stage10_24_ambiguity_case_pairs.pdf"
PAIR_PNG = PAPER_FIGURES / "stage10_24_ambiguity_case_pairs.png"
SUPP_FIG = PAPER_FIGURES / "stage10_24_supplement_failure_modes.pdf"
SUPP_PNG = PAPER_FIGURES / "stage10_24_supplement_failure_modes.png"

STAGE = "stage10_24_qualitative_case_panel"
DISCLAIMER = "Policy decision uses only pre-update evidence. Offline label is shown only for audit."
EXPECTED_ACCEPT = {"beneficial": 332, "harmful": 0, "no_risk_change": 0}
LABELS = ("beneficial", "harmful", "no_risk_change")
CAMERA_ORDER = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)

COLORS = {
    "bg": (255, 255, 255),
    "panel": (247, 248, 248),
    "ink": (29, 33, 38),
    "muted": (86, 94, 103),
    "line": (206, 212, 218),
    "current": (0, 178, 214, 185),
    "candidate": (255, 174, 66, 185),
    "beneficial": (0, 150, 120),
    "harmful": (202, 72, 54),
    "no_risk_change": (116, 116, 116),
    "risk": (202, 72, 54),
    "support": (35, 145, 101),
    "blue": (42, 111, 180),
    "amber": (214, 135, 36),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", type=Path, default=NUSCENES_ROOT)
    parser.add_argument("--candidate-manifest", type=Path, default=CANDIDATE_MANIFEST)
    parser.add_argument("--semantic-model", default=temporal.DEFAULT_SEMANTIC_MODEL)
    parser.add_argument("--semantic-model-dir", type=Path, default=temporal.DEFAULT_SEMANTIC_MODEL_DIR)
    parser.add_argument("--semantic-cache-dir", type=Path, default=temporal.DEFAULT_SEMANTIC_CACHE_DIR)
    parser.add_argument("--semantic-device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--semantic-local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--semantic-min-confidence", type=float, default=0.35)
    parser.add_argument("--max-projection-points", type=int, default=1100)
    parser.add_argument("--matrix-atol", type=float, default=1e-5)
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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def num(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def round_float(value: Any, digits: int = 6) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return round(out, digits)


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[str] = []
    if bold:
        candidates.extend(
            [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
            ]
        )
    candidates.extend(
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        ]
    )
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def wrapped(text: str, width: int) -> list[str]:
    return textwrap.wrap(str(text), width=width) or [""]


def resize_to(image: Image.Image, width: int, height: int) -> Image.Image:
    image = image.convert("RGB")
    scale = max(width / image.width, height / image.height)
    resized = image.resize((int(round(image.width * scale)), int(round(image.height * scale))), Image.Resampling.LANCZOS)
    left = max(0, (resized.width - width) // 2)
    top = max(0, (resized.height - height) // 2)
    return resized.crop((left, top, left + width, top + height))


def image_nonblank(path: Path) -> dict[str, Any]:
    with Image.open(path) as image:
        stat = ImageStat.Stat(image.convert("RGB"))
        width, height = image.size
        nonblank = any(lo != hi for lo, hi in stat.extrema)
    return {"path": rel(path), "width": width, "height": height, "nonblank": bool(nonblank)}


def save_raster_pdf(image: Image.Image, pdf_path: Path, png_path: Path) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    image = image.convert("RGB")
    image.save(png_path)
    image.save(pdf_path, "PDF", resolution=300.0)


def load_update_rows() -> dict[str, dict[str, str]]:
    rows = stage10_23.read_csv(UPDATE_SPACE)
    return {str(row.get("candidate_id") or ""): row for row in rows if row.get("candidate_id")}


def load_scene_maps(dataroot: Path) -> tuple[dict[str, str], dict[str, str]]:
    meta = dataroot / "v1.0-trainval"
    samples = json.loads((meta / "sample.json").read_text(encoding="utf-8"))
    scenes = json.loads((meta / "scene.json").read_text(encoding="utf-8"))
    scene_name = {str(row["token"]): str(row.get("name") or row["token"]) for row in scenes}
    sample_to_scene = {str(row["token"]): str(row.get("scene_token") or "") for row in samples}
    sample_to_name = {
        sample: scene_name.get(scene_token, scene_token)
        for sample, scene_token in sample_to_scene.items()
    }
    return sample_to_scene, sample_to_name


def load_intrinsics(dataroot: Path) -> dict[str, np.ndarray]:
    meta = dataroot / "v1.0-trainval"
    calibrated = {
        str(row["token"]): row
        for row in json.loads((meta / "calibrated_sensor.json").read_text(encoding="utf-8"))
    }
    intrinsics: dict[str, np.ndarray] = {}
    for row in json.loads((meta / "sample_data.json").read_text(encoding="utf-8")):
        calib = calibrated.get(str(row.get("calibrated_sensor_token") or ""), {})
        if calib.get("camera_intrinsic"):
            intrinsics[str(row["token"])] = np.asarray(calib["camera_intrinsic"], dtype=np.float64)
    return intrinsics


def load_candidate_rows(path: Path, needed: set[str]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(path):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id in needed:
            found[candidate_id] = row
            if len(found) == len(needed):
                break
    return found


def action(row: dict[str, Any]) -> str:
    return stage10_23.locked_action(row)


def bucket(row: dict[str, Any]) -> str:
    return stage10_23.locked_bucket(row)


def label(row: dict[str, Any]) -> str:
    return stage10_23.label(row)


def feature(row: dict[str, Any], key: str) -> float:
    return stage18a.feature_value(row, key)


def matrix(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float64)


def matrix_close(a: Any, b: Any, atol: float) -> bool:
    try:
        return bool(np.allclose(matrix(a), matrix(b), atol=atol, rtol=0.0))
    except (TypeError, ValueError):
        return False


def risk_score(row: dict[str, Any]) -> float:
    return max(
        feature(row, "front_top1_risk"),
        feature(row, "front_risk_tail"),
        min(feature(row, "front_boundary_damage_tail"), 1.5),
        min(feature(row, "front_free_space_crossing_tail"), 1.5),
        feature(row, "max_nonfront_risk"),
    )


def support_score(row: dict[str, Any]) -> float:
    support_cameras = min(feature(row, "support_camera_count_ge_0_20") / 5.0, 1.0)
    return (
        0.30 * feature(row, "multicam_positive_v6_1")
        + 0.35 * feature(row, "safe_transition_support")
        + 0.25 * feature(row, "target_structure_support")
        + 0.10 * support_cameras
    )


def select_case_units(rows: list[dict[str, Any]], pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {str(row.get("candidate_id") or ""): row for row in rows}
    units: list[dict[str, Any]] = []

    accepted_pair_anchors = [
        pair["anchor"]["candidate_id"]
        for pair in pairs
        if pair.get("pair_type") == "accepted_beneficial_vs_nearest_deferred_beneficial"
    ]
    for candidate_id in accepted_pair_anchors[:2]:
        if candidate_id in by_id:
            pair = next(pair for pair in pairs if pair["anchor"]["candidate_id"] == candidate_id)
            units.append(
                {
                    "case_group": "accepted_beneficial",
                    "unit_kind": "single",
                    "candidate_ids": [candidate_id],
                    "nearest": {
                        candidate_id: {
                            "id": pair["neighbor"]["candidate_id"],
                            "label": pair["neighbor"]["offline_label"],
                            "distance": pair.get("feature_space_distance"),
                        }
                    },
                    "selection_reason": "accepted_beneficial_clean_certificate",
                    "source_audit_file": f"{rel(STAGE10_23_PAIRS)}|{rel(LOCKED_AUDIT)}",
                }
            )

    harmful = [
        row
        for row in rows
        if action(row) != "accept"
        and label(row) == "harmful"
        and (bucket(row) in {"risk_conflict_defer", "reject_diagnostic"} or stage10_23.bucket_family(row) == "risk-conflict defer")
        and str(row.get("positive_status") or "") == "gate_f_strict_safe_positive"
    ]
    harmful.sort(
        key=lambda row: (
            -feature(row, "support_camera_count_ge_0_20"),
            -risk_score(row),
            str(row.get("candidate_id") or ""),
        )
    )
    used_samples: set[str] = set()
    for row in harmful:
        if len([unit for unit in units if unit["case_group"] == "deferred_harmful"]) >= 2:
            break
        sample = str(row.get("sample_token") or "")
        if sample in used_samples:
            continue
        used_samples.add(sample)
        units.append(
            {
                "case_group": "deferred_harmful",
                "unit_kind": "single",
                "candidate_ids": [str(row["candidate_id"])],
                "nearest": {},
                "selection_reason": "deferred_harmful_risk_conflict",
                "source_audit_file": f"{rel(POLICY_TABLE)}|{rel(LOCKED_AUDIT)}",
            }
        )

    no_risk = [
        row
        for row in rows
        if action(row) != "accept"
        and label(row) == "no_risk_change"
        and bucket(row) == "secondary_risk_defer"
        and str(row.get("positive_status") or "") == "gate_f_strict_safe_positive"
    ]
    no_risk.sort(
        key=lambda row: (
            -feature(row, "support_camera_count_ge_0_20"),
            -risk_score(row),
            str(row.get("candidate_id") or ""),
        )
    )
    used_samples = set()
    for row in no_risk:
        if len([unit for unit in units if unit["case_group"] == "deferred_no_risk"]) >= 2:
            break
        sample = str(row.get("sample_token") or "")
        if sample in used_samples:
            continue
        used_samples.add(sample)
        units.append(
            {
                "case_group": "deferred_no_risk",
                "unit_kind": "single",
                "candidate_ids": [str(row["candidate_id"])],
                "nearest": {},
                "selection_reason": "deferred_no_risk_secondary_risk",
                "source_audit_file": f"{rel(POLICY_TABLE)}|{rel(LOCKED_AUDIT)}",
            }
        )

    ambiguity_pairs = [
        pair
        for pair in pairs
        if pair.get("pair_type")
        in {
            "deferred_beneficial_vs_nearest_harmful",
            "deferred_beneficial_vs_nearest_no_risk",
        }
    ]
    for pair in ambiguity_pairs:
        anchor_id = pair["anchor"]["candidate_id"]
        neighbor_id = pair["neighbor"]["candidate_id"]
        neighbor_label = pair["neighbor"]["offline_label"]
        if anchor_id not in by_id or neighbor_id not in by_id:
            continue
        reason = (
            "missed_beneficial_nearest_harmful_ambiguity"
            if neighbor_label == "harmful"
            else "missed_beneficial_nearest_no_risk_ambiguity"
        )
        units.append(
            {
                "case_group": f"ambiguity_pair_{neighbor_label}",
                "unit_kind": "pair",
                "candidate_ids": [anchor_id, neighbor_id],
                "nearest": {
                    anchor_id: {
                        "id": neighbor_id,
                        "label": neighbor_label,
                        "distance": pair.get("feature_space_distance"),
                    },
                    neighbor_id: {
                        "id": anchor_id,
                        "label": pair["anchor"]["offline_label"],
                        "distance": pair.get("feature_space_distance"),
                    },
                },
                "selection_reason": reason,
                "source_audit_file": f"{rel(STAGE10_23_PAIRS)}|{rel(LOCKED_AUDIT)}",
                "stage10_23_pair_id": pair.get("pair_id"),
                "stage10_23_pair_type": pair.get("pair_type"),
                "feature_space_distance": pair.get("feature_space_distance"),
            }
        )

    for index, unit in enumerate(units, start=1):
        unit["case_id"] = f"stage10_24_case_{index:02d}"
    return units


def label_color(value: str) -> tuple[int, int, int]:
    return COLORS.get(value, COLORS["muted"])


def draw_badge(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, color: tuple[int, int, int]) -> int:
    x, y = xy
    label_font = font(14, bold=True)
    bbox = draw.textbbox((0, 0), text, font=label_font)
    width = bbox[2] - bbox[0] + 22
    draw.rounded_rectangle((x, y, x + width, y + 26), radius=8, fill=color)
    draw.text((x + 11, y + 5), text, fill=(255, 255, 255), font=label_font)
    return x + width + 8


def sample_pixels(pixels: np.ndarray, max_points: int) -> np.ndarray:
    if max_points <= 0 or len(pixels) <= max_points:
        return pixels
    indices = np.linspace(0, len(pixels) - 1, max_points, dtype=int)
    return pixels[indices]


def draw_points(draw: ImageDraw.ImageDraw, pixels: np.ndarray, color: tuple[int, int, int, int]) -> None:
    for x, y in pixels:
        draw.ellipse((x - 1.8, y - 1.8, x + 1.8, y + 1.8), fill=color)


def projection_panel(
    image: Image.Image,
    points: np.ndarray,
    extrinsic: Any,
    intrinsic: np.ndarray,
    title: str,
    color: tuple[int, int, int, int],
    max_points: int,
    *,
    width: int = 260,
    height: int = 146,
) -> Image.Image:
    base = resize_to(image, width, height).convert("RGBA")
    scale_x = width / image.width
    scale_y = height / image.height
    _, pixels, _ = temporal.project(points, matrix(extrinsic), intrinsic, (image.height, image.width))
    pixels = sample_pixels(pixels, max_points)
    pixels_scaled = pixels.copy()
    if len(pixels_scaled):
        pixels_scaled[:, 0] *= scale_x
        pixels_scaled[:, 1] *= scale_y
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    draw_points(draw, pixels_scaled, color)
    draw.rectangle((0, 0, width, 25), fill=(0, 0, 0, 142))
    draw.text((8, 5), title, fill=(255, 255, 255, 238), font=font(12, bold=True))
    return Image.alpha_composite(base, overlay).convert("RGB")


def semantic_panel(
    image: Image.Image,
    image_path: Path,
    args: argparse.Namespace,
    state: dict[str, Any],
    id_to_name: dict[int, str],
    *,
    width: int = 260,
    height: int = 146,
) -> tuple[Image.Image, str]:
    class_map, confidence_map, cache_path = semantic_viz.load_semantic(
        image_path,
        SimpleNamespace(
            semantic_model=args.semantic_model,
            semantic_model_dir=args.semantic_model_dir,
            semantic_cache_dir=args.semantic_cache_dir,
            semantic_device=args.semantic_device,
            semantic_local_files_only=args.semantic_local_files_only,
            semantic_min_confidence=args.semantic_min_confidence,
        ),
        state,
    )
    blended = semantic_viz.blend(
        image,
        semantic_viz.group_color_map(class_map, id_to_name, confidence_map, args.semantic_min_confidence),
        0.48,
    )
    panel = resize_to(blended, width, height).convert("RGBA")
    draw = ImageDraw.Draw(panel, "RGBA")
    draw.rectangle((0, 0, width, 25), fill=(0, 0, 0, 142))
    draw.text((8, 5), "semantic support / risk", fill=(255, 255, 255, 238), font=font(12, bold=True))
    return panel.convert("RGB"), str(cache_path)


def bar(draw: ImageDraw.ImageDraw, x: int, y: int, width: int, value: float, color: tuple[int, int, int], label: str) -> None:
    value = max(0.0, min(1.0, float(value)))
    draw.rectangle((x, y, x + width, y + 10), fill=(224, 228, 232))
    draw.rectangle((x, y, x + int(round(width * value)), y + 10), fill=color)
    draw.text((x + width + 7, y - 4), label, fill=COLORS["muted"], font=font(10))


def camera_rows(row: dict[str, Any]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for camera in CAMERA_ORDER:
        out[camera] = {"support": 0.0, "risk": 0.0}
    out["CAM_FRONT"]["support"] = max(
        feature(row, "max_candidate_support_fraction"),
        feature(row, "safe_transition_support"),
        feature(row, "target_structure_support"),
    )
    out["CAM_FRONT"]["risk"] = max(
        feature(row, "front_top1_risk"),
        feature(row, "front_risk_tail"),
        min(feature(row, "front_boundary_damage_tail"), 1.0),
        min(feature(row, "front_free_space_crossing_tail"), 1.0),
    )
    for item in row.get("nonfront_tails") or []:
        camera = str(item.get("camera_name") or "")
        if camera not in out:
            continue
        details = item.get("proxy_details") or {}
        out[camera]["support"] = max(
            num(details.get("candidate_support_fraction")),
            num(details.get("candidate_target_fraction")),
            max(num(details.get("support_gain")), 0.0),
            max(num(details.get("target_gain")), 0.0),
        )
        out[camera]["risk"] = max(
            num(item.get("top1_risk")),
            min(num(item.get("free_space_crossing_tail")), 1.0),
            min(num(item.get("boundary_damage_tail")), 1.0),
            min(num(details.get("risk_proxy")), 1.0),
        )
    return out


def draw_evidence_area(canvas: Image.Image, row: dict[str, Any], x: int, y: int, width: int) -> int:
    draw = ImageDraw.Draw(canvas)
    draw.text((x, y), "Pre-update evidence", fill=COLORS["ink"], font=font(14, bold=True))
    y += 24
    metrics = [
        ("positive", support_score(row), COLORS["support"]),
        ("risk", risk_score(row), COLORS["risk"]),
        ("target", feature(row, "target_structure_support"), COLORS["blue"]),
        ("low-conf", min(feature(row, "low_confidence_semantic_ratio") / 0.15, 1.0), COLORS["amber"]),
    ]
    left_w = max(210, width // 2 - 18)
    for name, value, color in metrics:
        draw.text((x, y - 5), name, fill=COLORS["muted"], font=font(10))
        bar(draw, x + 58, y, left_w - 92, value, color, f"{value:.2f}")
        y += 18

    camera_y = y - 72
    cx = x + left_w + 22
    draw.text((cx, camera_y - 25), "Camera-wise support / risk", fill=COLORS["ink"], font=font(14, bold=True))
    rows = camera_rows(row)
    for camera in CAMERA_ORDER:
        short = camera.replace("CAM_", "")
        draw.text((cx, camera_y - 2), short[:7], fill=COLORS["muted"], font=font(9))
        bar(draw, cx + 60, camera_y + 1, 68, rows[camera]["support"], COLORS["support"], "")
        bar(draw, cx + 135, camera_y + 1, 68, rows[camera]["risk"], COLORS["risk"], "")
        camera_y += 15
    return max(y, camera_y)


def candidate_card(
    candidate_id: str,
    unit: dict[str, Any],
    row: dict[str, Any],
    candidate: dict[str, Any],
    update_meta: dict[str, dict[str, str]],
    intrinsics: dict[str, np.ndarray],
    args: argparse.Namespace,
    semantic_state: dict[str, Any],
    id_to_name: dict[int, str],
    *,
    compact: bool = False,
) -> tuple[Image.Image, dict[str, Any]]:
    image_path = args.dataroot / candidate["sample"]["cam_front_path"]
    lidar_path = args.dataroot / candidate["sample"]["lidar_top_path"]
    image = Image.open(image_path).convert("RGB")
    points = temporal.load_points(lidar_path, max_points=0)
    intrinsic = intrinsics[str(candidate["sample"]["cam_front_token"])]
    panel_w = 222 if compact else 260
    panel_h = 125 if compact else 146
    gap = 8
    current = projection_panel(
        image,
        points,
        row["T_base"],
        intrinsic,
        "current projection",
        COLORS["current"],
        args.max_projection_points,
        width=panel_w,
        height=panel_h,
    )
    proposed = projection_panel(
        image,
        points,
        row["T_prop"],
        intrinsic,
        "candidate projection",
        COLORS["candidate"],
        args.max_projection_points,
        width=panel_w,
        height=panel_h,
    )
    semantic, cache_path = semantic_panel(
        image,
        image_path,
        args,
        semantic_state,
        id_to_name,
        width=panel_w,
        height=panel_h,
    )

    card_w = panel_w * 3 + gap * 2 + 28
    card_h = 410 if compact else 440
    canvas = Image.new("RGB", (card_w, card_h), COLORS["panel"])
    draw = ImageDraw.Draw(canvas)
    x = 14
    y = 12
    title = unit["case_group"].replace("_", " ")
    draw.text((x, y), f"{unit['case_id']} | {title}", fill=COLORS["ink"], font=font(15, bold=True))
    badge_x = x
    badge_y = y + 25
    badge_x = draw_badge(draw, (badge_x, badge_y), action(row), COLORS["blue"] if action(row) == "accept" else COLORS["muted"])
    badge_x = draw_badge(draw, (badge_x, badge_y), label(row).replace("_change", ""), label_color(label(row)))
    draw.text((badge_x + 4, badge_y + 5), bucket(row), fill=COLORS["muted"], font=font(11))
    short_id = candidate_id.replace("nuscenes_", "")[:30]
    draw.text((x, badge_y + 33), short_id, fill=COLORS["muted"], font=font(10))

    y_img = 82
    canvas.paste(current, (x, y_img))
    canvas.paste(proposed, (x + panel_w + gap, y_img))
    canvas.paste(semantic, (x + 2 * (panel_w + gap), y_img))
    y = y_img + panel_h + 17
    y = draw_evidence_area(canvas, row, x, y, card_w - 28) + 6
    reason = str(row.get("stage10_9_policy_reason") or row.get("decision_reason") or "")
    delta = round_float(row.get("DeltaH"), 5)
    meta = update_meta.get(candidate_id) or {}
    foot = f"bucket reason: {reason[:76]} | DeltaH={delta} | reproj={meta.get('reprojection_shift_px') or 'NA'} px"
    for line in wrapped(foot, 112 if not compact else 92)[:2]:
        draw.text((x, y), line, fill=COLORS["muted"], font=font(10))
        y += 14
    for line in wrapped(DISCLAIMER, 112 if not compact else 92)[:2]:
        draw.text((x, y), line, fill=COLORS["ink"], font=font(10, bold=True))
        y += 14

    sources = {
        "image_path": str(image_path),
        "lidar_path": str(lidar_path),
        "semantic_cache_path": str(cache_path),
    }
    return canvas, sources


def pair_card(
    unit: dict[str, Any],
    rows_by_id: dict[str, dict[str, Any]],
    candidates: dict[str, dict[str, Any]],
    update_meta: dict[str, dict[str, str]],
    intrinsics: dict[str, np.ndarray],
    args: argparse.Namespace,
    semantic_state: dict[str, Any],
    id_to_name: dict[int, str],
) -> tuple[Image.Image, list[dict[str, Any]]]:
    left_id, right_id = unit["candidate_ids"]
    left, left_sources = candidate_card(
        left_id,
        unit,
        rows_by_id[left_id],
        candidates[left_id],
        update_meta,
        intrinsics,
        args,
        semantic_state,
        id_to_name,
        compact=True,
    )
    right, right_sources = candidate_card(
        right_id,
        unit,
        rows_by_id[right_id],
        candidates[right_id],
        update_meta,
        intrinsics,
        args,
        semantic_state,
        id_to_name,
        compact=True,
    )
    gap = 14
    header_h = 66
    width = left.width + right.width + gap
    height = header_h + max(left.height, right.height)
    canvas = Image.new("RGB", (width, height), COLORS["bg"])
    draw = ImageDraw.Draw(canvas)
    title = "missed beneficial vs nearest " + label(rows_by_id[right_id]).replace("_change", "")
    distance = unit.get("feature_space_distance")
    draw.text((10, 10), f"{unit['case_id']} | {title}", fill=COLORS["ink"], font=font(17, bold=True))
    draw.text(
        (10, 36),
        f"pre-update feature distance={distance}; both decisions defer, offline labels differ",
        fill=COLORS["muted"],
        font=font(12),
    )
    canvas.paste(left, (0, header_h))
    canvas.paste(right, (left.width + gap, header_h))
    return canvas, [left_sources, right_sources]


def single_card(
    unit: dict[str, Any],
    rows_by_id: dict[str, dict[str, Any]],
    candidates: dict[str, dict[str, Any]],
    update_meta: dict[str, dict[str, str]],
    intrinsics: dict[str, np.ndarray],
    args: argparse.Namespace,
    semantic_state: dict[str, Any],
    id_to_name: dict[int, str],
) -> tuple[Image.Image, list[dict[str, Any]]]:
    candidate_id = unit["candidate_ids"][0]
    image, sources = candidate_card(
        candidate_id,
        unit,
        rows_by_id[candidate_id],
        candidates[candidate_id],
        update_meta,
        intrinsics,
        args,
        semantic_state,
        id_to_name,
        compact=False,
    )
    return image, [sources]


def compose_grid(cards: list[Image.Image], title: str, subtitle: str, *, columns: int) -> Image.Image:
    gutter = 18
    header_h = 82
    rows = [cards[index : index + columns] for index in range(0, len(cards), columns)]
    row_widths = [sum(card.width for card in row) + gutter * (len(row) - 1) for row in rows]
    row_heights = [max(card.height for card in row) for row in rows]
    width = max(row_widths)
    height = header_h + sum(row_heights) + gutter * max(0, len(rows) - 1)
    canvas = Image.new("RGB", (width, height), COLORS["bg"])
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 12), title, fill=COLORS["ink"], font=font(24, bold=True))
    draw.text((16, 46), subtitle, fill=COLORS["muted"], font=font(13))
    y = header_h
    for row, row_h in zip(rows, row_heights, strict=True):
        x = 0
        for card in row:
            canvas.paste(card, (x, y))
            x += card.width + gutter
        y += row_h + gutter
    return canvas


def metadata_row(
    case_unit: dict[str, Any],
    candidate_id: str,
    row: dict[str, Any],
    update_meta: dict[str, dict[str, str]],
    sample_to_scene: dict[str, str],
    sample_to_scene_name: dict[str, str],
) -> dict[str, Any]:
    meta = update_meta.get(candidate_id) or {}
    nearest = (case_unit.get("nearest") or {}).get(candidate_id, {})
    sample = str(row.get("sample_token") or "")
    return {
        "case_id": case_unit["case_id"],
        "case_group": case_unit["case_group"],
        "candidate_id": candidate_id,
        "scene_id": sample_to_scene.get(sample, ""),
        "scene_name": sample_to_scene_name.get(sample, ""),
        "sample_token": sample,
        "camera": "CAM_FRONT",
        "policy_action": action(row),
        "bucket": bucket(row),
        "offline_label": label(row),
        "DeltaH": round_float(row.get("DeltaH"), 8),
        "rotation_deg": meta.get("rotation_deg", ""),
        "translation_m": meta.get("translation_m", ""),
        "reprojection_shift_px": meta.get("reprojection_shift_px", ""),
        "nearest_neighbor_candidate_id": nearest.get("id", ""),
        "nearest_neighbor_label": nearest.get("label", ""),
        "nearest_neighbor_distance": nearest.get("distance", ""),
        "selection_reason": case_unit["selection_reason"],
        "source_audit_file": case_unit["source_audit_file"],
    }


def write_audit_md(report: dict[str, Any]) -> None:
    lines = [
        "# Stage10.24 Qualitative Case Audit",
        "",
        "## Verdict",
        "",
        f"- Ready: `{str(report['ready']).lower()}`.",
        f"- Policy changed: `{str(report['policy_changed']).lower()}`; threshold retuned: `{str(report['threshold_retuned']).lower()}`; new accepts: `{report['new_accepts']}`.",
        f"- Case units: {report['case_unit_count']}; displayed candidates: {report['displayed_candidate_rows']}.",
        f"- Disclaimer embedded in figure panels: `{DISCLAIMER}`",
        "",
        "## Coverage",
        "",
    ]
    for key, value in report["case_group_counts"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            f"- `{rel(MANIFEST)}`",
            f"- `{rel(METADATA_CSV)}`",
            f"- `{rel(PANELS_JSONL)}`",
            f"- `{rel(MAIN_FIG)}`",
            f"- `{rel(PAIR_FIG)}`",
            f"- `{rel(SUPP_FIG)}`",
            "",
            "## Boundary",
            "",
            "- Stage10.24 is a qualitative illustration of Stage10.23; it is not a new statistical proof.",
            "- Offline labels are rendered only for audit readability and are not policy inputs.",
            "- The frozen policy, thresholds, and accepted set are unchanged.",
            "",
        ]
    )
    if report.get("failures"):
        lines.extend(["## Failures", ""])
        lines.extend(f"- {failure}" for failure in report["failures"])
        lines.append("")
    AUDIT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    failures: list[str] = []
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    CARD_DIR.mkdir(parents=True, exist_ok=True)

    rows = stage10_23.load_policy_rows(failures)
    locked = stage10_23.load_locked_rows(failures)
    stage10_23.attach_locked_rows(rows, locked, failures)
    rows_by_id = {str(row.get("candidate_id") or ""): row for row in rows if row.get("candidate_id")}
    update_meta = load_update_rows()
    pairs = list(iter_jsonl(STAGE10_23_PAIRS))

    accepted_rows = [row for row in rows if action(row) == "accept"]
    accepted_counts = stage10_23.label_counts(accepted_rows)
    if accepted_counts != EXPECTED_ACCEPT:
        failures.append(f"accepted counts drifted: {accepted_counts}")

    case_units = select_case_units(rows, pairs)
    group_counts = Counter(unit["case_group"] for unit in case_units)
    required_minimums = {
        "accepted_beneficial": 2,
        "deferred_harmful": 2,
        "deferred_no_risk": 2,
        "ambiguity_pair_harmful": 3,
        "ambiguity_pair_no_risk_change": 3,
    }
    for group, expected in required_minimums.items():
        if group_counts.get(group, 0) != expected:
            failures.append(f"{group} count={group_counts.get(group, 0)}, expected {expected}")

    needed_ids = {candidate_id for unit in case_units for candidate_id in unit["candidate_ids"]}
    candidates = load_candidate_rows(args.candidate_manifest, needed_ids)
    missing_candidates = sorted(needed_ids - set(candidates))
    if missing_candidates:
        failures.append(f"missing candidate manifest rows: {missing_candidates[:8]}")

    for candidate_id, candidate in candidates.items():
        row = rows_by_id.get(candidate_id)
        if not row:
            failures.append(f"candidate missing joined policy row: {candidate_id}")
            continue
        if not matrix_close(row.get("T_base"), candidate.get("current_extrinsic"), args.matrix_atol):
            failures.append(f"T_base/current_extrinsic mismatch: {candidate_id}")
        if not matrix_close(row.get("T_prop"), candidate.get("candidate_extrinsic"), args.matrix_atol):
            failures.append(f"T_prop/candidate_extrinsic mismatch: {candidate_id}")
        image_path = args.dataroot / candidate["sample"]["cam_front_path"]
        lidar_path = args.dataroot / candidate["sample"]["lidar_top_path"]
        if not image_path.exists():
            failures.append(f"missing image path: {image_path}")
        if not lidar_path.exists():
            failures.append(f"missing lidar path: {lidar_path}")

    sample_to_scene, sample_to_scene_name = load_scene_maps(args.dataroot)
    metadata_rows = [
        metadata_row(unit, candidate_id, rows_by_id[candidate_id], update_meta, sample_to_scene, sample_to_scene_name)
        for unit in case_units
        for candidate_id in unit["candidate_ids"]
        if candidate_id in rows_by_id
    ]
    write_csv(METADATA_CSV, metadata_rows)

    blocking_failures = [failure for failure in failures if "mismatch" in failure or "missing" in failure]
    panel_rows: list[dict[str, Any]] = []
    figure_checks: list[dict[str, Any]] = []

    if not blocking_failures:
        semantic_state: dict[str, Any] = {"segmenter": None}
        id_to_name = semantic_viz.load_id_to_name(args.semantic_model_dir)
        cards_by_case: dict[str, Image.Image] = {}
        card_sources: dict[str, list[dict[str, Any]]] = {}
        for unit in case_units:
            if unit["unit_kind"] == "pair":
                card, sources = pair_card(
                    unit,
                    rows_by_id,
                    candidates,
                    update_meta,
                    load_intrinsics(args.dataroot),
                    args,
                    semantic_state,
                    id_to_name,
                )
            else:
                card, sources = single_card(
                    unit,
                    rows_by_id,
                    candidates,
                    update_meta,
                    load_intrinsics(args.dataroot),
                    args,
                    semantic_state,
                    id_to_name,
                )
            card_path = CARD_DIR / f"{unit['case_id']}.png"
            card.save(card_path)
            cards_by_case[unit["case_id"]] = card
            card_sources[unit["case_id"]] = sources
            panel_rows.append(
                {
                    "case_id": unit["case_id"],
                    "case_group": unit["case_group"],
                    "unit_kind": unit["unit_kind"],
                    "candidate_ids": unit["candidate_ids"],
                    "selection_reason": unit["selection_reason"],
                    "panel_png": rel(card_path),
                    "sources": sources,
                    "source_audit_file": unit["source_audit_file"],
                    "not_ai_generated": True,
                    "uses_evaluation_label_for_audit_display_only": True,
                    "disclaimer": DISCLAIMER,
                }
            )

        write_jsonl(PANELS_JSONL, panel_rows)

        accepted_main = next(unit for unit in case_units if unit["case_group"] == "accepted_beneficial")
        harmful_main = next(unit for unit in case_units if unit["case_group"] == "deferred_harmful")
        no_risk_main = next(unit for unit in case_units if unit["case_group"] == "deferred_no_risk")
        pair_candidates = [unit for unit in case_units if unit["unit_kind"] == "pair"]
        pair_main = min(pair_candidates, key=lambda unit: num(unit.get("feature_space_distance"), default=999.0))
        main_cards = [cards_by_case[unit["case_id"]] for unit in (accepted_main, harmful_main, no_risk_main, pair_main)]
        main = compose_grid(
            main_cards,
            "Qualitative certificates and defer boundaries",
            "Real nuScenes cases selected only from the locked Stage10.19/Stage10.23 audit chain.",
            columns=2,
        )
        save_raster_pdf(main, MAIN_FIG, MAIN_PNG)

        pair_cards = [cards_by_case[unit["case_id"]] for unit in pair_candidates]
        pair_grid = compose_grid(
            pair_cards,
            "Missed-beneficial ambiguity pairs",
            "Each pair compares a missed beneficial candidate with its nearest harmful or no-risk neighbor in pre-update feature space.",
            columns=1,
        )
        save_raster_pdf(pair_grid, PAIR_FIG, PAIR_PNG)

        supp_cards = [cards_by_case[unit["case_id"]] for unit in case_units]
        supp = compose_grid(
            supp_cards,
            "Stage10.24 qualitative case supplement",
            "Complete 12 case units: accepted beneficial, deferred harmful, deferred no-risk, and ambiguity pairs.",
            columns=2,
        )
        save_raster_pdf(supp, SUPP_FIG, SUPP_PNG)
        figure_checks = [
            image_nonblank(MAIN_PNG),
            image_nonblank(PAIR_PNG),
            image_nonblank(SUPP_PNG),
            *[image_nonblank(CARD_DIR / f"{unit['case_id']}.png") for unit in case_units],
        ]
    else:
        write_jsonl(PANELS_JSONL, panel_rows)

    semantic_cache_paths = sorted(
        {
            str(source.get("semantic_cache_path"))
            for row in panel_rows
            for source in row.get("sources", [])
            if source.get("semantic_cache_path")
        }
    )
    missing_semantic_cache = [path for path in semantic_cache_paths if not Path(path).exists()]
    if missing_semantic_cache:
        failures.append(f"missing semantic cache paths: {missing_semantic_cache[:5]}")

    ready = not failures
    report = {
        "schema_version": "calibguard.stage10_24.qualitative_cases.v1",
        "stage": STAGE,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "ready": ready,
        "policy_changed": False,
        "threshold_retuned": False,
        "new_accepts": 0,
        "labels_used_for_policy_execution": False,
        "case_unit_count": len(case_units),
        "displayed_candidate_rows": len(metadata_rows),
        "case_group_counts": dict(group_counts),
        "selection_contract": {
            "accepted_beneficial_source": rel(STAGE10_23_PAIRS),
            "deferred_harmful_source": f"{rel(POLICY_TABLE)} joined with {rel(LOCKED_AUDIT)}",
            "deferred_no_risk_source": f"{rel(POLICY_TABLE)} joined with {rel(LOCKED_AUDIT)}",
            "ambiguity_pair_source": rel(STAGE10_23_PAIRS),
            "selection_reasons": sorted(set(row["selection_reason"] for row in metadata_rows)),
        },
        "inputs": {
            "locked_candidate_audit": rel(LOCKED_AUDIT),
            "policy_table": rel(POLICY_TABLE),
            "update_space": rel(UPDATE_SPACE),
            "ambiguous_case_pairs": rel(STAGE10_23_PAIRS),
            "candidate_manifest": str(args.candidate_manifest),
            "nuscenes_root": str(args.dataroot),
        },
        "input_hashes": {
            "locked_candidate_audit_sha256": sha256_file(LOCKED_AUDIT),
            "policy_table_sha256": sha256_file(POLICY_TABLE),
            "update_space_sha256": sha256_file(UPDATE_SPACE),
            "ambiguous_case_pairs_sha256": sha256_file(STAGE10_23_PAIRS),
            "candidate_manifest_sha256": sha256_file(args.candidate_manifest),
        },
        "outputs": {
            "manifest": rel(MANIFEST),
            "audit_md": rel(AUDIT_MD),
            "case_metadata": rel(METADATA_CSV),
            "case_panels": rel(PANELS_JSONL),
            "figures": [
                rel(MAIN_FIG),
                rel(PAIR_FIG),
                rel(SUPP_FIG),
            ],
            "png_previews": [
                rel(MAIN_PNG),
                rel(PAIR_PNG),
                rel(SUPP_PNG),
            ],
            "card_dir": rel(CARD_DIR),
        },
        "source_trace": {
            "image_lidar_semantic_sources_recorded": True,
            "semantic_cache_paths": semantic_cache_paths,
            "missing_semantic_cache_paths": missing_semantic_cache,
            "figure_nonblank_checks": figure_checks,
            "disclaimer": DISCLAIMER,
        },
        "analysis_protocol": {
            "qualitative_illustration_only": True,
            "offline_labels_used_only_for_audit_display": True,
            "current_candidate_projection_uses_stage10_19_locked_matrices": True,
            "matrix_consistency_checked_against_candidate_manifest": True,
            "policy_or_threshold_modified": False,
            "stage18h_or_stage18i_started": False,
        },
        "failures": failures,
    }
    write_json(MANIFEST, report)
    write_audit_md(report)
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
