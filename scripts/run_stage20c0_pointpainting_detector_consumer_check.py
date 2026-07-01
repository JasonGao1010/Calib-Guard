#!/usr/bin/env python3
"""Run Stage20-C0 PointPainting detector-consumer check.

This is a bounded readiness check. It only asks whether PointPainting-style
features can enter a real trained detector that emits boxes. It never promotes
feature-signature changes or synthetic boxes to D2 output sensitivity.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")

STAGE20A_CASES = OUTPUTS / "stage20a_mv2d_case_manifest.csv"
STAGE20B_REPORT = OUTPUTS / "stage20b_second_downstream_screening_report.json"
STAGE20B_LADDER = OUTPUTS / "stage20b_downstream_ladder.csv"

OPENPCDET_ROOT = ROOT / "external" / "OpenPCDet"
BEVFUSION_ROOT = ROOT / "external" / "BEVFusion"
POINTPAINTING_ROOT = ROOT / "external" / "PointPainting"

OPENPCDET_NUSCENES_DATASET_CFG = OPENPCDET_ROOT / "tools" / "cfgs" / "dataset_configs" / "nuscenes_dataset.yaml"
OPENPCDET_TRANSFUSION_CFG = OPENPCDET_ROOT / "tools" / "cfgs" / "nuscenes_models" / "transfusion_lidar.yaml"
OPENPCDET_BEVFUSION_CFG = OPENPCDET_ROOT / "tools" / "cfgs" / "nuscenes_models" / "bevfusion.yaml"
OPENPCDET_ONCE_DATASET = OPENPCDET_ROOT / "pcdet" / "datasets" / "once" / "once_dataset.py"
BEVFUSION_LOADING = BEVFUSION_ROOT / "mmdet3d" / "datasets" / "pipelines" / "loading.py"
BEVFUSION_CONFIG = (
    BEVFUSION_ROOT
    / "configs"
    / "nuscenes"
    / "det"
    / "transfusion"
    / "secfpn"
    / "camera+lidar"
    / "swint_v0p075"
    / "convfuser.yaml"
)

POINTPAINTING_CKPT_DIR = DATA_ROOT / "checkpoints" / "pointpainting"
OPENPCDET_BEVFUSION_CKPT = DATA_ROOT / "checkpoints" / "openpcdet_bevfusion" / "openpcdet-bevfusion.pth"
OPENPCDET_TRANSFUSION_CKPT = DATA_ROOT / "checkpoints" / "openpcdet_transfusion" / "transfusion_lidar.pth"
BEVFUSION_CKPT = DATA_ROOT / "checkpoints" / "bevfusion" / "bevfusion-det.pth"

REPORT_JSON = OUTPUTS / "stage20c0_pointpainting_detector_consumer_report.json"
CASE_CSV = OUTPUTS / "stage20c0_pointpainting_detector_consumer_cases.csv"
AUDIT_MD = OUTPUTS / "stage20c0_pointpainting_detector_consumer_audit.md"

CONDITIONS = ["A_base", "B_base_repeat", "C_controlled_perturb"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-limit", type=int, default=3)
    parser.add_argument(
        "--no-dependency-install",
        dest="allow_dependency_install",
        action="store_false",
        default=True,
        help="Do not install missing dependencies even if a real consumer is discovered.",
    )
    return parser.parse_args()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_state(path: Path) -> dict[str, Any]:
    return {
        "path": rel(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() and path.is_file() else 0,
        "sha256": sha256(path) if path.exists() and path.is_file() else "",
    }


def repo_state(path: Path) -> dict[str, Any]:
    return {
        "path": rel(path),
        "exists": path.exists(),
        "python_files": len(list(path.rglob("*.py"))) if path.exists() else 0,
    }


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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


def bool_text(value: bool) -> str:
    return "true" if value else "false"


def has_import(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def checkpoint_count(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for item in path.rglob("*") if item.suffix.lower() in {".pth", ".pt", ".ckpt"})


def named_artifacts(root: Path, patterns: tuple[str, ...]) -> list[str]:
    if not root.exists():
        return []
    out: list[str] = []
    for item in root.rglob("*"):
        name = item.name.lower()
        if item.is_file() and any(pattern in name for pattern in patterns):
            out.append(rel(item))
        if len(out) >= 20:
            break
    return out


def load_cases(case_limit: int) -> list[dict[str, str]]:
    rows = read_csv(STAGE20A_CASES)
    return rows[: max(case_limit, 0)]


def find_painted_nuscenes_configs() -> list[str]:
    roots = [
        OPENPCDET_ROOT / "tools" / "cfgs",
        BEVFUSION_ROOT / "configs",
    ]
    matches: list[str] = []
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.suffix.lower() not in {".yaml", ".yml", ".py"}:
                continue
            text = read_text(path).lower()
            if "pointpainting" in text or "point_painting" in text or "painted" in text:
                matches.append(rel(path))
    return sorted(matches)


def inspect_real_consumer() -> dict[str, Any]:
    bevfusion_loader_text = read_text(BEVFUSION_LOADING).lower()
    opencdet_nuscenes_text = read_text(OPENPCDET_NUSCENES_DATASET_CFG).lower()
    opencdet_once_text = read_text(OPENPCDET_ONCE_DATASET).lower()
    painted_configs = find_painted_nuscenes_configs()
    pointpainting_ckpt_count = checkpoint_count(POINTPAINTING_CKPT_DIR)
    pointpainting_named = named_artifacts(DATA_ROOT, ("pointpaint", "point_paint", "painted"))

    reference_detectors = {
        "openpcdet_bevfusion": {
            "config": file_state(OPENPCDET_BEVFUSION_CFG),
            "checkpoint": file_state(OPENPCDET_BEVFUSION_CKPT),
            "consumes_painted_features": False,
            "reason": "BEVFusion reference checkpoint consumes standard lidar/camera inputs, not painted point features.",
        },
        "openpcdet_transfusion_lidar": {
            "config": file_state(OPENPCDET_TRANSFUSION_CFG),
            "checkpoint": file_state(OPENPCDET_TRANSFUSION_CKPT),
            "consumes_painted_features": False,
            "reason": "TransFusion-Lidar is a LiDAR-only reference detector for this project.",
        },
        "mit_bevfusion": {
            "config": file_state(BEVFUSION_CONFIG),
            "checkpoint": file_state(BEVFUSION_CKPT),
            "consumes_painted_features": False,
            "reason": "Local BEVFusion config/checkpoint is not a trained PointPainting consumer.",
        },
    }

    blockers: list[str] = []
    if pointpainting_ckpt_count == 0:
        blockers.append("no_trained_pointpainting_checkpoint_found")
    if not painted_configs:
        blockers.append("no_nuscenes_detector_config_declares_painted_point_features")
    if "load_augmented_point_cloud" in bevfusion_loader_text and "pointpainting" in bevfusion_loader_text:
        blockers.append("bevfusion_has_pointpainting_loader_hook_only_not_detector_consumer")
    if "point_painting" in opencdet_once_text:
        blockers.append("opencdet_point_painting_helper_is_once_dataset_specific")
    if "src_feature_list: ['x', 'y', 'z', 'intensity', 'timestamp']" in opencdet_nuscenes_text:
        blockers.append("opencdet_nuscenes_feature_encoding_is_standard_5d")

    real_consumer_available = (
        pointpainting_ckpt_count > 0
        and bool(painted_configs)
        and any(item["checkpoint"]["exists"] and item["consumes_painted_features"] for item in reference_detectors.values())
    )

    return {
        "real_consumer_available": real_consumer_available,
        "blockers": blockers,
        "pointpainting_repo": repo_state(POINTPAINTING_ROOT),
        "pointpainting_checkpoint_count": pointpainting_ckpt_count,
        "pointpainting_named_artifacts": pointpainting_named,
        "painted_nuscenes_configs": painted_configs,
        "bevfusion_loader_supports_pointpainting": (
            "load_augmented_point_cloud" in bevfusion_loader_text and "pointpainting" in bevfusion_loader_text
        ),
        "openpcdet_once_has_point_painting_helper": "point_painting" in opencdet_once_text,
        "openpcdet_nuscenes_standard_5d_features": (
            "src_feature_list: ['x', 'y', 'z', 'intensity', 'timestamp']" in opencdet_nuscenes_text
        ),
        "reference_detectors": reference_detectors,
        "imports": {
            "torch": has_import("torch"),
            "pcdet": has_import("pcdet"),
            "mmcv": has_import("mmcv"),
            "mmdet": has_import("mmdet"),
            "mmdet3d": has_import("mmdet3d"),
            "torchpack": has_import("torchpack"),
        },
    }


def make_case_rows(cases: list[dict[str, str]], status: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in cases:
        rows.append(
            {
                "candidate_id": case.get("candidate_id", ""),
                "sample_token": case.get("sample_token", ""),
                "case_group": case.get("case_group", ""),
                "conditions": "|".join(CONDITIONS),
                "status": status,
                "real_detector_consumer_available": "false",
                "prediction_boxes_materialized": "false",
                "same_T_repeat_stable": "false",
                "T_perturb_output_changed": "false",
                "output_shift_exceeds_repeat_noise": "false",
                "box_count_A_base": "",
                "box_count_B_base_repeat": "",
                "box_count_C_controlled_perturb": "",
                "box_signature_A_base": "",
                "box_signature_B_base_repeat": "",
                "box_signature_C_controlled_perturb": "",
                "toy_or_synthetic_boxes_used": "false",
            }
        )
    if not rows:
        rows.append(
            {
                "candidate_id": "",
                "sample_token": "",
                "case_group": "",
                "conditions": "|".join(CONDITIONS),
                "status": "no_stage20a_cases_available",
                "real_detector_consumer_available": "false",
                "prediction_boxes_materialized": "false",
                "same_T_repeat_stable": "false",
                "T_perturb_output_changed": "false",
                "output_shift_exceeds_repeat_noise": "false",
                "box_count_A_base": "",
                "box_count_B_base_repeat": "",
                "box_count_C_controlled_perturb": "",
                "box_signature_A_base": "",
                "box_signature_B_base_repeat": "",
                "box_signature_C_controlled_perturb": "",
                "toy_or_synthetic_boxes_used": "false",
            }
        )
    return rows


def write_audit_md(report: dict[str, Any]) -> None:
    lines = [
        "# Stage20-C0 PointPainting detector-consumer check",
        "",
        f"- Ready: `{bool_text(bool(report['ready']))}`.",
        f"- Downstream ladder level: `{report['downstream_ladder_level']}`.",
        f"- Stop reason: `{report['stop_reason']}`.",
        f"- Real detector consumer available: `{bool_text(bool(report['real_detector_consumer_available']))}`.",
        f"- Prediction boxes materialized: `{bool_text(bool(report['prediction_boxes_materialized']))}`.",
        f"- D2 ready: `{bool_text(bool(report['d2_ready']))}`.",
        "",
        "## Consumer check",
        "",
    ]
    for blocker in report["consumer_check"].get("blockers", []):
        lines.append(f"- `{blocker}`.")
    lines.extend(
        [
            "",
            "## Guardrails",
            "",
            "- No toy or synthetic boxes were used as detector output.",
            "- No full-val run, retraining, effect-label generation, frozen-policy execution, threshold tuning, or policy change was attempted.",
            "- Stage10 main table and Stage18I supplement evidence remain unchanged.",
            "",
            "## Outputs",
            "",
        ]
    )
    for key, value in report["outputs"].items():
        lines.append(f"- `{key}`: `{value}`")
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_check(args: argparse.Namespace) -> dict[str, Any]:
    cases = load_cases(args.case_limit)
    consumer_check = inspect_real_consumer()
    real_consumer_available = bool(consumer_check["real_consumer_available"])

    if real_consumer_available:
        stop_reason = "real_detector_consumer_discovered_runtime_adapter_required"
        downstream_ladder_level = "D1_plus_real_consumer_discovered_not_executed"
        status = "real_consumer_discovered_but_no_box_runtime_executed"
    else:
        stop_reason = "real_detector_consumer_not_materialized"
        downstream_ladder_level = "D1_plus_consumer_blocker"
        status = "real_detector_consumer_not_materialized"

    case_rows = make_case_rows(cases, status)
    write_csv(CASE_CSV, case_rows)

    report = {
        "schema_version": "calibguard.stage20c0_pointpainting_detector_consumer.v1",
        "stage": "stage20c0_pointpainting_detector_consumer_check",
        "ready": False,
        "downstream_ladder_level": downstream_ladder_level,
        "d2_ready": False,
        "d3_ready": False,
        "d4_ready": False,
        "d5_ready": False,
        "stop_reason": stop_reason,
        "case_count": len(cases),
        "conditions": CONDITIONS,
        "real_detector_consumer_available": real_consumer_available,
        "prediction_boxes_materialized": False,
        "same_T_repeat_stable": False,
        "T_perturb_output_changed": False,
        "output_shift_exceeds_repeat_noise": False,
        "consumer_check": consumer_check,
        "stage20b_report": file_state(STAGE20B_REPORT),
        "stage20b_ladder": file_state(STAGE20B_LADDER),
        "dependency_install_attempted": False,
        "dependencies_installed": False,
        "dependency_install_skipped_reason": (
            "missing trained PointPainting detector consumer is not a pip dependency"
            if not real_consumer_available
            else "runtime adapter not executed in this bounded check"
        ),
        "allow_dependency_install": bool(args.allow_dependency_install),
        "base_calibguard_environment_modified": False,
        "isolated_candidate_environment_required": True,
        "policy_changed": False,
        "threshold_retuned": False,
        "stage10_main_table_changed": False,
        "stage18i_supplement_evidence_changed": False,
        "full_transfer_attempted": False,
        "full_val_run_attempted": False,
        "retraining_attempted": False,
        "effect_labels_generated": False,
        "frozen_policy_executed": False,
        "toy_or_synthetic_boxes_used": False,
        "diagnostic_boxes_used_as_d2": False,
        "blocked_successor_label_if_d2_ready": "stage20c1_metric_label_pilot",
        "claim_boundary": {
            "d1_plus_consumer_blocker_is_not_d2_output_sensitivity": True,
            "pointpainting_feature_signature_is_not_detection_output": True,
            "reference_detectors_without_painted_feature_consumption_do_not_count": True,
            "do_not_claim_cross_detector_generalization_established": True,
            "stage10_main_result_remains_frozen": True,
            "stage18i_remains_supplement_level": True,
        },
        "outputs": {
            "report": rel(REPORT_JSON),
            "case_table": rel(CASE_CSV),
            "audit_md": rel(AUDIT_MD),
        },
    }
    write_json(REPORT_JSON, report)
    write_audit_md(report)
    return report


def main() -> None:
    report = run_check(parse_args())
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "downstream_ladder_level": report["downstream_ladder_level"],
                "d2_ready": report["d2_ready"],
                "stop_reason": report["stop_reason"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
