#!/usr/bin/env python3
"""Preflight a second camera-sensitive downstream evaluation route."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

DOWNSTREAM = OUTPUTS / "nuscenes_downstream_sota_reproduction.json"
STAGE12_3 = OUTPUTS / "stage12_3_i2pnet_transfer_report.json"

REPORT = OUTPUTS / "stage12_4_second_downstream_preflight.json"
TABLE = OUTPUTS / "stage12_4_second_downstream_preflight_table.csv"
AUDIT_MD = OUTPUTS / "stage12_4_second_downstream_preflight_audit.md"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def path_state(block: dict[str, Any], *keys: str) -> bool:
    value: Any = block
    for key in keys:
        if not isinstance(value, dict):
            return False
        value = value.get(key)
    if isinstance(value, dict):
        return bool(value.get("exists"))
    return bool(value)


def main() -> None:
    downstream = read_json(DOWNSTREAM)
    stage12_3 = read_json(STAGE12_3)
    evidence = downstream.get("evidence") or {}
    bevfusion = evidence.get("openpcdet_bevfusion") or {}
    transfusion = evidence.get("openpcdet_transfusion_lidar") or {}
    mv2d = evidence.get("primary_mv2d") or {}
    sparselif = evidence.get("sparselif") or {}

    routes = [
        {
            "route": "OpenPCDet-BEVFusion",
            "camera_sensitive": True,
            "role": "primary_existing_evaluation_axis",
            "repo_ready": path_state(bevfusion, "repo"),
            "checkpoint_ready": path_state(bevfusion, "checkpoint"),
            "metrics_ready": path_state(bevfusion, "official_10sweep_metrics"),
            "runnable_as_second_axis": False,
            "status": "primary_not_second_axis",
            "note": "Already used as the main BEVFusion-R0 evaluation route.",
        },
        {
            "route": "OpenPCDet-TransFusion-Lidar",
            "camera_sensitive": False,
            "role": "downstream_reproduction_foundation",
            "repo_ready": path_state(transfusion, "repo"),
            "checkpoint_ready": path_state(transfusion, "checkpoint"),
            "metrics_ready": path_state(transfusion, "official_10sweep_metrics"),
            "runnable_as_second_axis": False,
            "status": "not_camera_sensitive",
            "note": "LiDAR-only reproduction is useful, but it cannot validate LiDAR-camera writeback sensitivity.",
        },
        {
            "route": "MV2D",
            "camera_sensitive": True,
            "role": "candidate_second_axis",
            "repo_ready": path_state(mv2d, "repo"),
            "checkpoint_ready": path_state(mv2d, "data_checkpoint"),
            "metrics_ready": False,
            "runnable_as_second_axis": False,
            "status": "blocked_missing_repo_or_runtime",
            "note": str(mv2d.get("runtime_boundary") or "MV2D repo/config not ready in this workspace."),
        },
        {
            "route": "SparseLIF",
            "camera_sensitive": True,
            "role": "candidate_second_axis",
            "repo_ready": path_state(sparselif),
            "checkpoint_ready": False,
            "metrics_ready": False,
            "runnable_as_second_axis": False,
            "status": "blocked_missing_repo",
            "note": "Not reproduced locally.",
        },
    ]
    write_csv(TABLE, routes)

    second_camera_ready = any(
        row["camera_sensitive"] and row["role"] == "candidate_second_axis" and row["runnable_as_second_axis"]
        for row in routes
    )
    residual_gap_recorded = not second_camera_ready
    report = {
        "schema_version": "calibguard.stage12_4_second_downstream_preflight.v1",
        "ready": True,
        "stage": "stage12_4_second_camera_sensitive_downstream_preflight",
        "inputs": {
            "downstream_reproduction": rel(DOWNSTREAM),
            "stage12_3_i2pnet_transfer": rel(STAGE12_3),
        },
        "outputs": {
            "report": rel(REPORT),
            "table": rel(TABLE),
            "audit_md": rel(AUDIT_MD),
        },
        "route_table": routes,
        "stage12_4_checks": {
            "downstream_reproduction_ready": bool(downstream.get("ready")),
            "bevfusion_primary_ready": path_state(bevfusion, "official_10sweep_metrics"),
            "transfusion_lidar_ready_but_not_camera_sensitive": path_state(transfusion, "official_10sweep_metrics")
            and not second_camera_ready,
            "mv2d_checkpoint_present": path_state(mv2d, "data_checkpoint"),
            "mv2d_repo_ready": path_state(mv2d, "repo"),
            "second_camera_sensitive_downstream_ready": second_camera_ready,
            "residual_gap_recorded": residual_gap_recorded,
            "stage12_3_preflight_available": bool(stage12_3.get("ready")),
        },
        "claim_boundary": {
            "transfusion_lidar_is_not_writeback_generalization_evidence": True,
            "second_camera_sensitive_axis_supported": second_camera_ready,
            "residual_downstream_gap": residual_gap_recorded,
            "do_not_claim_cross_detector_writeback_generalization": residual_gap_recorded,
        },
        "research_judgment": (
            "The workspace has a second downstream reproduction path, but it is LiDAR-only. "
            "A second camera-sensitive writeback evaluation remains a residual CVPR gap."
        ),
        "status_note": "stage12_5_statistical_reliability",
        "failures": [],
    }
    write_json(REPORT, report)
    AUDIT_MD.write_text(
        "\n".join(
            [
                "# Stage 12.4 second downstream preflight",
                "",
                "## Result",
                "",
                f"- Second camera-sensitive downstream ready: {second_camera_ready}.",
                "- TransFusion-Lidar remains reproduction evidence, not writeback-generalization evidence.",
                "- MV2D has a checkpoint but is not runnable in the current workspace state.",
                "",
                "## Boundary",
                "",
                "- Do not claim cross-detector writeback generalization from a LiDAR-only model.",
                "- Keep this as a residual gap unless a second camera-sensitive route is materialized.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps({"ready": True, "second_camera_sensitive_downstream_ready": second_camera_ready}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
