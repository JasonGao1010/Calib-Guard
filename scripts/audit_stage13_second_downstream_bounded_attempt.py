#!/usr/bin/env python3
"""Record the Stage 13 bounded attempt for a second camera-sensitive downstream."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

DEFAULT_DOWNSTREAM = OUTPUTS / "nuscenes_downstream_sota_reproduction.json"
DEFAULT_REPORT = OUTPUTS / "stage13_second_downstream_bounded_attempt.json"
DEFAULT_TABLE = OUTPUTS / "stage13_second_downstream_route_table.csv"
DEFAULT_AUDIT_MD = OUTPUTS / "stage13_second_downstream_bounded_attempt.md"
MV2D_OFFICIAL_REPO = "https://github.com/tusen-ai/MV2D"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def nested(block: dict[str, Any], *keys: str) -> Any:
    value: Any = block
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def exists_state(block: dict[str, Any], *keys: str) -> bool:
    value = nested(block, *keys)
    if isinstance(value, dict):
        return bool(value.get("exists"))
    return bool(value)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downstream", type=Path, default=DEFAULT_DOWNSTREAM)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--audit-md", type=Path, default=DEFAULT_AUDIT_MD)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    downstream = read_json(args.downstream)
    evidence = downstream.get("evidence") or {}
    bevfusion = evidence.get("openpcdet_bevfusion") or {}
    transfusion = evidence.get("openpcdet_transfusion_lidar") or {}
    mv2d = evidence.get("primary_mv2d") or {}

    mv2d_repo_ready = exists_state(mv2d, "repo")
    mv2d_config_ready = exists_state(mv2d, "config")
    mv2d_checkpoint_ready = exists_state(mv2d, "data_checkpoint")
    mv2d_runtime_boundary = str(
        mv2d.get("runtime_boundary")
        or "MV2D official repo/config/runtime is not ready in this workspace."
    )
    mv2d_runnable = mv2d_repo_ready and mv2d_config_ready and mv2d_checkpoint_ready and not mv2d_runtime_boundary

    routes = [
        {
            "route": "OpenPCDet-BEVFusion",
            "camera_sensitive": True,
            "role": "primary_existing_axis",
            "repo_ready": exists_state(bevfusion, "repo"),
            "checkpoint_ready": exists_state(bevfusion, "checkpoint"),
            "metric_ready": exists_state(bevfusion, "official_10sweep_metrics"),
            "counts_as_second_writeback_axis": False,
            "status": "primary_axis_not_second_axis",
            "boundary": "already used as the main downstream evaluation route",
        },
        {
            "route": "OpenPCDet-TransFusion-Lidar",
            "camera_sensitive": False,
            "role": "reproduction_foundation_only",
            "repo_ready": exists_state(transfusion, "repo"),
            "checkpoint_ready": exists_state(transfusion, "checkpoint"),
            "metric_ready": exists_state(transfusion, "official_10sweep_metrics"),
            "counts_as_second_writeback_axis": False,
            "status": "not_camera_sensitive",
            "boundary": "LiDAR-only results do not validate LiDAR-camera writeback sensitivity",
        },
        {
            "route": "MV2D",
            "camera_sensitive": True,
            "role": "candidate_second_axis",
            "repo_ready": mv2d_repo_ready,
            "checkpoint_ready": mv2d_checkpoint_ready,
            "metric_ready": False,
            "counts_as_second_writeback_axis": mv2d_runnable,
            "status": "bounded_blocker" if not mv2d_runnable else "candidate_runnable",
            "boundary": mv2d_runtime_boundary,
        },
    ]
    write_csv(args.table, routes)

    second_ready = any(
        row["camera_sensitive"] and row["counts_as_second_writeback_axis"] and row["metric_ready"]
        for row in routes
    )
    bounded_blocker = not second_ready
    report = {
        "schema_version": "calibguard.stage13_second_downstream_bounded_attempt.v1",
        "ready": True,
        "stage": "stage13_second_camera_sensitive_downstream_bounded_attempt",
        "inputs": {
            "downstream_reproduction": rel(args.downstream),
            "mv2d_official_repo": MV2D_OFFICIAL_REPO,
        },
        "outputs": {
            "report": rel(args.output),
            "route_table": rel(args.table),
            "audit_md": rel(args.audit_md),
        },
        "route_table": routes,
        "second_camera_sensitive_downstream_ready": second_ready,
        "bounded_blocker": bounded_blocker,
        "stage13_checks": {
            "bevfusion_primary_ready": exists_state(bevfusion, "official_10sweep_metrics"),
            "transfusion_lidar_ready_but_not_camera_sensitive": exists_state(
                transfusion, "official_10sweep_metrics"
            ),
            "transfusion_lidar_not_counted_as_writeback_generalization": True,
            "mv2d_checkpoint_present": mv2d_checkpoint_ready,
            "mv2d_repo_ready": mv2d_repo_ready,
            "mv2d_config_ready": mv2d_config_ready,
            "mv2d_runtime_bounded_blocker_recorded": bounded_blocker,
        },
        "claim_boundary": {
            "second_camera_sensitive_axis_supported": second_ready,
            "transfusion_lidar_is_not_writeback_generalization_evidence": True,
            "bounded_blocker": bounded_blocker,
            "do_not_claim_cross_detector_writeback_generalization": not second_ready,
            "mv2d_official_repo": MV2D_OFFICIAL_REPO,
        },
        "research_judgment": (
            "A second camera-sensitive downstream is still not runnable. "
            "TransFusion-Lidar remains useful reproduction foundation, but it is not "
            "writeback-generalization evidence because it is LiDAR-only."
        ),
        "status_note": (
            "materialize_mv2d_or_another_camera_sensitive_detector_before_cross_detector_claim"
            if not second_ready
            else "run_second_downstream_writeback_effect_labels"
        ),
        "blockers": [
            "mv2d_official_repo_or_cuda_runtime_not_ready"
        ]
        if bounded_blocker
        else [],
    }
    write_json(args.output, report)
    args.audit_md.write_text(
        "\n".join(
            [
                "# Stage 13 second downstream bounded attempt",
                "",
                "## Result",
                "",
                f"- Second camera-sensitive downstream ready: {second_ready}.",
                f"- MV2D official repo: {MV2D_OFFICIAL_REPO}.",
                f"- MV2D runtime boundary: {mv2d_runtime_boundary}.",
                "- TransFusion-Lidar is retained only as reproduction foundation.",
                "",
                "## Boundary",
                "",
                "- Do not count LiDAR-only results as camera-LiDAR writeback generalization evidence.",
                "- If MV2D cannot run on the local RTX 5080 stack, keep it as a bounded blocker.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "ready": True,
                "second_camera_sensitive_downstream_ready": second_ready,
                "bounded_blocker": bounded_blocker,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
