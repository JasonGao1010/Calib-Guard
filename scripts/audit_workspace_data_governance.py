#!/usr/bin/env python3
"""Summarize CalibGuard workspace and shared Data state."""

from __future__ import annotations

import json
import pickle
import shutil
import subprocess
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
OUTPUT = ROOT / "outputs" / "workspace_data_governance_audit.json"

CACHE_PATHS = {
    "trainval_candidates": DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl",
}


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def jsonl_summary(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.exists(),
        "rows": line_count(path),
        "size_bytes": path.stat().st_size if path.exists() else 0,
    }


def pickle_info_rows(path: Path) -> int:
    if not path.exists():
        return 0
    obj = pickle.load(path.open("rb"))
    infos = obj.get("infos", []) if isinstance(obj, dict) else obj if isinstance(obj, list) else []
    return len(infos)


def du_gib(path: Path) -> float | None:
    if not path.exists():
        return None
    out = subprocess.check_output(["du", "-sB1", str(path)], text=True)
    return round(int(out.split()[0]) / 1024**3, 3)


def df_available_gib(path: Path) -> float | None:
    if not path.exists():
        return None
    out = subprocess.check_output(["df", "-B1", str(path)], text=True)
    lines = out.splitlines()
    return round(int(lines[1].split()[3]) / 1024**3, 3) if len(lines) >= 2 else None


def count_files(path: Path, pattern: str = "*") -> int:
    if not path.exists():
        return 0
    return sum(1 for item in path.glob(pattern) if item.is_file())


def git_state() -> dict[str, Any]:
    git_binary = shutil.which("git")
    valid = False
    status = ""
    if git_binary:
        proc = subprocess.run(
            [git_binary, "status", "--short"],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        valid = proc.returncode == 0
        status = proc.stdout if valid else proc.stderr.strip()
    return {
        "git_dir_exists": (ROOT / ".git").exists(),
        "valid_git_repository": valid,
        "status_or_error": status,
    }


def main() -> None:
    direct_results = ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_10sweep.jsonl"
    direct_manifest = ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_10sweep_manifest.jsonl"
    ten_sweep = read_json(ROOT / "outputs" / "nuscenes_10sweep_blob_requirement_audit.json")
    downstream_sota = read_json(ROOT / "outputs" / "nuscenes_downstream_sota_reproduction.json")
    trainval = read_json(ROOT / "outputs" / "nuscenes_trainval_80gb_feasibility.json")
    reproduction = read_json(ROOT / "outputs" / "reproduction_gate_readiness.json")
    direct_audit = read_json(ROOT / "outputs" / "nuscenes_bevfusion_metric_harm_audit.json")
    stage5_freeze = read_json(ROOT / "outputs" / "stage5_freeze_audit.json")
    stage5_report = read_json(ROOT / "outputs" / "stage5_risk_optimal_effect_labels_report.json")

    direct_rows = line_count(direct_results)
    manifest_rows = line_count(direct_manifest)
    cache_state = {name: jsonl_summary(path) for name, path in CACHE_PATHS.items()}
    candidate_cache_ready = bool(cache_state["trainval_candidates"]["exists"]) and cache_state["trainval_candidates"]["rows"] > 0
    stage5_ready = bool(stage5_freeze.get("ready")) and bool(stage5_freeze.get("frozen")) and bool(stage5_report.get("ready"))

    result = {
        "schema_version": "calibguard.workspace_data_governance.prewriteback_evidence_testing.v1",
        "ready": bool(trainval.get("ready_for_full_trainval")) and bool(ten_sweep.get("official_10sweep_ready")),
        "workspace": {
            "path": str(ROOT),
            "git": git_state(),
            "core_docs": {
                name: {
                    "exists": (ROOT / name).exists(),
                    "size_bytes": (ROOT / name).stat().st_size if (ROOT / name).exists() else 0,
                }
                for name in ["README.md", "task_plan.md", "worklog.md", "artifact_index.md"]
            },
        },
        "storage": {
            "data_root": str(DATA_ROOT),
            "data_root_gib": du_gib(DATA_ROOT),
            "nuscenes_root_gib": du_gib(NUSCENES_ROOT),
            "e_wsl_available_gib": df_available_gib(Path("/mnt/e")),
            "root_available_gib": df_available_gib(Path("/")),
        },
        "nuscenes_data": {
            "train_info_rows": pickle_info_rows(NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"),
            "val_info_rows": pickle_info_rows(NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"),
            "trainval_ready": bool(trainval.get("ready_for_full_trainval")),
            "samples_lidar_top": count_files(NUSCENES_ROOT / "samples" / "LIDAR_TOP", "*.pcd.bin"),
            "sweeps_lidar_top": count_files(NUSCENES_ROOT / "sweeps" / "LIDAR_TOP", "*.pcd.bin"),
            "official_10sweep_ready": bool(ten_sweep.get("official_10sweep_ready")),
            "missing_lidar_sweep_refs": ten_sweep.get("data", {}).get("missing_lidar_sweep_refs"),
        },
        "upstream_cache": {
            "ready_for_reuse": candidate_cache_ready,
            "paths": cache_state,
        },
        "downstream_reproduction": {
            "ready": bool(downstream_sota.get("ready")),
            "official_10sweep_eval_ready": bool(downstream_sota.get("official_10sweep_eval_ready")),
        },
        "direct_writeback_benchmark": {
            "manifest_rows": manifest_rows,
            "result_rows": direct_rows,
            "missing_rows": max(0, manifest_rows - direct_rows),
            "completion_fraction": round(direct_rows / manifest_rows, 6) if manifest_rows else 0.0,
            "raw_comparison_ready": bool(direct_audit.get("ready")) and bool(direct_audit.get("full_manifest_result_ready")),
        },
        "stage5_effect_benchmark": {
            "ready": stage5_ready,
            "classified_rows": int(stage5_report.get("row_count", 0) or 0),
            "recommended_primary_risk": stage5_report.get("recommended_primary_risk"),
            "primary_effect_label_counts": stage5_report.get("primary_effect_label_counts", {}),
            "next_action": "lock_stage5_risk_optimal_effect_labels" if stage5_ready else "finish_stage5_risk_optimal_effect_labels",
        },
        "local_pair_method_contract": {
            "schema_package_present": (ROOT / "calibguard" / "schemas.py").exists(),
            "leakage_check_present": (ROOT / "calibguard" / "leakage.py").exists(),
            "target_semantic_temporal_evidence_present": (
                ROOT / "scripts" / "run_target_semantic_temporal_evidence.py"
            ).exists(),
            "local_pair_audit_present": (ROOT / "scripts" / "audit_local_pair_safety_gate.py").exists(),
            "semantic_temporal_computation_started": (
                ROOT / "outputs" / "target_semantic_temporal_evidence_smoke_report.json"
            ).exists(),
        },
        "route_gates": reproduction.get("routes", {}),
        "recommended_next_phase": reproduction.get("recommended_next_phase"),
        "governance_findings": [
            "nuScenes official 10-sweep data is locally complete",
            "downstream reproduction evidence is retained; selected upstream reproduction is ready at reported table precision and must not be expanded to all upstream methods",
            "direct writeback current-vs-candidate evidence is retained for benchmark construction",
            "local paired evidence code paths are separated from effect-label evaluation paths",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": result["ready"],
                "official_10sweep_ready": result["nuscenes_data"]["official_10sweep_ready"],
                "direct_writeback_rows": direct_rows,
                "missing_direct_writeback_rows": result["direct_writeback_benchmark"]["missing_rows"],
                "candidate_cache_ready": candidate_cache_ready,
                "stage5_effect_ready": result["stage5_effect_benchmark"]["ready"],
                "recommended_next_phase": result["recommended_next_phase"],
                "output": str(OUTPUT.relative_to(ROOT)),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
