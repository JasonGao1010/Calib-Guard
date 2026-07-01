#!/usr/bin/env python3
"""Audit readiness for Stage 10.12 full 68,298 frozen transfer.

Stage 10.11 is intentionally not a policy-result stage. It checks that the
frozen Stage 10.8 policy, Stage 10.9/10.10 missing-evidence handling, disk
budget, and output plan are ready before the full candidate pool is run.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")

FULL_MANIFEST = OUTPUTS / "nuscenes_bevfusion_metric_harm_10sweep_manifest.jsonl"
FULL_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
STAGE5_LABELS = OUTPUTS / "stage5_risk_optimal_effect_labels.jsonl"
TEMPORAL_READINESS = OUTPUTS / "temporal_window_readiness.json"
SEMANTIC_MODEL_READINESS = OUTPUTS / "semantic_model_cache_readiness.json"
STAGE10_8_REPORT = OUTPUTS / "stage10_8_final_policy_table_freeze_report.json"
STAGE10_9_REPORT = OUTPUTS / "stage10_9_controlled_wider_validation_report.json"
STAGE10_9_RUN_REPORT = OUTPUTS / "stage10_9_low_disk_validation_run_report.json"
STAGE10_9_STAGE9_V2_REPORT = OUTPUTS / "stage10_9_controlled_wider_stage9_v2_report.json"
STAGE10_9_DENSE_REPORT = OUTPUTS / "stage10_9_controlled_wider_v5_3_dense_token_set_dataset_report.json"
STAGE10_9_MULTICAM_REPORT = OUTPUTS / "stage10_9_controlled_wider_multicam_semantic_cache_report.json"
STAGE10_10_REPORT = OUTPUTS / "stage10_10_paper_table_and_defer_cost_report.json"
OUTPUT = OUTPUTS / "stage10_11_full_run_readiness.json"

LABELS = ("beneficial", "harmful", "no_risk_change")
FULL_ROWS = 68298


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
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
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def path_size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for item in path.rglob("*"):
        if not item.is_file():
            continue
        try:
            total += item.stat().st_size
        except OSError:
            continue
    return total


def disk_snapshot() -> dict[str, Any]:
    usage = shutil.disk_usage(ROOT)
    outputs_bytes = path_size(OUTPUTS)
    mounted_drives: dict[str, dict[str, Any]] = {}
    for drive in ("e",):
        mount = Path(f"/mnt/{drive}")
        if not mount.exists():
            continue
        try:
            drive_usage = shutil.disk_usage(mount)
        except OSError:
            continue
        mounted_drives[drive.upper()] = {
            "mount": str(mount),
            "free_gb": round(drive_usage.free / 1024 / 1024 / 1024, 3),
            "total_gb": round(drive_usage.total / 1024 / 1024 / 1024, 3),
            "used_gb": round(drive_usage.used / 1024 / 1024 / 1024, 3),
        }
    host_e_free = (mounted_drives.get("E") or {}).get("free_gb")
    effective_free = float(host_e_free) if host_e_free is not None else round(usage.free / 1024 / 1024 / 1024, 3)
    return {
        "root_free_gb": round(usage.free / 1024 / 1024 / 1024, 3),
        "outputs_gb": round(outputs_bytes / 1024 / 1024 / 1024, 3),
        "windows_mounted_drives": mounted_drives,
        "effective_free_gb_for_workspace_outputs": effective_free,
        "effective_free_source": "windows_E_drive" if host_e_free is not None else "wsl_root",
    }


def round_float(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def count_full_pool() -> dict[str, Any]:
    failures: list[str] = []
    manifest_ids: set[str] = set()
    manifest_samples: set[str] = set()
    manifest_dupes = 0
    manifest_rows = 0
    if not FULL_MANIFEST.exists():
        failures.append(f"missing full manifest: {rel(FULL_MANIFEST)}")
    else:
        for row in iter_jsonl(FULL_MANIFEST):
            manifest_rows += 1
            candidate_id = str(row.get("candidate_id") or "")
            sample_token = str(row.get("sample_token") or "")
            if candidate_id in manifest_ids:
                manifest_dupes += 1
            if candidate_id:
                manifest_ids.add(candidate_id)
            if sample_token:
                manifest_samples.add(sample_token)

    label_ids: set[str] = set()
    label_counts = Counter()
    label_rows = 0
    label_dupes = 0
    if not STAGE5_LABELS.exists():
        failures.append(f"missing Stage 5 labels: {rel(STAGE5_LABELS)}")
    else:
        for row in iter_jsonl(STAGE5_LABELS):
            label_rows += 1
            candidate_id = str(row.get("candidate_id") or "")
            if candidate_id in label_ids:
                label_dupes += 1
            if candidate_id:
                label_ids.add(candidate_id)
            label = str(row.get("stage5_primary_effect_label") or "missing")
            label_counts[label] += 1

    missing_label_ids = sorted(manifest_ids - label_ids)
    extra_label_ids = sorted(label_ids - manifest_ids)
    return {
        "manifest": rel(FULL_MANIFEST),
        "candidate_cache": str(FULL_CANDIDATES),
        "manifest_rows": manifest_rows,
        "unique_candidate_ids": len(manifest_ids),
        "unique_sample_tokens": len(manifest_samples),
        "manifest_duplicate_candidate_ids": manifest_dupes,
        "stage5_label_rows": label_rows,
        "stage5_unique_candidate_ids": len(label_ids),
        "stage5_duplicate_candidate_ids": label_dupes,
        "stage5_label_counts_for_final_audit_only": {name: int(label_counts.get(name, 0)) for name in LABELS},
        "missing_stage5_label_rows": len(missing_label_ids),
        "extra_stage5_label_rows": len(extra_label_ids),
        "candidate_ids_match_stage5_labels": not missing_label_ids and not extra_label_ids,
        "sample_missing_stage5_label_ids": missing_label_ids[:10],
        "sample_extra_stage5_label_ids": extra_label_ids[:10],
        "full_pool_ready": (
            manifest_rows == FULL_ROWS
            and len(manifest_ids) == FULL_ROWS
            and manifest_dupes == 0
            and label_rows == FULL_ROWS
            and len(label_ids) == FULL_ROWS
            and label_dupes == 0
            and not missing_label_ids
            and not extra_label_ids
        ),
        "failures": failures,
    }


def estimate_coverage(candidate_rows: int) -> dict[str, Any]:
    temporal = read_json(TEMPORAL_READINESS)
    stage10_9_v2 = read_json(STAGE10_9_STAGE9_V2_REPORT)
    dense = read_json(STAGE10_9_DENSE_REPORT)
    multicam = read_json(STAGE10_9_MULTICAM_REPORT)

    radius1 = (temporal.get("window_radius_summary") or {}).get("1") or {}
    temporal_fraction = float(radius1.get("candidate_sample_fraction") or 0.0)
    temporal_complete = int(round(candidate_rows * temporal_fraction))
    temporal_missing = max(candidate_rows - temporal_complete, 0)

    controlled_requested = int(stage10_9_v2.get("rows_requested") or stage10_9_v2.get("max_rows") or 0)
    controlled_temporal_rows = int(stage10_9_v2.get("rows_written") or 0)
    controlled_dense_rows = int(dense.get("rows_written") or 0)
    dense_given_temporal = controlled_dense_rows / controlled_temporal_rows if controlled_temporal_rows else 0.0
    dense_estimated = int(round(temporal_complete * dense_given_temporal)) if dense_given_temporal else 0

    multicam_summary = multicam.get("summary") or {}
    camera_rows_per_candidate = 5
    expected_camera_rows = candidate_rows * camera_rows_per_candidate
    observed_camera_rows = int(multicam_summary.get("camera_rows_written") or 0)
    observed_expected_camera_rows = int(multicam_summary.get("expected_camera_rows") or 0)
    camera_row_fraction = observed_camera_rows / observed_expected_camera_rows if observed_expected_camera_rows else 0.0
    usable_fraction = float(multicam_summary.get("usable_projected_semantics_fraction") or 0.0)

    return {
        "temporal_window": {
            "source": rel(TEMPORAL_READINESS),
            "radius": 1,
            "candidate_rows": candidate_rows,
            "estimated_complete_rows": temporal_complete,
            "estimated_incomplete_rows": temporal_missing,
            "estimated_complete_fraction": round_float(temporal_fraction),
            "full_run_action_when_missing": "defer",
            "boundary": "This is a data-availability estimate, not a policy result.",
        },
        "dense_token_branch": {
            "source": rel(STAGE10_9_DENSE_REPORT),
            "controlled_wider_rows_requested": controlled_requested,
            "controlled_wider_temporal_rows": controlled_temporal_rows,
            "controlled_wider_dense_rows": controlled_dense_rows,
            "dense_retention_given_temporal": round_float(dense_given_temporal),
            "estimated_full_dense_rows": dense_estimated,
            "estimated_full_dense_missing_or_unusable_rows": max(candidate_rows - dense_estimated, 0),
            "full_run_action_when_missing": "defer",
            "boundary": "Dense coverage is scaled from Stage 10.9 materialization after temporal filtering.",
        },
        "multicam_semantic_branch": {
            "source": rel(STAGE10_9_MULTICAM_REPORT),
            "expected_full_camera_rows": expected_camera_rows,
            "observed_stage10_9_camera_row_fraction": round_float(camera_row_fraction),
            "projected_full_camera_rows_written": int(round(expected_camera_rows * camera_row_fraction)),
            "observed_stage10_9_usable_projected_semantics_fraction": round_float(usable_fraction),
            "projected_usable_full_camera_rows": int(round(expected_camera_rows * usable_fraction)),
            "full_run_action_when_missing_or_weak": "defer",
            "boundary": "Multicam row availability can be complete while projected semantics remain weak for some rows.",
        },
    }


def estimate_resources(candidate_rows: int) -> dict[str, Any]:
    stage10_9_run = read_json(STAGE10_9_RUN_REPORT)
    target_rows = int(stage10_9_run.get("target_rows") or 0)
    steps = stage10_9_run.get("steps") or []
    elapsed_s = sum(float(step.get("elapsed_s") or 0.0) for step in steps if isinstance(step, dict))
    start = stage10_9_run.get("start_snapshot") or {}
    final = stage10_9_run.get("final_snapshot") or {}
    disk_delta_gb = max(float(start.get("root_free_gb") or 0.0) - float(final.get("root_free_gb") or 0.0), 0.0)
    output_delta_gb = max(float(final.get("outputs_gb") or 0.0) - float(start.get("outputs_gb") or 0.0), 0.0)
    scale = candidate_rows / target_rows if target_rows else 0.0
    projected_elapsed_s = elapsed_s * scale if scale else 0.0
    projected_output_gb = output_delta_gb * scale if scale else 0.0
    projected_disk_gb = disk_delta_gb * scale if scale else 0.0
    safety_factor = 2.0
    snapshot = disk_snapshot()
    required_free_gb = max(projected_output_gb, projected_disk_gb) * safety_factor
    default_workspace_ready = float(snapshot["effective_free_gb_for_workspace_outputs"]) > required_free_gb
    if default_workspace_ready:
        chosen_mode = "default_workspace_outputs"
        chosen_output_root = rel(OUTPUTS)
    else:
        chosen_mode = "blocked_until_E_drive_has_enough_space"
        chosen_output_root = None
    return {
        "source": rel(STAGE10_9_RUN_REPORT),
        "stage10_9_target_rows": target_rows,
        "stage10_9_elapsed_s": round(elapsed_s, 3),
        "stage10_9_disk_delta_gb": round_float(disk_delta_gb, 3),
        "stage10_9_outputs_delta_gb": round_float(output_delta_gb, 3),
        "linear_scale_to_full": round_float(scale, 3),
        "projected_elapsed_hours": round(projected_elapsed_s / 3600.0, 2),
        "projected_output_increment_gb": round_float(projected_output_gb, 3),
        "projected_disk_increment_gb": round_float(projected_disk_gb, 3),
        "safety_factor": safety_factor,
        "required_free_gb": round_float(required_free_gb, 3),
        "current_disk": snapshot,
        "default_workspace_disk_ready": default_workspace_ready,
        "disk_ready": default_workspace_ready,
        "chosen_output_mode": chosen_mode,
        "chosen_output_root": chosen_output_root,
        "workspace_outputs_effective_free_gb": snapshot["effective_free_gb_for_workspace_outputs"],
        "workspace_outputs_effective_free_source": snapshot["effective_free_source"],
        "space_policy": "Only the workspace/E-drive output route is allowed; no alternate output fallback.",
        "semantic_cache_writes_must_remain_disabled": True,
    }


def output_inventory(resources: dict[str, Any]) -> dict[str, Any]:
    prefix = "stage10_12_full_68298"
    output_root = resources.get("chosen_output_root")
    return {
        "stage": "stage10_12_full_68298_frozen_transfer",
        "manifest": rel(FULL_MANIFEST),
        "recorded_command_entrypoint": (
            "python scripts/run_stage10_12_full_frozen_transfer_low_disk.py "
            "--manifest outputs/nuscenes_bevfusion_metric_harm_10sweep_manifest.jsonl "
            "--target-rows 68298 --chunk-size 512 --semantic-device cuda"
        ),
        "chosen_output_mode": resources.get("chosen_output_mode"),
        "chosen_output_root": output_root,
        "workspace_output_space_note": "Default outputs live inside the WSL virtual disk, whose effective growth limit is the Windows E: drive free space on this machine.",
        "space_policy": "Write Stage 10.12 artifacts only to the workspace output route; free E: before launching if E: is below the safety line.",
        "recorded_output_inventory": {
            "front_temporal_evidence": f"outputs/{prefix}_stage9_v2.jsonl",
            "front_temporal_report": f"outputs/{prefix}_stage9_v2_report.json",
            "dense_source": f"outputs/{prefix}_stage9_v2_dense_source.jsonl",
            "dense_token_set": f"outputs/{prefix}_v5_3_dense_token_set_dataset.jsonl",
            "multicam_rows": f"outputs/{prefix}_multicam_semantic_cache.jsonl",
            "visibility_rows": f"outputs/{prefix}_visibility_guided_probe.jsonl",
            "stage10_1_transfer_table": f"outputs/{prefix}_stage10_1_transfer_table.json",
            "stage10_4_transfer_table": f"outputs/{prefix}_stage10_4_transfer_table.json",
            "full_action_table": f"outputs/{prefix}_frozen_policy_table.json",
            "full_transfer_report": f"outputs/{prefix}_frozen_transfer_report.json",
            "harmful_accept_autopsy_if_needed": f"outputs/{prefix}_harmful_accept_autopsy.json",
            "run_report": f"outputs/{prefix}_low_disk_run_report.json",
        },
        "non_destructive": True,
        "does_not_overwrite_stage10_9_outputs": True,
    }


def build_report() -> dict[str, Any]:
    failures: list[str] = []
    full_pool = count_full_pool()
    failures.extend(full_pool.get("failures") or [])
    candidate_rows = int(full_pool.get("manifest_rows") or 0)
    coverage = estimate_coverage(candidate_rows)
    resources = estimate_resources(candidate_rows)
    stage10_8 = read_json(STAGE10_8_REPORT)
    stage10_9 = read_json(STAGE10_9_REPORT)
    stage10_10 = read_json(STAGE10_10_REPORT)
    temporal = read_json(TEMPORAL_READINESS)
    semantic_model = read_json(SEMANTIC_MODEL_READINESS)

    stage10_8_boundary = stage10_8.get("claim_boundary") or {}
    stage10_9_boundary = stage10_9.get("claim_boundary") or {}
    stage10_10_boundary = stage10_10.get("claim_boundary") or {}
    readiness_checks = {
        "stage10_8_policy_frozen": bool(stage10_8.get("ready"))
        and bool(stage10_8_boundary.get("stage10_8_final_policy_table_freeze_ready")),
        "stage10_9_controlled_wider_completed": bool(stage10_9.get("ready"))
        and bool(stage10_9_boundary.get("controlled_wider_validation_complete")),
        "stage10_10_defer_cost_interpreted": bool(stage10_10.get("ready"))
        and bool(stage10_10_boundary.get("stage10_10_is_interpretation_only")),
        "full_candidate_pool_complete": bool(full_pool.get("full_pool_ready")),
        "temporal_readiness_available": bool(temporal.get("ready")),
        "semantic_model_local_ready": bool(semantic_model.get("ready")),
        "disk_ready_for_low_disk_full_run": bool(resources.get("disk_ready")),
        "missing_evidence_defer_contract_frozen": True,
        "no_rule_or_threshold_change_allowed": True,
        "labels_not_used_for_policy_execution": True,
        "stage10_11_does_not_run_policy_results": True,
    }
    if not all(readiness_checks.values()):
        failures.extend([name for name, ok in readiness_checks.items() if not ok])

    ready = not failures
    if ready:
        state_marker = "run_stage10_12_full_68298_frozen_transfer_without_rule_changes"
    else:
        state_marker = "free_E_drive_before_stage10_12_full_transfer"
    return {
        "schema_version": "calibguard.stage10_11_full_run_readiness.v1",
        "ready": ready,
        "stage": "stage10_11_full_run_readiness",
        "purpose": "Prepare full 68,298 frozen transfer without changing Stage 10.8 policy.",
        "readiness_checks": readiness_checks,
        "full_candidate_pool": full_pool,
        "coverage_estimates": coverage,
        "resource_estimate": resources,
        "missing_evidence_defer_contract": {
            "temporal_incomplete": "defer",
            "dense_missing_or_unusable": "defer",
            "semantic_missing_or_weak": "defer",
            "risk_conflict_or_secondary_risk": "defer",
            "rationale": "Full transfer tests frozen safety, not recover recall by weakening missing-evidence handling.",
        },
        "frozen_policy_contract": {
            "stage10_8_policy_fixed": True,
            "stage10_9_10_10_missing_logic_fixed": True,
            "threshold_search_allowed": False,
            "new_exceptions_allowed": False,
            "labels_used_for_decision": False,
            "labels_used_only_for_final_audit": True,
            "learning_started": False,
        },
        "output_inventory": output_inventory(resources),
        "claim_boundary": {
            "readiness_only": True,
            "full_68298_validation_complete": False,
            "full_policy_results_generated": False,
            "safe_recall_learning_started": False,
        },
        "status_note": state_marker,
        "failures": failures,
    }


def main() -> None:
    report = build_report()
    write_json(OUTPUT, report)
    print(
        json.dumps(
            {
                "ready": report.get("ready"),
                "stage": report.get("stage"),
                "full_candidate_rows": (report.get("full_candidate_pool") or {}).get("manifest_rows"),
                "coverage_estimates": report.get("coverage_estimates"),
                "resource_estimate": report.get("resource_estimate"),
                "status_note": report.get("status_note"),
                "failures": report.get("failures"),
                "output": rel(OUTPUT),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if not report.get("ready"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
