#!/usr/bin/env python3
"""Audit whether the workspace stays lean around the active route."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "workspace_hygiene_audit.json"

CORE_FILES = [
    "README.md",
    "task_plan.md",
    "artifact_index.md",
    "worklog.md",
    "docs/README.md",
    "docs/nuscenes_route.md",
]

ALLOWED_ROOT_ENTRIES = {
    ".git",
    ".gitignore",
    ".venvs",
    ".vscode",
    "README.md",
    "artifact_index.md",
    "calibguard",
    "docs",
    "external",
    "outputs",
    "scripts",
    "task_plan.md",
    "worklog.md",
}

REQUIRED_GITIGNORE_ENTRIES = [
    ".venvs/",
    ".vscode/",
    "__pycache__/",
    "*.py[cod]",
    "*.bak",
    "*.log",
    "outputs/",
    "external/",
]

CANONICAL_OUTPUTS = [
    "outputs/opening_readiness.json",
    "outputs/reproduction_gate_readiness.json",
    "outputs/workspace_consistency_audit.json",
    "outputs/local_pair_workspace_readiness.json",
    "outputs/workspace_data_governance_audit.json",
    "outputs/nuscenes_trainval_80gb_feasibility.json",
    "outputs/nuscenes_10sweep_blob_requirement_audit.json",
    "outputs/nuscenes_upstream_sota_reproduction.json",
    "outputs/bevcalib_nuscenes_official_eval_smoke.json",
    "outputs/bevcalib_nuscenes_official_eval_full_b1_seed20260606.json",
    "outputs/bevcalib_nuscenes_paper_reproduction_comparison.json",
    "outputs/i2pnet_nuscenes_split_report.json",
    "outputs/nuscenes_downstream_sota_reproduction.json",
    "outputs/nuscenes_bevfusion_metric_harm_audit.json",
    "outputs/nuscenes_direct_pairing_no_calibguard_summary.json",
    "outputs/stage4_freeze_audit.json",
    "outputs/stage5_freeze_audit.json",
    "outputs/stage6_prewriteback_boundary_audit.json",
    "outputs/stage0_7_cleanliness_audit.json",
    "outputs/stage7_semantic_regions_freeze_audit.json",
    "outputs/stage8_temporal_window_freeze_audit.json",
    "outputs/stage8_cleanliness_audit.json",
    "outputs/stage5_risk_optimal_effect_labels.jsonl",
    "outputs/stage5_risk_optimal_effect_labels_report.json",
    "outputs/temporal_window_readiness.json",
    "outputs/semantic_model_cache_readiness.json",
    "outputs/semantic_segmentation_quality_audit.json",
    "outputs/semantic_segmentation_quality_audit_ordinary_256.json",
    "outputs/target_semantic_temporal_evidence_smoke.jsonl",
    "outputs/target_semantic_temporal_evidence_smoke_report.json",
    "outputs/target_semantic_temporal_safety_audit_smoke.json",
    "outputs/target_semantic_temporal_pairwise_audit_smoke.json",
    "outputs/target_semantic_temporal_evidence_ordinary_2048.jsonl",
    "outputs/target_semantic_temporal_evidence_ordinary_2048_report.json",
    "outputs/target_semantic_temporal_safety_audit_ordinary_2048.json",
    "outputs/pre_stage10_evidence_failure_audit.json",
    "outputs/stage10_trihead_policy_tuning.json",
    "outputs/stage10_trihead_policy_decisions_ordinary_2048.jsonl",
    "outputs/readme_visualization_integrity_audit.json",
]

RETIRED_OUTPUT_PATTERNS = [
    "*point_reliability*",
    "*positive_gain*",
    "*semantic_weight*",
    "*ratiofix*",
    "*semantic_only*",
    "*ordinary_4096*",
    "*debug4*",
]

RETIRED_SCRIPT_NAMES = {
    "compare_stage9_gain_variants.py",
    "diagnose_stage9_positive_gain_transfer.py",
    "run_depth_anything_v2_smoke.py",
}


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def iter_files(path: Path) -> Iterable[Path]:
    if not path.exists():
        return []
    if path.is_file():
        return [path]
    return (item for item in path.rglob("*") if item.is_file())


def tree_stats(path: Path) -> dict[str, int | str | bool]:
    files = list(iter_files(path))
    return {
        "path": rel(path) if path.exists() else str(path),
        "exists": path.exists(),
        "file_count": len(files),
        "size_bytes": sum(item.stat().st_size for item in files),
    }


def valid_json_or_jsonl(path: Path) -> bool:
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    json.loads(line)
        return True
    json.loads(path.read_text(encoding="utf-8"))
    return True


def main() -> None:
    gitignore_text = (ROOT / ".gitignore").read_text(encoding="utf-8") if (ROOT / ".gitignore").exists() else ""
    missing_gitignore_entries = [
        entry for entry in REQUIRED_GITIGNORE_ENTRIES
        if entry not in gitignore_text
    ]

    missing_core_files = [
        path for path in CORE_FILES
        if not (ROOT / path).exists() or (ROOT / path).stat().st_size == 0
    ]
    unexpected_root_entries = [
        item.name for item in ROOT.iterdir()
        if item.name not in ALLOWED_ROOT_ENTRIES
    ]

    canonical_output_status: dict[str, dict[str, object]] = {}
    invalid_outputs: list[str] = []
    missing_canonical_outputs: list[str] = []
    for item in CANONICAL_OUTPUTS:
        path = ROOT / item
        status = {"exists": path.exists(), "valid_json": False}
        if not path.exists():
            missing_canonical_outputs.append(item)
        if path.exists():
            try:
                status["valid_json"] = valid_json_or_jsonl(path)
            except (json.JSONDecodeError, OSError) as exc:
                status["error"] = str(exc)
                invalid_outputs.append(item)
        canonical_output_status[item] = status

    generated_dirs = [
        ROOT / "outputs",
        ROOT / "external",
        ROOT / "scripts" / "__pycache__",
        ROOT / "calibguard" / "__pycache__",
        ROOT / "calibguard" / "prewriteback" / "__pycache__",
    ]
    cleanup_candidates = [
        rel(path) for path in generated_dirs
        if path.exists() and (path.name == "__pycache__" or path.name in {".vscode"})
    ]
    output_chunk_dirs = [
        rel(path) for path in (ROOT / "outputs").glob("*chunks")
        if path.is_dir()
    ]
    output_backup_or_log_files = [
        rel(path)
        for path in (ROOT / "outputs").glob("*")
        if path.is_file() and path.suffix in {".bak", ".log", ".tmp"}
    ]
    retired_output_files = sorted(
        {
            rel(path)
            for pattern in RETIRED_OUTPUT_PATTERNS
            for path in (ROOT / "outputs").glob(pattern)
            if path.is_file()
        }
    )
    retired_output_dirs = sorted(
        {
            rel(path)
            for pattern in RETIRED_OUTPUT_PATTERNS
            for path in (ROOT / "outputs").glob(pattern)
            if path.is_dir()
        }
    )
    retired_scripts = sorted(
        rel(ROOT / "scripts" / name)
        for name in RETIRED_SCRIPT_NAMES
        if (ROOT / "scripts" / name).exists()
    )

    failures: list[str] = []
    failures.extend(f"missing gitignore entry: {entry}" for entry in missing_gitignore_entries)
    failures.extend(f"missing core file: {path}" for path in missing_core_files)
    failures.extend(f"unexpected root entry: {path}" for path in unexpected_root_entries)
    failures.extend(f"missing canonical current-route output: {path}" for path in missing_canonical_outputs)
    failures.extend(f"invalid canonical output: {path}" for path in invalid_outputs)
    failures.extend(f"retired weak-method output still present: {path}" for path in retired_output_files)
    failures.extend(f"retired weak-method output dir still present: {path}" for path in retired_output_dirs)
    failures.extend(f"retired weak-method script still present: {path}" for path in retired_scripts)

    result = {
        "schema_version": "calibguard.workspace_hygiene.v1",
        "ready": not failures,
        "core_files": CORE_FILES,
        "missing_core_files": missing_core_files,
        "gitignore_required_entries": REQUIRED_GITIGNORE_ENTRIES,
        "missing_gitignore_entries": missing_gitignore_entries,
        "unexpected_root_entries": unexpected_root_entries,
        "canonical_outputs": canonical_output_status,
        "missing_canonical_outputs": missing_canonical_outputs,
        "generated_tree_stats": [tree_stats(path) for path in generated_dirs],
        "output_root_file_count": len([path for path in (ROOT / "outputs").glob("*") if path.is_file()]),
        "output_chunk_dirs": output_chunk_dirs,
        "output_backup_or_log_files": output_backup_or_log_files,
        "retired_output_files": retired_output_files,
        "retired_output_dirs": retired_output_dirs,
        "retired_scripts": retired_scripts,
        "nonblocking_cleanup_candidates": cleanup_candidates,
        "cleanup_policy": "generated caches are ignored by git and can be removed later, but they are not evidence blockers",
        "failures": failures,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ready": result["ready"], "failures": failures}, indent=2, ensure_ascii=False))
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
