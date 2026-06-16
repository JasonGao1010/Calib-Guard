#!/usr/bin/env python3
"""Shared readiness checks for the semantic-temporal CalibGuard route."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

SEMANTIC_FUSION_NEXT = "tune_semantic_temporal_fusion_after_ordinary_2048"
CANONICAL_STAGE10_NEXT = "strengthen_canonical_semantic_temporal_beneficial_retention"
TEMPORAL_WINDOW_READINESS = ROOT / "outputs" / "temporal_window_readiness.json"
SMOKE_REPORT = ROOT / "outputs" / "target_semantic_temporal_evidence_smoke_report.json"
SMOKE_EVIDENCE = ROOT / "outputs" / "target_semantic_temporal_evidence_smoke.jsonl"
SMOKE_PAIRWISE_AUDIT = ROOT / "outputs" / "target_semantic_temporal_pairwise_audit_smoke.json"
SMOKE_SAFETY_AUDIT = ROOT / "outputs" / "target_semantic_temporal_safety_audit_smoke.json"
ORDINARY_REPORT = ROOT / "outputs" / "target_semantic_temporal_evidence_ordinary_2048_report.json"
ORDINARY_EVIDENCE = ROOT / "outputs" / "target_semantic_temporal_evidence_ordinary_2048.jsonl"
ORDINARY_SAFETY_AUDIT = ROOT / "outputs" / "target_semantic_temporal_safety_audit_ordinary_2048.json"
SEMANTIC_QUALITY_AUDIT = ROOT / "outputs" / "semantic_segmentation_quality_audit.json"
SEMANTIC_QUALITY_AUDIT_ORDINARY = ROOT / "outputs" / "semantic_segmentation_quality_audit_ordinary_256.json"
STAGE6_BOUNDARY_AUDIT = ROOT / "outputs" / "stage6_prewriteback_boundary_audit.json"
STAGE7_SEMANTIC_REGIONS_AUDIT = ROOT / "outputs" / "stage7_semantic_regions_freeze_audit.json"
STAGE8_TEMPORAL_WINDOW_AUDIT = ROOT / "outputs" / "stage8_temporal_window_freeze_audit.json"
STAGE8_CLEANLINESS_AUDIT = ROOT / "outputs" / "stage8_cleanliness_audit.json"
STAGE10_POLICY_TUNING = ROOT / "outputs" / "stage10_trihead_policy_tuning.json"
STAGE10_POLICY_DECISIONS = ROOT / "outputs" / "stage10_trihead_policy_decisions_ordinary_2048.jsonl"

ACTIVE_DOCS = [
    ROOT / "README.md",
    ROOT / "task_plan.md",
    ROOT / "artifact_index.md",
    ROOT / "worklog.md",
    ROOT / "docs" / "README.md",
    ROOT / "docs" / "nuscenes_route.md",
]

REQUIRED_CODE = [
    ROOT / "calibguard" / "schemas.py",
    ROOT / "calibguard" / "leakage.py",
    ROOT / "calibguard" / "policy.py",
    ROOT / "scripts" / "run_target_semantic_temporal_evidence.py",
    ROOT / "scripts" / "audit_local_pair_safety_gate.py",
    ROOT / "scripts" / "audit_semantic_segmentation_quality.py",
    ROOT / "scripts" / "audit_stage6_prewriteback_boundary.py",
    ROOT / "scripts" / "audit_stage0_7_cleanliness.py",
    ROOT / "scripts" / "audit_stage7_semantic_regions_freeze.py",
    ROOT / "scripts" / "audit_stage8_temporal_window_freeze.py",
    ROOT / "scripts" / "audit_stage8_cleanliness.py",
    ROOT / "scripts" / "audit_temporal_window_readiness.py",
    ROOT / "scripts" / "tune_stage10_trihead_policy.py",
    ROOT / "scripts" / "visualize_target_semantic_temporal_examples.py",
    ROOT / "scripts" / "visualize_readme_stage_real_scene_examples.py",
]

REQUIRED_DOC_PHRASES = {
    ROOT / "README.md": ["语义分割", "连续帧", "Gain / Hazard / Uncertainty", "accept / defer / reject"],
    ROOT / "task_plan.md": ["语义分割", "连续帧", "Gain / Hazard / Uncertainty"],
    ROOT / "docs" / "nuscenes_route.md": ["语义分割", "连续帧", "写回前"],
}

FORBIDDEN_DOC_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"strong-generalization",
        r"mini-transfer",
        r"keyframe-only",
        r"low(?:er)?-sweep",
        r"maxsweep1",
        r"Gate C",
        r"bridge\s*(?:complete|完成)",
        r"(?:完成|已完成).*bridge",
        r"zero-shot[^。\n]*(?:generalization|泛化)",
    ]
]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def gate_status(ok: bool, partial: bool = False) -> str:
    if ok:
        return "ready"
    if partial:
        return "partial"
    return "blocked"


def check_docs() -> dict[str, Any]:
    missing_docs: list[str] = []
    missing_phrases: dict[str, list[str]] = {}
    forbidden_hits: dict[str, list[str]] = {}
    for path in ACTIVE_DOCS:
        if not path.exists() or path.stat().st_size == 0:
            missing_docs.append(rel(path))
            continue
        text = path.read_text(encoding="utf-8")
        required = REQUIRED_DOC_PHRASES.get(path, [])
        misses = [phrase for phrase in required if phrase not in text]
        if misses:
            missing_phrases[rel(path)] = misses
        hits = [pattern.pattern for pattern in FORBIDDEN_DOC_PATTERNS if pattern.search(text)]
        if hits:
            forbidden_hits[rel(path)] = hits
    return {
        "ready": not missing_docs and not missing_phrases and not forbidden_hits,
        "active_docs": [rel(path) for path in ACTIVE_DOCS],
        "missing_docs": missing_docs,
        "missing_phrases": missing_phrases,
        "forbidden_hits": forbidden_hits,
    }


def check_code() -> dict[str, Any]:
    missing = [rel(path) for path in REQUIRED_CODE if not path.exists()]
    return {
        "ready": not missing,
        "required_code_entries": [rel(path) for path in REQUIRED_CODE],
        "missing_code_entries": missing,
    }


def build_state() -> dict[str, Any]:
    docs = check_docs()
    code = check_code()
    temporal = read_json(TEMPORAL_WINDOW_READINESS)
    smoke_report = read_json(SMOKE_REPORT)
    smoke_pairwise = read_json(SMOKE_PAIRWISE_AUDIT)
    smoke_safety = read_json(SMOKE_SAFETY_AUDIT)
    ordinary_report = read_json(ORDINARY_REPORT)
    ordinary_safety = read_json(ORDINARY_SAFETY_AUDIT)
    quality = read_json(SEMANTIC_QUALITY_AUDIT)
    quality_ordinary = read_json(SEMANTIC_QUALITY_AUDIT_ORDINARY)
    stage6_boundary = read_json(STAGE6_BOUNDARY_AUDIT)
    stage7_semantic_regions = read_json(STAGE7_SEMANTIC_REGIONS_AUDIT)
    stage8_temporal_window = read_json(STAGE8_TEMPORAL_WINDOW_AUDIT)
    stage8_cleanliness = read_json(STAGE8_CLEANLINESS_AUDIT)
    stage10_policy = read_json(STAGE10_POLICY_TUNING)

    temporal_ready = bool(temporal.get("ready")) and bool(temporal.get("temporal_window_supported", True))
    smoke_rows = int(smoke_report.get("rows_written", 0) or 0)
    ordinary_rows = int(ordinary_report.get("rows_written", 0) or 0)
    smoke_ready = (
        bool(smoke_report.get("ready"))
        and bool(smoke_pairwise.get("ready"))
        and bool(smoke_safety.get("ready"))
        and smoke_rows > 0
    )
    ordinary_ready = bool(ordinary_report.get("ready")) and bool(ordinary_safety.get("ready")) and ordinary_rows > 0
    quality_ready = bool(quality.get("ready")) and bool(quality_ordinary.get("ready"))
    stage6_ready = bool(stage6_boundary.get("ready")) and bool(stage6_boundary.get("frozen"))
    stage7_ready = bool(stage7_semantic_regions.get("ready")) and bool(stage7_semantic_regions.get("frozen"))
    stage8_ready = bool(stage8_temporal_window.get("ready")) and bool(stage8_temporal_window.get("frozen"))
    stage8_clean = bool(stage8_cleanliness.get("ready"))
    stage10_ready = (
        bool(stage10_policy.get("ready"))
        and STAGE10_POLICY_DECISIONS.exists()
        and count_jsonl(STAGE10_POLICY_DECISIONS) > 0
    )

    if (
        stage10_ready
        and stage8_ready
        and stage8_clean
        and stage7_ready
        and stage6_ready
        and quality_ready
        and ordinary_ready
        and smoke_ready
        and temporal_ready
    ):
        current_stage = "canonical_semantic_temporal_stage10_ready_weak_positive_retention"
        next_phase = CANONICAL_STAGE10_NEXT
    elif stage8_ready and stage8_clean and stage7_ready and stage6_ready and quality_ready and ordinary_ready and smoke_ready and temporal_ready:
        current_stage = "target_semantic_temporal_semantic_mainline_ordinary_2048_ready"
        next_phase = SEMANTIC_FUSION_NEXT
    elif stage7_ready and stage6_ready and quality_ready and ordinary_ready and smoke_ready and temporal_ready:
        current_stage = "target_semantic_temporal_stage8_pending_freeze_audit"
        next_phase = "freeze_stage8_temporal_window"
    elif stage6_ready and quality_ready and ordinary_ready and smoke_ready and temporal_ready:
        current_stage = "target_semantic_temporal_stage7_pending_freeze_audit"
        next_phase = "freeze_stage7_semantic_regions"
    elif ordinary_ready and smoke_ready:
        current_stage = "target_semantic_temporal_ordinary_2048_ready_pending_quality_audit"
        next_phase = "refresh_semantic_quality_audit"
    elif smoke_ready:
        current_stage = "target_semantic_temporal_smoke_ready"
        next_phase = "run_target_semantic_temporal_ordinary_2048"
    elif smoke_rows > 0:
        current_stage = "target_semantic_temporal_evidence_ready_pending_audit"
        next_phase = "audit_target_semantic_temporal_pairwise_then_ordinary_risk_coverage"
    elif temporal_ready:
        current_stage = "temporal_window_ready_pending_semantic_evidence"
        next_phase = "build_target_semantic_temporal_evidence_smoke"
    else:
        current_stage = "semantic_temporal_route_not_ready"
        next_phase = "repair_temporal_window_or_semantic_evidence_inputs"

    failures: list[str] = []
    if not docs["ready"]:
        failures.append("active docs are not clean or complete")
    if not code["ready"]:
        failures.append("required code entries are missing")
    if not temporal_ready:
        failures.append("temporal window evidence is not ready")
    if not smoke_ready:
        failures.append("smoke semantic-temporal evidence is not fully audited")
    if not ordinary_ready:
        failures.append("ordinary 2048 semantic-temporal evidence is not fully audited")
    if not quality_ready:
        failures.append("semantic segmentation quality audit is not ready")
    if not stage6_ready:
        failures.append("Stage 6 pre-writeback boundary audit is not ready")
    if not stage7_ready:
        failures.append("Stage 7 semantic region freeze audit is not ready")
    if not stage8_ready:
        failures.append("Stage 8 temporal window freeze audit is not ready")
    if not stage8_clean:
        failures.append("Stage 8 route text cleanliness audit is not ready")

    ready = not failures
    return {
        "schema_version": "calibguard.semantic_temporal_route_state.v1",
        "ready": ready,
        "current_stage": current_stage,
        "next_phase": next_phase,
        "active_mainline": "semantic segmentation plus LiDAR projection plus temporal stability tri-head gate",
        "docs": docs,
        "code": code,
        "temporal_window": {
            "path": rel(TEMPORAL_WINDOW_READINESS),
            "ready": temporal_ready,
            "window_radius_summary": temporal.get("window_radius_summary"),
            "next_action": temporal.get("next_action"),
        },
        "smoke_evidence": {
            "evidence": rel(SMOKE_EVIDENCE),
            "report": rel(SMOKE_REPORT),
            "pairwise_audit": rel(SMOKE_PAIRWISE_AUDIT),
            "safety_audit": rel(SMOKE_SAFETY_AUDIT),
            "rows_written": smoke_rows,
            "evidence_rows": count_jsonl(SMOKE_EVIDENCE),
            "report_ready": bool(smoke_report.get("ready")),
            "pairwise_ready": bool(smoke_pairwise.get("ready")),
            "safety_ready": bool(smoke_safety.get("ready")),
            "best_pairwise_profile": smoke_pairwise.get("best_profile"),
        },
        "ordinary_evidence": {
            "evidence": rel(ORDINARY_EVIDENCE),
            "report": rel(ORDINARY_REPORT),
            "safety_audit": rel(ORDINARY_SAFETY_AUDIT),
            "rows_written": ordinary_rows,
            "evidence_rows": count_jsonl(ORDINARY_EVIDENCE),
            "report_ready": bool(ordinary_report.get("ready")),
            "safety_ready": bool(ordinary_safety.get("ready")),
        },
        "semantic_quality": {
            "smoke_audit": rel(SEMANTIC_QUALITY_AUDIT),
            "ordinary_audit": rel(SEMANTIC_QUALITY_AUDIT_ORDINARY),
            "smoke_ready": bool(quality.get("ready")),
            "ordinary_ready": bool(quality_ordinary.get("ready")),
            "smoke_frames": int(quality.get("frames_analyzed", 0) or 0),
            "ordinary_frames": int(quality_ordinary.get("frames_analyzed", 0) or 0),
        },
        "stage6_boundary": {
            "audit": rel(STAGE6_BOUNDARY_AUDIT),
            "ready": stage6_ready,
            "allowed_inputs": stage6_boundary.get("allowed_inputs", []),
            "forbidden_inputs": stage6_boundary.get("forbidden_inputs", []),
        },
        "stage7_semantic_regions": {
            "audit": rel(STAGE7_SEMANTIC_REGIONS_AUDIT),
            "ready": stage7_ready,
            "smoke_frames": stage7_semantic_regions.get("quality_audits", {})
            .get("smoke", {})
            .get("frames_analyzed"),
            "ordinary_frames": stage7_semantic_regions.get("quality_audits", {})
            .get("ordinary_256", {})
            .get("frames_analyzed"),
            "smoke_semantic_component_tokens": stage7_semantic_regions.get("evidence_scans", {})
            .get("smoke", {})
            .get("semantic_component_tokens"),
            "ordinary_semantic_component_tokens": stage7_semantic_regions.get("evidence_scans", {})
            .get("ordinary_2048", {})
            .get("semantic_component_tokens"),
        },
        "stage8_temporal_window": {
            "audit": rel(STAGE8_TEMPORAL_WINDOW_AUDIT),
            "cleanliness_audit": rel(STAGE8_CLEANLINESS_AUDIT),
            "ready": stage8_ready,
            "clean": stage8_clean,
            "radius1_candidate_coverage": stage8_temporal_window.get("recomputed_temporal_summary", {})
            .get("window_radius_summary", {})
            .get("1", {})
            .get("candidate_sample_fraction"),
            "candidate_rows": stage8_temporal_window.get("candidate_cache", {}).get("candidate_rows"),
            "ordinary_complete_window_rows": stage8_temporal_window.get("stage9_consumers", {})
            .get("ordinary_2048", {})
            .get("complete_window_rows"),
            "boundary": stage8_temporal_window.get("boundary"),
        },
        "stage10_policy": {
            "tuning_report": rel(STAGE10_POLICY_TUNING),
            "decision_file": rel(STAGE10_POLICY_DECISIONS),
            "ready": stage10_ready,
            "selected_profile": stage10_policy.get("selected_policy", {}).get("profile"),
            "target_accept_fraction": stage10_policy.get("selected_policy", {}).get("target_accept_fraction"),
            "harmful_accept_rate": stage10_policy.get("selected_policy", {}).get("harmful_accept_rate"),
            "beneficial_retention": stage10_policy.get("selected_policy", {}).get("beneficial_retention"),
            "hard_pair_pairwise_accuracy": stage10_policy.get("selected_policy", {})
            .get("hard_pair_smoke", {})
            .get("pairwise_accuracy"),
        },
        "failures": failures,
    }


def write_result(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
