#!/usr/bin/env python3
"""Check CalibGuard workspace consistency for the local-pair route."""

from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "workspace_consistency_audit.json"
HYGIENE_SCRIPT = ROOT / "scripts" / "audit_workspace_hygiene.py"
HYGIENE_OUTPUT = ROOT / "outputs" / "workspace_hygiene_audit.json"
VISUALIZATION_AUDIT_SCRIPT = ROOT / "scripts" / "audit_readme_visualization_integrity.py"
VISUALIZATION_AUDIT_OUTPUT = ROOT / "outputs" / "readme_visualization_integrity_audit.json"
STAGE0_2_FREEZE_SCRIPT = ROOT / "scripts" / "audit_stage0_2_freeze.py"
STAGE0_2_FREEZE_OUTPUT = ROOT / "outputs" / "stage0_2_freeze_audit.json"
STAGE3_FREEZE_SCRIPT = ROOT / "scripts" / "audit_stage3_freeze.py"
STAGE3_FREEZE_OUTPUT = ROOT / "outputs" / "stage3_freeze_audit.json"
STAGE4_FREEZE_SCRIPT = ROOT / "scripts" / "audit_stage4_freeze.py"
STAGE4_FREEZE_OUTPUT = ROOT / "outputs" / "stage4_freeze_audit.json"
STAGE5_FREEZE_SCRIPT = ROOT / "scripts" / "audit_stage5_freeze.py"
STAGE5_FREEZE_OUTPUT = ROOT / "outputs" / "stage5_freeze_audit.json"
STAGE6_BOUNDARY_SCRIPT = ROOT / "scripts" / "audit_stage6_prewriteback_boundary.py"
STAGE6_BOUNDARY_OUTPUT = ROOT / "outputs" / "stage6_prewriteback_boundary_audit.json"
STAGE0_7_CLEANLINESS_SCRIPT = ROOT / "scripts" / "audit_stage0_7_cleanliness.py"
STAGE0_7_CLEANLINESS_OUTPUT = ROOT / "outputs" / "stage0_7_cleanliness_audit.json"
STAGE7_SEMANTIC_REGIONS_SCRIPT = ROOT / "scripts" / "audit_stage7_semantic_regions_freeze.py"
STAGE7_SEMANTIC_REGIONS_OUTPUT = ROOT / "outputs" / "stage7_semantic_regions_freeze_audit.json"
STAGE8_TEMPORAL_WINDOW_SCRIPT = ROOT / "scripts" / "audit_stage8_temporal_window_freeze.py"
STAGE8_TEMPORAL_WINDOW_OUTPUT = ROOT / "outputs" / "stage8_temporal_window_freeze_audit.json"
STAGE8_CLEANLINESS_SCRIPT = ROOT / "scripts" / "audit_stage8_cleanliness.py"
STAGE8_CLEANLINESS_OUTPUT = ROOT / "outputs" / "stage8_cleanliness_audit.json"
DIRECT_PAIRING_SUMMARY = ROOT / "outputs" / "nuscenes_direct_pairing_no_calibguard_summary.json"

REQUIRED_DOCS = {
    "docs/README.md",
    "docs/nuscenes_route.md",
}

OPTIONAL_DOCS: set[str] = set()

ALLOWED_DOCS = REQUIRED_DOCS | OPTIONAL_DOCS

ACTIVE_REFERENCE_FILES = [
    ROOT / "README.md",
    ROOT / "task_plan.md",
    ROOT / "worklog.md",
    ROOT / "artifact_index.md",
    ROOT / "docs" / "README.md",
    ROOT / "docs" / "nuscenes_route.md",
]

REFERENCE_FILES = [
    *ACTIVE_REFERENCE_FILES,
]

SCRIPT_RE = re.compile(r"scripts/[A-Za-z0-9_./-]+\.py")
OUTPUT_JSON_RE = re.compile(r"outputs/[A-Za-z0-9_./*-]+\.jsonl?")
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

FORBIDDEN_ACTIVE_PATTERNS: list[re.Pattern[str]] = [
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
        r"0\.5m[^。\n]*(?:已|已经)[^。\n]*(?:全量|齐备|锁定|完整)",
        r"(?:完整四阈值|四阈值)[^。\n]*(?:已|已经)[^。\n]*(?:齐备|锁定|完成)",
        r"zero-shot[^。\n]*(?:generalization|泛化)",
        r"labels?[^。\n]*(?:只允许|允许)[^。\n]*(?:训练折|训练)",
        r"下一步要尝试更明确的弱语义区域或外部深度边界",
        r"先做弱语义区域或外部深度边界 evidence smoke",
    ]
]


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def read_json_or_jsonl(path: Path) -> None:
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    json.loads(line)
        return
    json.loads(path.read_text(encoding="utf-8"))


def collect_references() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    script_refs: list[dict[str, str]] = []
    output_refs: list[dict[str, str]] = []
    for path in REFERENCE_FILES:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for match in sorted(set(SCRIPT_RE.findall(text))):
            script_refs.append({"source": rel(path), "reference": match})
        for match in sorted(set(OUTPUT_JSON_RE.findall(text))):
            output_refs.append({"source": rel(path), "reference": match})
    return script_refs, output_refs


def main() -> None:
    failures: list[str] = []
    actual_docs = {rel(path) for path in (ROOT / "docs").glob("*.md")}
    for path in sorted(actual_docs - ALLOWED_DOCS):
        failures.append(f"extra doc outside active route: {path}")
    for path in sorted(REQUIRED_DOCS - actual_docs):
        failures.append(f"missing required route doc: {path}")
    for path in sorted((ROOT / "docs").glob("*:Zone.Identifier")):
        failures.append(f"download marker left in docs: {rel(path)}")
    if not HYGIENE_SCRIPT.exists():
        failures.append(f"missing workspace hygiene audit script: {rel(HYGIENE_SCRIPT)}")
    if not VISUALIZATION_AUDIT_SCRIPT.exists():
        failures.append(f"missing README visualization integrity audit script: {rel(VISUALIZATION_AUDIT_SCRIPT)}")
    if not STAGE0_2_FREEZE_SCRIPT.exists():
        failures.append(f"missing Stage 0-2 freeze audit script: {rel(STAGE0_2_FREEZE_SCRIPT)}")
    if not STAGE3_FREEZE_SCRIPT.exists():
        failures.append(f"missing Stage 3 freeze audit script: {rel(STAGE3_FREEZE_SCRIPT)}")
    if not STAGE4_FREEZE_SCRIPT.exists():
        failures.append(f"missing Stage 4 freeze audit script: {rel(STAGE4_FREEZE_SCRIPT)}")
    if not STAGE5_FREEZE_SCRIPT.exists():
        failures.append(f"missing Stage 5 freeze audit script: {rel(STAGE5_FREEZE_SCRIPT)}")
    if not STAGE6_BOUNDARY_SCRIPT.exists():
        failures.append(f"missing Stage 6 boundary audit script: {rel(STAGE6_BOUNDARY_SCRIPT)}")
    if not STAGE0_7_CLEANLINESS_SCRIPT.exists():
        failures.append(f"missing Stage 0-7 cleanliness audit script: {rel(STAGE0_7_CLEANLINESS_SCRIPT)}")
    if not STAGE7_SEMANTIC_REGIONS_SCRIPT.exists():
        failures.append(f"missing Stage 7 semantic region freeze audit script: {rel(STAGE7_SEMANTIC_REGIONS_SCRIPT)}")
    if not STAGE8_TEMPORAL_WINDOW_SCRIPT.exists():
        failures.append(f"missing Stage 8 temporal window freeze audit script: {rel(STAGE8_TEMPORAL_WINDOW_SCRIPT)}")
    if not STAGE8_CLEANLINESS_SCRIPT.exists():
        failures.append(f"missing Stage 8 cleanliness audit script: {rel(STAGE8_CLEANLINESS_SCRIPT)}")
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8") if (ROOT / ".gitignore").exists() else ""
    for entry in REQUIRED_GITIGNORE_ENTRIES:
        if entry not in gitignore:
            failures.append(f".gitignore missing generated-file rule: {entry}")

    script_refs, output_refs = collect_references()
    for item in script_refs:
        if not (ROOT / item["reference"]).exists():
            failures.append(f"{item['source']} references missing script: {item['reference']}")
    for item in output_refs:
        target = ROOT / item["reference"]
        if not target.exists():
            failures.append(f"{item['source']} references missing output: {item['reference']}")
            continue
        try:
            read_json_or_jsonl(target)
        except json.JSONDecodeError as exc:
            failures.append(f"{item['reference']} is not valid JSON/JSONL: {exc}")

    for path in ACTIVE_REFERENCE_FILES:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for pattern in FORBIDDEN_ACTIVE_PATTERNS:
            if pattern.search(text):
                failures.append(f"{rel(path)} contains forbidden transition text: {pattern.pattern}")

    routes = json.loads((ROOT / "outputs" / "reproduction_gate_readiness.json").read_text(encoding="utf-8")).get("routes", {}) if (ROOT / "outputs" / "reproduction_gate_readiness.json").exists() else {}
    required = {
        "nuscenes_data_gate",
        "nuscenes_upstream_gate",
        "nuscenes_downstream_gate",
        "direct_writeback_benchmark_gate",
        "semantic_effect_benchmark_gate",
        "calibguard_method_gate",
    }
    missing = sorted(required - set(routes))
    if missing:
        failures.append(f"missing active route gates: {missing}")
    upstream_gate = routes.get("nuscenes_upstream_gate", {})
    if upstream_gate.get("status") == "partial":
        combined_text = "\n".join(
            path.read_text(encoding="utf-8")
            for path in ACTIVE_REFERENCE_FILES
            if path.exists()
        )
        if "上游 official eval" not in combined_text or not any(
            phrase in combined_text
            for phrase in ("不是完整主证据", "未完成", "partial", "不完整")
        ):
            failures.append("upstream reproduction is partial but active docs do not state the boundary")
    semantic_gate = routes.get("semantic_effect_benchmark_gate", {})
    semantic_checks = semantic_gate.get("checks", {}) if isinstance(semantic_gate, dict) else {}
    if semantic_gate.get("status") == "ready":
        if not semantic_checks.get("stage5_frozen"):
            failures.append("semantic effect benchmark marked ready without frozen Stage 5 labels")
    recommended_next_phase = json.loads((ROOT / "outputs" / "reproduction_gate_readiness.json").read_text(encoding="utf-8")).get(
        "recommended_next_phase"
    ) if (ROOT / "outputs" / "reproduction_gate_readiness.json").exists() else None
    if recommended_next_phase == "repair_reproduction_foundation":
        combined_text = "\n".join(
            path.read_text(encoding="utf-8")
            for path in ACTIVE_REFERENCE_FILES
            if path.exists()
        )
        if "复现基础" not in combined_text and "上游 official eval" not in combined_text:
            failures.append("reproduction gate recommends repairing foundation but active docs do not state it")
    direct_summary = json.loads(DIRECT_PAIRING_SUMMARY.read_text(encoding="utf-8")) if DIRECT_PAIRING_SUMMARY.exists() else {}
    if not direct_summary.get("ready"):
        failures.append("direct writeback pairing summary is not ready")
    full_summary = direct_summary.get("bevcalib_to_bevfusion_existing_full", {}) if isinstance(direct_summary, dict) else {}
    if direct_summary.get("ready") and int(full_summary.get("rows", 0) or 0) <= 0:
        failures.append("direct writeback pairing summary is ready without retained canonical full rows")
    hygiene = json.loads(HYGIENE_OUTPUT.read_text(encoding="utf-8")) if HYGIENE_OUTPUT.exists() else {}
    if hygiene and not hygiene.get("ready"):
        failures.append("workspace hygiene audit is not ready")
    visualization_audit = json.loads(VISUALIZATION_AUDIT_OUTPUT.read_text(encoding="utf-8")) if VISUALIZATION_AUDIT_OUTPUT.exists() else {}
    if not visualization_audit:
        failures.append("README visualization integrity audit is missing")
    elif not visualization_audit.get("ready"):
        failures.append("README visualization integrity audit is not ready")
    stage0_2_freeze = json.loads(STAGE0_2_FREEZE_OUTPUT.read_text(encoding="utf-8")) if STAGE0_2_FREEZE_OUTPUT.exists() else {}
    if not stage0_2_freeze:
        failures.append("Stage 0-2 freeze audit is missing")
    elif not stage0_2_freeze.get("ready") or not stage0_2_freeze.get("frozen"):
        failures.append("Stage 0-2 freeze audit is not frozen")
    stage3_freeze = json.loads(STAGE3_FREEZE_OUTPUT.read_text(encoding="utf-8")) if STAGE3_FREEZE_OUTPUT.exists() else {}
    if not stage3_freeze:
        failures.append("Stage 3 freeze audit is missing")
    elif not stage3_freeze.get("ready") or not stage3_freeze.get("frozen"):
        failures.append("Stage 3 freeze audit is not frozen")
    stage4_freeze = json.loads(STAGE4_FREEZE_OUTPUT.read_text(encoding="utf-8")) if STAGE4_FREEZE_OUTPUT.exists() else {}
    if not stage4_freeze:
        failures.append("Stage 4 freeze audit is missing")
    elif not stage4_freeze.get("ready") or not stage4_freeze.get("frozen"):
        failures.append("Stage 4 freeze audit is not frozen")
    stage5_freeze = json.loads(STAGE5_FREEZE_OUTPUT.read_text(encoding="utf-8")) if STAGE5_FREEZE_OUTPUT.exists() else {}
    if not stage5_freeze:
        failures.append("Stage 5 freeze audit is missing")
    elif not stage5_freeze.get("ready") or not stage5_freeze.get("frozen"):
        failures.append("Stage 5 freeze audit is not frozen")
    stage6_boundary = json.loads(STAGE6_BOUNDARY_OUTPUT.read_text(encoding="utf-8")) if STAGE6_BOUNDARY_OUTPUT.exists() else {}
    if not stage6_boundary:
        failures.append("Stage 6 pre-writeback boundary audit is missing")
    elif not stage6_boundary.get("ready") or not stage6_boundary.get("frozen"):
        failures.append("Stage 6 pre-writeback boundary audit is not frozen")
    stage0_7_cleanliness = json.loads(STAGE0_7_CLEANLINESS_OUTPUT.read_text(encoding="utf-8")) if STAGE0_7_CLEANLINESS_OUTPUT.exists() else {}
    if not stage0_7_cleanliness:
        failures.append("Stage 0-7 cleanliness audit is missing")
    elif not stage0_7_cleanliness.get("ready"):
        failures.append("Stage 0-7 cleanliness audit is not ready")
    stage7_semantic_regions = json.loads(STAGE7_SEMANTIC_REGIONS_OUTPUT.read_text(encoding="utf-8")) if STAGE7_SEMANTIC_REGIONS_OUTPUT.exists() else {}
    if not stage7_semantic_regions:
        failures.append("Stage 7 semantic region freeze audit is missing")
    elif not stage7_semantic_regions.get("ready") or not stage7_semantic_regions.get("frozen"):
        failures.append("Stage 7 semantic region freeze audit is not frozen")
    stage8_temporal_window = json.loads(STAGE8_TEMPORAL_WINDOW_OUTPUT.read_text(encoding="utf-8")) if STAGE8_TEMPORAL_WINDOW_OUTPUT.exists() else {}
    if not stage8_temporal_window:
        failures.append("Stage 8 temporal window freeze audit is missing")
    elif not stage8_temporal_window.get("ready") or not stage8_temporal_window.get("frozen"):
        failures.append("Stage 8 temporal window freeze audit is not frozen")
    stage8_cleanliness = json.loads(STAGE8_CLEANLINESS_OUTPUT.read_text(encoding="utf-8")) if STAGE8_CLEANLINESS_OUTPUT.exists() else {}
    if not stage8_cleanliness:
        failures.append("Stage 8 cleanliness audit is missing")
    elif not stage8_cleanliness.get("ready"):
        failures.append("Stage 8 cleanliness audit is not ready")

    result = {
        "schema_version": "calibguard.workspace_consistency.target_temporal_trihead.v1",
        "ready": not failures,
        "checked_files": [rel(path) for path in REFERENCE_FILES if path.exists()],
        "script_reference_count": len(script_refs),
        "output_json_reference_count": len(output_refs),
        "hygiene_audit": rel(HYGIENE_OUTPUT) if HYGIENE_OUTPUT.exists() else None,
        "visualization_integrity_audit": rel(VISUALIZATION_AUDIT_OUTPUT) if VISUALIZATION_AUDIT_OUTPUT.exists() else None,
        "stage0_2_freeze_audit": rel(STAGE0_2_FREEZE_OUTPUT) if STAGE0_2_FREEZE_OUTPUT.exists() else None,
        "stage3_freeze_audit": rel(STAGE3_FREEZE_OUTPUT) if STAGE3_FREEZE_OUTPUT.exists() else None,
        "stage4_freeze_audit": rel(STAGE4_FREEZE_OUTPUT) if STAGE4_FREEZE_OUTPUT.exists() else None,
        "stage5_freeze_audit": rel(STAGE5_FREEZE_OUTPUT) if STAGE5_FREEZE_OUTPUT.exists() else None,
        "stage6_boundary_audit": rel(STAGE6_BOUNDARY_OUTPUT) if STAGE6_BOUNDARY_OUTPUT.exists() else None,
        "stage0_7_cleanliness_audit": rel(STAGE0_7_CLEANLINESS_OUTPUT) if STAGE0_7_CLEANLINESS_OUTPUT.exists() else None,
        "stage7_semantic_regions_audit": rel(STAGE7_SEMANTIC_REGIONS_OUTPUT) if STAGE7_SEMANTIC_REGIONS_OUTPUT.exists() else None,
        "stage8_temporal_window_audit": rel(STAGE8_TEMPORAL_WINDOW_OUTPUT) if STAGE8_TEMPORAL_WINDOW_OUTPUT.exists() else None,
        "stage8_cleanliness_audit": rel(STAGE8_CLEANLINESS_OUTPUT) if STAGE8_CLEANLINESS_OUTPUT.exists() else None,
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
