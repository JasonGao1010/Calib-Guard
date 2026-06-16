#!/usr/bin/env python3
"""Audit that README visualizations match the current real-data route."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "readme_visualization_integrity_audit.json"

VIS_DIR = ROOT / "outputs" / "visualizations" / "readme_stage_real_scene_examples"
MAIN_REPORT = VIS_DIR / "visualization_report.json"
DETAIL_REPORT = VIS_DIR / "stage_09_semantic_detail_examples" / "visualization_report.json"
STAGE_INDEX = VIS_DIR / "stage_visualization_index.md"
OLD_STAGE7 = VIS_DIR / "stage_07_single_frame_local_evidence_limit.png"
NEW_STAGE7 = VIS_DIR / "stage_07_single_frame_evidence_limit.png"

VISUALIZATION_SCRIPTS = [
    ROOT / "scripts" / "visualize_readme_stage_real_scene_examples.py",
    ROOT / "scripts" / "visualize_target_semantic_temporal_examples.py",
]

TEXT_SCAN_FILES = [
    ROOT / "README.md",
    ROOT / "task_plan.md",
    ROOT / "artifact_index.md",
    ROOT / "worklog.md",
    ROOT / "docs" / "nuscenes_route.md",
    STAGE_INDEX,
    MAIN_REPORT,
    DETAIL_REPORT,
    *VISUALIZATION_SCRIPTS,
]

FORBIDDEN_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"\bSAM\b",
        r"Segment Anything",
        r"\bsam_",
        r"\bproposal\b",
        r"proposal_source",
        r"center_regions",
        r"region overlay",
        r"mask outline",
        r"local semantic regions",
        r"中心帧\s*Top",
        r"融合区域",
        r"局部区域融合",
        r"融合用局部区域",
        r"单帧局部证据",
        r"局部成对证据",
        r"局部语义区域",
        r"凭空",
        r"捏造",
        r"模拟",
        r"fake",
        r"mock",
        r"synthetic",
        r"simulated",
    ]
]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def load_json(path: Path, failures: list[str]) -> dict[str, Any]:
    if not path.exists():
        failures.append(f"missing JSON report: {rel(path)}")
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        failures.append(f"invalid JSON report: {rel(path)}: {exc}")
        return {}


def path_from_report(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def check_text_file(path: Path, matches: list[dict[str, str]]) -> None:
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    for pattern in FORBIDDEN_PATTERNS:
        hit = pattern.search(text)
        if hit:
            matches.append(
                {
                    "file": rel(path),
                    "pattern": pattern.pattern,
                    "match": hit.group(0),
                }
            )


def check_image(path: Path, failures: list[str]) -> dict[str, Any]:
    status: dict[str, Any] = {
        "path": rel(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else 0,
    }
    if not path.exists():
        failures.append(f"missing visualization image: {rel(path)}")
        return status
    if path.stat().st_size == 0:
        failures.append(f"empty visualization image: {rel(path)}")
        return status
    try:
        with Image.open(path) as image:
            image = image.convert("RGB")
            status["width"], status["height"] = image.size
            extrema = ImageStat.Stat(image).extrema
            status["nonblank"] = any(lo != hi for lo, hi in extrema)
            if image.width < 300 or image.height < 200:
                failures.append(f"visualization image is too small to inspect: {rel(path)}")
            if not status["nonblank"]:
                failures.append(f"blank visualization image: {rel(path)}")
    except OSError as exc:
        failures.append(f"unreadable visualization image: {rel(path)}: {exc}")
    return status


def validate_jsonl(path: Path, failures: list[str]) -> dict[str, Any]:
    status: dict[str, Any] = {"path": rel(path), "exists": path.exists(), "nonempty_rows": 0}
    if not path.exists():
        failures.append(f"missing source evidence: {rel(path)}")
        return status
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                json.loads(line)
            except json.JSONDecodeError as exc:
                failures.append(f"invalid JSONL source: {rel(path)}:{line_no}: {exc}")
                break
            status["nonempty_rows"] += 1
    if not status["nonempty_rows"]:
        failures.append(f"empty JSONL source: {rel(path)}")
    return status


def recursive_key_hits(value: Any) -> list[str]:
    hits: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            lower = str(key).lower()
            if "proposal" in lower or lower.startswith("sam_") or "segment_anything" in lower:
                hits.append(str(key))
            hits.extend(recursive_key_hits(child))
    elif isinstance(value, list):
        for child in value:
            hits.extend(recursive_key_hits(child))
    return hits


def main() -> None:
    failures: list[str] = []
    forbidden_matches: list[dict[str, str]] = []

    main_report = load_json(MAIN_REPORT, failures)
    detail_report = load_json(DETAIL_REPORT, failures)

    if main_report and not main_report.get("ready"):
        failures.append("main visualization report is not ready")
    if detail_report and not detail_report.get("ready"):
        failures.append("stage 9 detail visualization report is not ready")

    for path in TEXT_SCAN_FILES:
        check_text_file(path, forbidden_matches)

    filename_matches = [
        rel(path)
        for path in VIS_DIR.rglob("*")
        if path.is_file() and any(pattern.search(path.name) for pattern in FORBIDDEN_PATTERNS)
    ] if VIS_DIR.exists() else []

    image_paths: list[Path] = []
    for item in main_report.get("coverage", []):
        path = path_from_report(item.get("image"))
        if path is not None:
            image_paths.append(path)
    for item in detail_report.get("examples", []):
        path = path_from_report(item.get("figure_path"))
        if path is not None:
            image_paths.append(path)
    for key in ("contact_sheet", "semantic_detail_contact_sheet"):
        path = path_from_report(main_report.get(key))
        if path is not None:
            image_paths.append(path)
    detail_contact = path_from_report(detail_report.get("contact_sheet"))
    if detail_contact is not None:
        image_paths.append(detail_contact)

    unique_image_paths = sorted(set(image_paths), key=lambda item: rel(item))
    image_status = [check_image(path, failures) for path in unique_image_paths]

    if OLD_STAGE7.exists():
        failures.append(f"stale old-route stage 7 image still exists: {rel(OLD_STAGE7)}")
    if not NEW_STAGE7.exists():
        failures.append(f"current stage 7 image is missing: {rel(NEW_STAGE7)}")

    source_status: dict[str, Any] = {}
    for key, raw_path in main_report.get("source_inputs", {}).items():
        path = path_from_report(raw_path)
        if path is None:
            failures.append(f"missing source input path in report: {key}")
            continue
        status = {"path": rel(path), "exists": path.exists(), "kind": "dir" if path.is_dir() else "file"}
        if not path.exists():
            failures.append(f"source input does not exist: {key}: {rel(path)}")
        elif path.suffix == ".jsonl":
            status.update(validate_jsonl(path, failures))
        elif path.suffix == ".json":
            try:
                json.loads(path.read_text(encoding="utf-8"))
                status["valid_json"] = True
            except json.JSONDecodeError as exc:
                failures.append(f"invalid JSON source input: {key}: {rel(path)}: {exc}")
                status["valid_json"] = False
        source_status[key] = status

    detail_examples = detail_report.get("examples", [])
    if not detail_examples:
        failures.append("stage 9 detail report has no examples")
    referenced_detail_images = {
        Path(example["figure_path"]).name
        for example in detail_examples
        if example.get("figure_path")
    }
    if detail_report.get("contact_sheet"):
        referenced_detail_images.add(Path(str(detail_report["contact_sheet"])).name)
    detail_dir = DETAIL_REPORT.parent
    unreferenced_detail_images = sorted(
        path.name
        for path in detail_dir.glob("semantic_*.png")
        if path.name not in referenced_detail_images
    ) if detail_dir.exists() else []
    if unreferenced_detail_images:
        failures.append(f"unreferenced stale stage 9 detail images remain: {unreferenced_detail_images}")
    detail_source_status: list[dict[str, Any]] = []
    for index, example in enumerate(detail_examples, start=1):
        key_hits = recursive_key_hits(example)
        if key_hits:
            failures.append(f"stage 9 detail example {index} contains old-route keys: {sorted(set(key_hits))}")
        if "center_semantic_token_count" not in example:
            failures.append(f"stage 9 detail example {index} missing center_semantic_token_count")
        for field in ("image_path", "semantic_cache_path"):
            path = path_from_report(example.get(field))
            exists = bool(path and path.exists())
            detail_source_status.append(
                {
                    "example": index,
                    "field": field,
                    "path": rel(path) if path else "",
                    "exists": exists,
                }
            )
            if not exists:
                failures.append(f"stage 9 detail example {index} missing real source {field}: {path}")

    freshness_checks: list[dict[str, Any]] = []
    newest_script_mtime = max(path.stat().st_mtime for path in VISUALIZATION_SCRIPTS if path.exists())
    for path in [MAIN_REPORT, DETAIL_REPORT, *unique_image_paths]:
        if not path.exists():
            continue
        is_fresh = path.stat().st_mtime >= newest_script_mtime
        freshness_checks.append(
            {
                "artifact": rel(path),
                "newer_than_visualization_scripts": is_fresh,
            }
        )
        if not is_fresh:
            failures.append(f"visualization artifact is older than visualization scripts: {rel(path)}")

    if forbidden_matches:
        failures.append(f"forbidden old-route wording found in text artifacts: {len(forbidden_matches)} hits")
    if filename_matches:
        failures.append(f"forbidden old-route wording found in visualization filenames: {filename_matches}")

    result = {
        "schema_version": "calibguard.readme_visualization_integrity.v1",
        "ready": not failures,
        "main_report": rel(MAIN_REPORT),
        "detail_report": rel(DETAIL_REPORT),
        "checked_text_files": [rel(path) for path in TEXT_SCAN_FILES if path.exists()],
        "forbidden_matches": forbidden_matches,
        "filename_matches": filename_matches,
        "image_count": len(unique_image_paths),
        "image_status": image_status,
        "unreferenced_detail_images": unreferenced_detail_images,
        "source_inputs": source_status,
        "detail_source_status": detail_source_status,
        "freshness_checks": freshness_checks,
        "stale_stage7_absent": not OLD_STAGE7.exists(),
        "current_stage7_exists": NEW_STAGE7.exists(),
        "claim_boundary": "visualizations are real-data explanations of current semantic temporal evidence; they are not used as proof of performance",
        "failures": failures,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ready": result["ready"], "failures": failures}, indent=2, ensure_ascii=False))
    print(f"wrote {rel(OUTPUT)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
