#!/usr/bin/env python3
"""Audit Stage 0-8 real-scene README visualization package."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "readme_visualization_integrity_audit.json"
VIS_DIR = ROOT / "outputs" / "visualizations" / "readme_stage_real_scene_examples"
REPORT = VIS_DIR / "visualization_report.json"
STAGE_INDEX = VIS_DIR / "stage_visualization_index.md"
CONTACT_SHEET = VIS_DIR / "readme_stage_real_scene_contact_sheet.png"
VISUALIZATION_SCRIPT = ROOT / "scripts" / "visualize_readme_stage_real_scene_examples.py"

REQUIRED_STAGES = [f"stage_{index:02d}" for index in range(9)]
REQUIRED_STAGE_FOLDER_PREFIXES = {
    "stage_00": "stage_00_",
    "stage_01": "stage_01_",
    "stage_02": "stage_02_",
    "stage_03": "stage_03_",
    "stage_04": "stage_04_",
    "stage_05": "stage_05_",
    "stage_06": "stage_06_",
    "stage_07": "stage_07_",
    "stage_08": "stage_08_",
}
MIN_IMAGES_PER_STAGE = {
    "stage_00": 2,
    "stage_01": 2,
    "stage_02": 2,
    "stage_03": 2,
    "stage_04": 2,
    "stage_05": 2,
    "stage_06": 2,
    "stage_07": 3,
    "stage_08": 2,
}
OLD_ROUTE_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"stage_09",
        r"stage_10",
        r"stage_11",
        r"stage_12",
        r"semantic_detail_examples",
        r"\bSAM\b",
        r"Segment Anything",
        r"mock",
        r"fake",
        r"simulated\s*:\s*true",
        r"synthetic\s*:\s*true",
        r"AI 生成",
        r"编造",
        r"虚构",
    ]
]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def path_from_report(raw: str | None) -> Path | None:
    if not raw:
        return None
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def load_json(path: Path, failures: list[str]) -> dict[str, Any]:
    if not path.exists():
        failures.append(f"missing JSON report: {rel(path)}")
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        failures.append(f"invalid JSON report: {rel(path)}: {exc}")
        return {}


def check_image(path: Path, failures: list[str]) -> dict[str, Any]:
    status: dict[str, Any] = {
        "path": rel(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else 0,
    }
    if not path.exists():
        failures.append(f"missing image: {rel(path)}")
        return status
    if path.stat().st_size == 0:
        failures.append(f"empty image: {rel(path)}")
        return status
    try:
        with Image.open(path) as image:
            image = image.convert("RGB")
            width, height = image.size
            status["width"] = width
            status["height"] = height
            status["nonblank"] = any(lo != hi for lo, hi in ImageStat.Stat(image).extrema)
            if width < 300 or height < 200:
                failures.append(f"image is too small for inspection: {rel(path)}")
            if not status["nonblank"]:
                failures.append(f"blank image: {rel(path)}")
    except OSError as exc:
        failures.append(f"unreadable image: {rel(path)}: {exc}")
    return status


def validate_source(path: Path, failures: list[str]) -> dict[str, Any]:
    status: dict[str, Any] = {
        "path": rel(path),
        "exists": path.exists(),
        "kind": "dir" if path.is_dir() else "file",
    }
    if not path.exists():
        failures.append(f"missing real source path: {rel(path)}")
        return status
    if path.suffix == ".json":
        try:
            json.loads(path.read_text(encoding="utf-8"))
            status["valid_json"] = True
        except json.JSONDecodeError as exc:
            failures.append(f"invalid JSON source: {rel(path)}: {exc}")
            status["valid_json"] = False
    elif path.suffix == ".jsonl":
        rows = 0
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                rows += 1
                try:
                    json.loads(line)
                except json.JSONDecodeError as exc:
                    failures.append(f"invalid JSONL source: {rel(path)}:{line_no}: {exc}")
                    break
        status["nonempty_rows"] = rows
        if rows == 0:
            failures.append(f"empty JSONL source: {rel(path)}")
    return status


def text_hits(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    hits: list[dict[str, str]] = []
    for pattern in OLD_ROUTE_PATTERNS:
        hit = pattern.search(text)
        if hit:
            hits.append({"file": rel(path), "pattern": pattern.pattern, "match": hit.group(0)})
    return hits


def main() -> None:
    failures: list[str] = []
    report = load_json(REPORT, failures)
    forbidden_matches: list[dict[str, str]] = []
    forbidden_matches.extend(text_hits(REPORT))
    forbidden_matches.extend(text_hits(STAGE_INDEX))

    if report and not report.get("ready"):
        failures.append("visualization report is not ready")
    if report and report.get("stage_count") != 9:
        failures.append(f"visualization report must cover exactly Stage 0-8, got {report.get('stage_count')}")
    if report and report.get("required_stage_folders") != REQUIRED_STAGES:
        failures.append(f"required stage list drifted: {report.get('required_stage_folders')}")
    if report and report.get("not_ai_generated") is not True:
        failures.append("report does not explicitly state not_ai_generated=true")
    if report and report.get("not_simulated") is not True:
        failures.append("report does not explicitly state not_simulated=true")

    stage_dirs: dict[str, list[Path]] = {}
    for stage, prefix in REQUIRED_STAGE_FOLDER_PREFIXES.items():
        matches = sorted(path for path in VIS_DIR.glob(f"{prefix}*") if path.is_dir())
        stage_dirs[stage] = matches
        if len(matches) != 1:
            failures.append(f"{stage} must have exactly one folder with prefix {prefix}, got {[rel(path) for path in matches]}")

    stale_paths = []
    if VIS_DIR.exists():
        for path in VIS_DIR.rglob("*"):
            if not path.is_file() and not path.is_dir():
                continue
            name = path.name
            if any(pattern.search(name) for pattern in OLD_ROUTE_PATTERNS):
                stale_paths.append(rel(path))
    if stale_paths:
        failures.append(f"stale or forbidden visualization paths remain: {stale_paths}")

    image_records = report.get("images", []) if isinstance(report, dict) else []
    image_status = []
    source_status = []
    by_stage: dict[str, list[dict[str, Any]]] = {stage: [] for stage in REQUIRED_STAGES}
    for record in image_records:
        stage = str(record.get("stage"))
        if stage in by_stage:
            by_stage[stage].append(record)
        else:
            failures.append(f"unexpected visualization stage in report: {stage}")
        image_path = path_from_report(record.get("image"))
        if image_path is None:
            failures.append(f"image record missing path: {record}")
            continue
        image_status.append(check_image(image_path, failures))
        if record.get("not_ai_generated") is not True or record.get("not_simulated") is not True:
            failures.append(f"image record lacks real-data flags: {record.get('image')}")
        if stage in {"stage_03", "stage_04", "stage_05"}:
            if record.get("uses_evaluation_labels") is not True:
                failures.append(f"{stage} evaluation image must be marked evaluation-only: {record.get('image')}")
        if stage in {"stage_00", "stage_01", "stage_02", "stage_06", "stage_07", "stage_08"}:
            if record.get("uses_evaluation_labels"):
                failures.append(f"{stage} prewriteback/foundation image must not use evaluation labels: {record.get('image')}")
        sources = record.get("real_sources") or []
        if not sources:
            failures.append(f"image record has no real sources: {record.get('image')}")
        for raw in sources:
            path = path_from_report(str(raw))
            if path is None:
                failures.append(f"bad source path in record {record.get('image')}: {raw}")
                continue
            source_status.append(validate_source(path, failures))

    for stage, min_count in MIN_IMAGES_PER_STAGE.items():
        count = len(by_stage.get(stage, []))
        if count < min_count:
            failures.append(f"{stage} has too few images: {count} < {min_count}")
        if stage_dirs.get(stage):
            expected_dir = rel(stage_dirs[stage][0])
            bad = [
                record.get("image")
                for record in by_stage.get(stage, [])
                if not str(record.get("image", "")).startswith(expected_dir + "/")
            ]
            if bad:
                failures.append(f"{stage} report images are outside its folder: {bad}")

    contact_status = check_image(CONTACT_SHEET, failures)
    if not STAGE_INDEX.exists():
        failures.append(f"missing stage index: {rel(STAGE_INDEX)}")

    freshness_checks = []
    newest_script = VISUALIZATION_SCRIPT.stat().st_mtime if VISUALIZATION_SCRIPT.exists() else 0
    for path in [REPORT, STAGE_INDEX, CONTACT_SHEET, *[path_from_report(record.get("image")) for record in image_records]]:
        if path is None or not path.exists():
            continue
        fresh = path.stat().st_mtime >= newest_script
        freshness_checks.append({"artifact": rel(path), "newer_than_visualization_script": fresh})
        if not fresh:
            failures.append(f"visualization artifact is older than generator: {rel(path)}")

    if forbidden_matches:
        failures.append(f"forbidden old/fake-route wording found: {len(forbidden_matches)} hits")

    result = {
        "schema_version": "calibguard.readme_visualization_integrity.stage0_8.v1",
        "ready": not failures,
        "visualization_report": rel(REPORT),
        "stage_index": rel(STAGE_INDEX),
        "contact_sheet": rel(CONTACT_SHEET),
        "required_stages": REQUIRED_STAGES,
        "stage_dirs": {stage: [rel(path) for path in paths] for stage, paths in stage_dirs.items()},
        "image_count": len(image_records),
        "image_status": image_status,
        "contact_sheet_status": contact_status,
        "source_status_count": len(source_status),
        "sample_source_status": source_status[:80],
        "forbidden_matches": forbidden_matches,
        "freshness_checks": freshness_checks,
        "claim_boundary": (
            "Stage 0-8 visualizations are real-data explanations. Stage 3-5 are evaluation-only; "
            "Stage 0-2 and Stage 6-8 do not use labels or downstream metrics as CalibGuard inputs."
        ),
        "failures": failures,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ready": result["ready"], "failures": failures, "image_count": len(image_records)}, indent=2, ensure_ascii=False))
    print(f"wrote {rel(OUTPUT)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
