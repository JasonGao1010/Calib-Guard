#!/usr/bin/env python3
"""Materialize Stage 13 I2PNet evidence and frozen-policy transfer outputs."""

from __future__ import annotations

import argparse
import json
import selectors
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")

CANDIDATES = DATA_ROOT / "cache" / "candidates" / "i2pnet_candidates_nuscenes_val.jsonl"
MANIFEST = OUTPUTS / "nuscenes_i2pnet_direct_metric_harm_manifest.jsonl"
LABELS = OUTPUTS / "i2pnet_stage5_risk_optimal_effect_labels.jsonl"
CHUNK_DIR = OUTPUTS / "stage13_i2pnet_chunks"
LOG_DIR = OUTPUTS / "stage13_i2pnet_chunk_logs"
RUN_REPORT = OUTPUTS / "stage13_i2pnet_frozen_transfer_run_report.json"

STAGE9_V2 = OUTPUTS / "stage13_i2pnet_stage9_v2.jsonl"
STAGE9_V2_REPORT = OUTPUTS / "stage13_i2pnet_stage9_v2_report.json"
V3_RAW = OUTPUTS / "stage13_i2pnet_v3_raw_geometric.jsonl"
V3_RAW_REPORT = OUTPUTS / "stage13_i2pnet_v3_raw_geometric_report.json"
V4_3D = OUTPUTS / "stage13_i2pnet_v4_multisweep_3d_occupancy.jsonl"
V4_3D_REPORT = OUTPUTS / "stage13_i2pnet_v4_multisweep_3d_occupancy_report.json"
V5_FULL = OUTPUTS / "stage13_i2pnet_v5_full_sensor.jsonl"
V5_FULL_REPORT = OUTPUTS / "stage13_i2pnet_v5_full_sensor_report.json"
V5_1 = OUTPUTS / "stage13_i2pnet_v5_1_local_alignment.jsonl"
V5_1_REPORT = OUTPUTS / "stage13_i2pnet_v5_1_local_alignment_report.json"
V5_3 = OUTPUTS / "stage13_i2pnet_v5_3_dense_token_set_dataset.jsonl"
V5_3_REPORT = OUTPUTS / "stage13_i2pnet_v5_3_dense_token_set_dataset_report.json"
V6_ROWS = OUTPUTS / "stage13_i2pnet_multicam_semantic_cache.jsonl"
V6_REPORT = OUTPUTS / "stage13_i2pnet_multicam_semantic_cache_report.json"
V6_QUALITY = OUTPUTS / "stage13_i2pnet_multicam_semantic_cache_quality_audit.json"
VISIBILITY_ROWS = OUTPUTS / "stage13_i2pnet_visibility_guided_probe.jsonl"
VISIBILITY_REPORT = OUTPUTS / "stage13_i2pnet_visibility_guided_probe_audit.json"
STAGE10_1_TABLE = OUTPUTS / "stage13_i2pnet_stage10_1_transfer_table.json"
STAGE10_4_TABLE = OUTPUTS / "stage13_i2pnet_stage10_4_transfer_table.json"
POLICY_TABLE = OUTPUTS / "stage13_i2pnet_frozen_policy_table.json"
RAW_TRANSFER_REPORT = OUTPUTS / "stage13_i2pnet_policy_transfer_raw_report.json"


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def split_manifest(manifest: Path, chunk_size: int, target_rows: int) -> list[Path]:
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[str] = []
    with manifest.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(line)
            if len(rows) >= target_rows:
                break
    chunks: list[Path] = []
    for start in range(0, len(rows), chunk_size):
        chunk_id = start // chunk_size
        path = CHUNK_DIR / f"manifest_chunk_{chunk_id:03d}.jsonl"
        path.write_text("".join(rows[start : start + chunk_size]), encoding="utf-8")
        chunks.append(path)
    return chunks


def concat_jsonl(paths: list[Path], output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with output.open("w", encoding="utf-8") as out:
        for path in paths:
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        out.write(line)
                        rows += 1
    return rows


def filter_jsonl_by_candidate_ids(source: Path, id_source: Path, output: Path) -> int:
    keep_ids = {str(row.get("candidate_id") or "") for row in iter_jsonl(id_source)}
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with source.open(encoding="utf-8") as inp, output.open("w", encoding="utf-8") as out:
        for line in inp:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("candidate_id") or "") in keep_ids:
                out.write(line)
                rows += 1
    return rows


def command_done(outputs: list[Path], expected_rows: int | None = None) -> bool:
    if not all(path.exists() and path.stat().st_size > 0 for path in outputs):
        return False
    if outputs and outputs[0].suffix == ".jsonl" and count_jsonl(outputs[0]) == 0:
        return False
    if expected_rows is None:
        return True
    return count_jsonl(outputs[0]) >= expected_rows


def run_command(
    name: str,
    cmd: list[str],
    log_path: Path,
    heartbeat_s: int,
    *,
    fail_on_nonzero: bool = True,
) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(f"[stage13.i2pnet] start {name}", flush=True)
    print(f"[stage13.i2pnet] log: {rel(log_path)}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + " ".join(cmd) + "\n\n")
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        selector = selectors.DefaultSelector()
        selector.register(proc.stdout, selectors.EVENT_READ)
        last_heartbeat = time.time()
        while True:
            for key, _ in selector.select(timeout=1.0):
                line = key.fileobj.readline()
                if line:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
            return_code = proc.poll()
            now = time.time()
            if return_code is not None:
                rest = proc.stdout.read()
                if rest:
                    log.write(rest)
                    print(rest, end="", flush=True)
                break
            if now - last_heartbeat >= heartbeat_s:
                print(
                    f"[stage13.i2pnet] still running {name} elapsed={int(now - started)}s",
                    flush=True,
                )
                last_heartbeat = now
        selector.close()
    elapsed = round(time.time() - started, 3)
    print(f"[stage13.i2pnet] done {name} rc={return_code} elapsed={int(elapsed)}s", flush=True)
    if return_code != 0 and fail_on_nonzero:
        raise RuntimeError(f"{name} failed; see {log_path}")
    return {"name": name, "command": cmd, "log": rel(log_path), "return_code": return_code, "elapsed_s": elapsed}


def combine_v2_reports(report_paths: list[Path], output: Path, rows: int) -> dict[str, Any]:
    reports = [read_json(path) for path in report_paths]
    failures = []
    for report in reports:
        failures.extend(report.get("failures") or [])
    combined = {
        "schema_version": "calibguard.stage13_i2pnet_stage9_v2_combined_report.v1",
        "ready": bool(reports and all(report.get("ready") for report in reports) and not failures),
        "input_manifest": rel(MANIFEST),
        "input_candidates": str(CANDIDATES),
        "rows_requested": rows,
        "rows_written": sum(int(report.get("rows_written", 0) or 0) for report in reports),
        "skipped_no_temporal_window": sum(int(report.get("skipped_no_temporal_window", 0) or 0) for report in reports),
        "chunk_count": len(reports),
        "semantic_cache_disabled": True,
        "output": rel(STAGE9_V2),
        "report_chunks": [rel(path) for path in report_paths],
        "failure_count": len(failures),
        "failures": failures,
    }
    write_json(output, combined)
    return combined


def combine_v6_reports(report_paths: list[Path], output: Path, rows_path: Path, rows: int) -> dict[str, Any]:
    reports = [read_json(path) for path in report_paths]
    failures = []
    for report in reports:
        failures.extend(report.get("failures") or [])
    total_rows = count_jsonl(rows_path)
    ready = bool(reports and all(report.get("ready") for report in reports) and not failures and total_rows == rows * 5)
    combined = {
        "schema_version": "calibguard.stage13_i2pnet_v6_multicam_combined_report.v1",
        "ready": ready,
        "stage": "Stage 13 I2PNet non-front semantic cache",
        "input_manifest": rel(MANIFEST),
        "input_candidates": str(CANDIDATES),
        "rows_requested": rows,
        "expected_camera_rows": rows * 5,
        "camera_rows": total_rows,
        "chunk_count": len(reports),
        "semantic_cache_disabled": True,
        "output": rel(rows_path),
        "report_chunks": [rel(path) for path in report_paths],
        "failure_count": len(failures),
        "failures": failures,
        "state_marker": "audit_stage13_i2pnet_multicam_semantic_cache_quality" if ready else "repair_stage13_i2pnet_multicam_semantic_cache",
    }
    write_json(output, combined)
    return combined


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--candidates", type=Path, default=CANDIDATES)
    parser.add_argument("--stage5-labels", type=Path, default=LABELS)
    parser.add_argument("--target-rows", type=int, default=6019)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--semantic-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--heartbeat-s", type=int, default=30)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--skip-front", action="store_true")
    parser.add_argument("--skip-derived", action="store_true")
    parser.add_argument("--skip-v6", action="store_true")
    parser.add_argument("--skip-policy", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    chunks = split_manifest(args.manifest, args.chunk_size, args.target_rows)
    steps: list[dict[str, Any]] = []
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    v2_chunks: list[Path] = []
    v2_reports: list[Path] = []
    if not args.skip_front:
        for chunk_index, chunk_path in enumerate(chunks):
            start_index = chunk_index * args.chunk_size
            row_count = count_jsonl(chunk_path)
            v2_out = CHUNK_DIR / f"stage9_v2_chunk_{chunk_index:03d}.jsonl"
            v2_report = CHUNK_DIR / f"stage9_v2_chunk_{chunk_index:03d}_report.json"
            if not (args.skip_existing and command_done([v2_out, v2_report])):
                steps.append(
                    run_command(
                        f"front_temporal_chunk_{chunk_index:03d}",
                        [
                            sys.executable,
                            "scripts/run_target_semantic_temporal_evidence.py",
                            "--candidates",
                            str(args.candidates),
                            "--manifest",
                            str(args.manifest),
                            "--start-index",
                            str(start_index),
                            "--max-rows",
                            str(row_count),
                            "--output",
                            str(v2_out),
                            "--report",
                            str(v2_report),
                            "--semantic-local-files-only",
                            "--semantic-device",
                            args.semantic_device,
                            "--disable-semantic-cache",
                        ],
                        LOG_DIR / f"front_temporal_chunk_{chunk_index:03d}.log",
                        args.heartbeat_s,
                    )
                )
            v2_chunks.append(v2_out)
            v2_reports.append(v2_report)
        concat_jsonl(v2_chunks, STAGE9_V2)
        combine_v2_reports(v2_reports, STAGE9_V2_REPORT, args.target_rows)

    if not args.skip_derived:
        dense_source = OUTPUTS / "stage13_i2pnet_stage9_v2_dense_source.jsonl"
        derived_commands = [
            (
                "v3_raw_geometric",
                [
                    sys.executable,
                    "scripts/generate_stage9_v3_raw_geometric_evidence.py",
                    "--evidence",
                    str(STAGE9_V2),
                    "--output",
                    str(V3_RAW),
                    "--report",
                    str(V3_RAW_REPORT),
                ],
                [V3_RAW, V3_RAW_REPORT],
                False,
            ),
            (
                "v4_multisweep_3d",
                [
                    sys.executable,
                    "scripts/generate_stage9_v4_multisweep_3d_occupancy_evidence.py",
                    "--source-evidence",
                    str(dense_source),
                    "--candidates",
                    str(args.candidates),
                    "--output",
                    str(V4_3D),
                    "--report",
                    str(V4_3D_REPORT),
                ],
                [V4_3D, V4_3D_REPORT],
                True,
            ),
            (
                "v5_full_sensor",
                [
                    sys.executable,
                    "scripts/generate_stage9_v5_full_sensor_feature_cache.py",
                    "--stage9-v2",
                    str(dense_source),
                    "--stage9-v31",
                    str(V3_RAW),
                    "--stage9-v4",
                    str(V4_3D),
                    "--output",
                    str(V5_FULL),
                    "--report",
                    str(V5_FULL_REPORT),
                ],
                [V5_FULL, V5_FULL_REPORT],
                True,
            ),
            (
                "v5_1_local_alignment",
                [
                    sys.executable,
                    "scripts/generate_stage9_v5_1_local_alignment_feature_cache.py",
                    "--stage9-v2",
                    str(dense_source),
                    "--stage9-v31",
                    str(V3_RAW),
                    "--stage9-v4",
                    str(V4_3D),
                    "--stage9-v5",
                    str(V5_FULL),
                    "--output",
                    str(V5_1),
                    "--report",
                    str(V5_1_REPORT),
                ],
                [V5_1, V5_1_REPORT],
                True,
            ),
            (
                "v5_3_dense_token_set",
                [
                    sys.executable,
                    "scripts/generate_stage9_v5_3_dense_token_set_dataset.py",
                    "--source-evidence",
                    str(dense_source),
                    "--stage9-v5",
                    str(V5_FULL),
                    "--stage9-v5-1",
                    str(V5_1),
                    "--candidates",
                    str(args.candidates),
                    "--output",
                    str(V5_3),
                    "--report",
                    str(V5_3_REPORT),
                    "--semantic-local-files-only",
                    "--semantic-device",
                    args.semantic_device,
                    "--semantic-on-the-fly-no-cache",
                ],
                [V5_3, V5_3_REPORT],
                False,
            ),
        ]
        for name, cmd, outputs, fail_on_nonzero in derived_commands:
            if args.skip_existing and command_done(outputs):
                continue
            result = run_command(name, cmd, LOG_DIR / f"{name}.log", args.heartbeat_s, fail_on_nonzero=fail_on_nonzero)
            if name == "v3_raw_geometric":
                if count_jsonl(V3_RAW) <= 0:
                    raise RuntimeError("v3_raw_geometric produced no usable rows")
                rows = filter_jsonl_by_candidate_ids(STAGE9_V2, V3_RAW, dense_source)
                result["accepted_partial_v3_for_dense_branch"] = True
                result["dense_source"] = rel(dense_source)
                result["dense_source_rows"] = rows
            steps.append(result)
        if not dense_source.exists():
            filter_jsonl_by_candidate_ids(STAGE9_V2, V3_RAW, dense_source)

    v6_chunks: list[Path] = []
    v6_reports: list[Path] = []
    if not args.skip_v6:
        for chunk_index, chunk_path in enumerate(chunks):
            row_count = count_jsonl(chunk_path)
            v6_out = CHUNK_DIR / f"v6_multicam_chunk_{chunk_index:03d}.jsonl"
            v6_report = CHUNK_DIR / f"v6_multicam_chunk_{chunk_index:03d}_report.json"
            if not (args.skip_existing and command_done([v6_out, v6_report])):
                steps.append(
                    run_command(
                        f"v6_multicam_chunk_{chunk_index:03d}",
                        [
                            sys.executable,
                            "scripts/generate_stage9_v6_multicam_semantic_cache_probe.py",
                            "--selection-mode",
                            "ordinary_all",
                            "--ordinary-token-set",
                            str(chunk_path),
                            "--stage5-labels",
                            str(args.stage5_labels),
                            "--candidates",
                            str(args.candidates),
                            "--max-ordinary-rows",
                            str(row_count),
                            "--output",
                            str(v6_out),
                            "--report",
                            str(v6_report),
                            "--semantic-local-files-only",
                            "--semantic-device",
                            args.semantic_device,
                            "--disable-semantic-cache",
                        ],
                        LOG_DIR / f"v6_multicam_chunk_{chunk_index:03d}.log",
                        args.heartbeat_s,
                    )
                )
            v6_chunks.append(v6_out)
            v6_reports.append(v6_report)
        concat_jsonl(v6_chunks, V6_ROWS)
        combine_v6_reports(v6_reports, V6_REPORT, V6_ROWS, args.target_rows)

    if not args.skip_policy:
        policy_steps = [
            (
                "v6_quality",
                [
                    sys.executable,
                    "scripts/audit_stage9_v6_multicam_semantic_cache_quality.py",
                    "--rows",
                    str(V6_ROWS),
                    "--probe-report",
                    str(V6_REPORT),
                    "--output",
                    str(V6_QUALITY),
                ],
                [V6_QUALITY],
                True,
            ),
            (
                "v6_visibility",
                [
                    sys.executable,
                    "scripts/audit_stage9_v6_visibility_guided_dense_correspondence_probe.py",
                    "--rows",
                    str(V6_ROWS),
                    "--quality-audit",
                    str(V6_QUALITY),
                    "--stage5-labels",
                    str(args.stage5_labels),
                    "--output",
                    str(VISIBILITY_ROWS),
                    "--report",
                    str(VISIBILITY_REPORT),
                ],
                [VISIBILITY_ROWS, VISIBILITY_REPORT],
                True,
            ),
            (
                "stage13_i2pnet_policy_transfer",
                [
                    sys.executable,
                    "scripts/audit_stage10_9_controlled_wider_policy_transfer.py",
                    "--v6-rows",
                    str(VISIBILITY_ROWS),
                    "--cache-report",
                    str(V6_REPORT),
                    "--quality-audit",
                    str(V6_QUALITY),
                    "--visibility-audit",
                    str(VISIBILITY_REPORT),
                    "--v5-3-token-set",
                    str(V5_3),
                    "--stage5-labels",
                    str(args.stage5_labels),
                    "--stage9-v2-evidence",
                    str(STAGE9_V2),
                    "--source-scope",
                    "i2pnet_val_frozen_transfer",
                    "--expected-min-rows",
                    str(args.target_rows),
                    "--stage10-1-transfer-table",
                    str(STAGE10_1_TABLE),
                    "--stage10-4-transfer-table",
                    str(STAGE10_4_TABLE),
                    "--policy-table",
                    str(POLICY_TABLE),
                    "--report",
                    str(RAW_TRANSFER_REPORT),
                ],
                [POLICY_TABLE, RAW_TRANSFER_REPORT],
                False,
            ),
            (
                "stage13_i2pnet_audit",
                [sys.executable, "scripts/audit_stage13_i2pnet_frozen_policy_transfer.py"],
                [OUTPUTS / "stage13_i2pnet_frozen_policy_transfer_report.json"],
                True,
            ),
            (
                "stage13_generalization_addendum",
                [sys.executable, "scripts/audit_stage13_generalization_addendum.py"],
                [OUTPUTS / "stage13_generalization_addendum_report.json"],
                True,
            ),
        ]
        for name, cmd, outputs, fail_on_nonzero in policy_steps:
            if args.skip_existing and name not in {"stage13_i2pnet_audit", "stage13_generalization_addendum"} and command_done(outputs):
                continue
            steps.append(run_command(name, cmd, LOG_DIR / f"{name}.log", args.heartbeat_s, fail_on_nonzero=fail_on_nonzero))

    report = {
        "schema_version": "calibguard.stage13_i2pnet_frozen_transfer_run.v1",
        "ready": True,
        "manifest": rel(args.manifest),
        "candidates": str(args.candidates),
        "stage5_labels": rel(args.stage5_labels),
        "target_rows": args.target_rows,
        "chunk_size": args.chunk_size,
        "outputs": {
            "stage9_v2": rel(STAGE9_V2),
            "v5_3_token_set": rel(V5_3),
            "v6_rows": rel(V6_ROWS),
            "visibility_rows": rel(VISIBILITY_ROWS),
            "policy_table": rel(POLICY_TABLE),
            "raw_transfer_report": rel(RAW_TRANSFER_REPORT),
            "stage13_audit_report": rel(OUTPUTS / "stage13_i2pnet_frozen_policy_transfer_report.json"),
        },
        "row_counts": {
            "manifest": count_jsonl(args.manifest),
            "stage9_v2": count_jsonl(STAGE9_V2),
            "v5_3_token_set": count_jsonl(V5_3),
            "v6_camera_rows": count_jsonl(V6_ROWS),
            "visibility_rows": count_jsonl(VISIBILITY_ROWS),
        },
        "steps": steps,
    }
    write_json(RUN_REPORT, report)
    print(json.dumps({"ready": True, "row_counts": report["row_counts"], "output": rel(RUN_REPORT)}, indent=2))


if __name__ == "__main__":
    main()
