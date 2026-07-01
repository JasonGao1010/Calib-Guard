#!/usr/bin/env python3
"""Run Stage18I I2PNet-natural frozen-policy audit.

The runner materializes pre-writeback evidence for the Stage18H rank0
I2PNet-natural common-input manifest, then applies the frozen Stage10
CalibGuard-Rule through the existing transfer interface. It never changes
policy thresholds and keeps semantic cache writes disabled.
"""

from __future__ import annotations

import argparse
import csv
import json
import selectors
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
SEMANTIC_CACHE_DIR = DATA_ROOT / "cache" / "semantic_segmentation"

DEFAULT_MANIFEST = OUTPUTS / "stage18h_i2pnet_natural_direct_metric_harm_manifest.jsonl"
DEFAULT_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "i2pnet_natural_candidates_nuscenes_trainval.jsonl"
DEFAULT_STAGE18H_LABELS = OUTPUTS / "stage18h_i2pnet_natural_effect_labels.csv"
TARGET_ROWS = 34149
RISK_NAME_BY_ID = {
    "R0": "R0_nuscenes_match_uniform",
    "R1": "R1_nuscenes_nds_recall_quality_proxy",
    "R2": "R2_strict_localization",
    "R3": "R3_vru_safety",
    "R4": "R4_precision_pressure",
    "R5": "R5_confidence_quality",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--stage18h-labels", type=Path, default=DEFAULT_STAGE18H_LABELS)
    parser.add_argument("--target-rows", type=int, default=TARGET_ROWS)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--parallel-chunks", type=int, default=1)
    parser.add_argument("--semantic-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--missing-evidence-action", choices=("defer",), default="defer")
    parser.add_argument("--heartbeat-s", type=int, default=30)
    parser.add_argument("--output-prefix", default="stage18i_i2pnet_natural")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--skip-front", action="store_true")
    parser.add_argument("--skip-derived", action="store_true")
    parser.add_argument("--skip-v6", action="store_true")
    parser.add_argument("--skip-policy", action="store_true")
    parser.add_argument("--skip-audit", action="store_true")
    return parser.parse_args()


def out(prefix: str, name: str) -> Path:
    return OUTPUTS / f"{prefix}_{name}"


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


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def path_size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                continue
    return total


def semantic_cache_stats() -> dict[str, Any]:
    count = 0
    total = 0
    if SEMANTIC_CACHE_DIR.exists():
        for item in SEMANTIC_CACHE_DIR.rglob("*.npz"):
            if not item.is_file():
                continue
            count += 1
            try:
                total += item.stat().st_size
            except OSError:
                continue
    return {"files": count, "bytes": total, "gb": round(total / 1024 / 1024 / 1024, 3)}


def disk_snapshot() -> dict[str, Any]:
    anchor = OUTPUTS if OUTPUTS.exists() else ROOT
    usage = shutil.disk_usage(anchor)
    return {
        "output_root": str(OUTPUTS),
        "root_free_gb": round(usage.free / 1024 / 1024 / 1024, 3),
        "outputs_gb": round(path_size(OUTPUTS) / 1024 / 1024 / 1024, 3),
        "semantic_cache": semantic_cache_stats(),
    }


def command_done(outputs: list[Path], expected_rows: int | None = None) -> bool:
    if not all(path.exists() and path.stat().st_size > 0 for path in outputs):
        return False
    if expected_rows is not None and outputs and outputs[0].suffix == ".jsonl":
        return count_jsonl(outputs[0]) >= expected_rows
    return True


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
    before = disk_snapshot()
    print(f"[stage18i] start {name}", flush=True)
    print(f"[stage18i] log: {rel(log_path)}", flush=True)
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
                snap = disk_snapshot()
                print(
                    f"[stage18i] still running {name} elapsed={int(now - started)}s "
                    f"outputs={snap['outputs_gb']}GB "
                    f"semantic_cache={snap['semantic_cache']['gb']}GB/"
                    f"{snap['semantic_cache']['files']}files",
                    flush=True,
                )
                last_heartbeat = now
        selector.close()
    elapsed = round(time.time() - started, 3)
    after = disk_snapshot()
    result = {
        "name": name,
        "command": cmd,
        "log": rel(log_path),
        "return_code": return_code,
        "elapsed_s": elapsed,
        "disk_before": before,
        "disk_after": after,
        "semantic_cache_file_delta": after["semantic_cache"]["files"] - before["semantic_cache"]["files"],
        "semantic_cache_byte_delta": after["semantic_cache"]["bytes"] - before["semantic_cache"]["bytes"],
    }
    print(f"[stage18i] done {name} rc={return_code} elapsed={int(elapsed)}s", flush=True)
    if return_code != 0 and fail_on_nonzero:
        raise RuntimeError(f"{name} failed; see {log_path}")
    return result


def run_commands_parallel(
    jobs: list[tuple[str, list[str], Path]],
    heartbeat_s: int,
    max_workers: int,
) -> list[dict[str, Any]]:
    if max_workers <= 1 or len(jobs) <= 1:
        return [run_command(name, cmd, log, heartbeat_s) for name, cmd, log in jobs]
    pending = list(jobs)
    running: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    last_heartbeat = time.time()

    def start_next() -> None:
        name, cmd, log_path = pending.pop(0)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        before = disk_snapshot()
        log = log_path.open("w", encoding="utf-8")
        log.write("$ " + " ".join(cmd) + "\n\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True, bufsize=1)
        running.append({"name": name, "cmd": cmd, "log_path": log_path, "log": log, "proc": proc, "started": time.time(), "disk_before": before})
        print(f"[stage18i] start {name}", flush=True)
        print(f"[stage18i] log: {rel(log_path)}", flush=True)

    while pending and len(running) < max_workers:
        start_next()
    while running:
        now = time.time()
        finished: list[int] = []
        for index, item in enumerate(running):
            proc = item["proc"]
            return_code = proc.poll()
            if return_code is None:
                continue
            item["log"].flush()
            item["log"].close()
            after = disk_snapshot()
            elapsed = round(time.time() - float(item["started"]), 3)
            result = {
                "name": item["name"],
                "command": item["cmd"],
                "log": rel(item["log_path"]),
                "return_code": return_code,
                "elapsed_s": elapsed,
                "disk_before": item["disk_before"],
                "disk_after": after,
                "semantic_cache_file_delta": after["semantic_cache"]["files"] - item["disk_before"]["semantic_cache"]["files"],
                "semantic_cache_byte_delta": after["semantic_cache"]["bytes"] - item["disk_before"]["semantic_cache"]["bytes"],
            }
            print(f"[stage18i] done {item['name']} rc={return_code} elapsed={int(elapsed)}s", flush=True)
            results.append(result)
            finished.append(index)
        for index in reversed(finished):
            running.pop(index)
        while pending and len(running) < max_workers:
            start_next()
        failed = [result for result in results if int(result["return_code"]) != 0]
        if failed:
            for item in running:
                item["proc"].terminate()
                item["log"].close()
            raise RuntimeError(f"{failed[0]['name']} failed; see {failed[0]['log']}")
        if running and now - last_heartbeat >= heartbeat_s:
            snap = disk_snapshot()
            active = ",".join(str(item["name"]) for item in running)
            print(
                f"[stage18i] still running parallel chunks active={len(running)} "
                f"pending={len(pending)} names={active} outputs={snap['outputs_gb']}GB",
                flush=True,
            )
            last_heartbeat = now
        time.sleep(1.0)
    return sorted(results, key=lambda item: str(item.get("name") or ""))


def split_manifest(manifest: Path, chunk_dir: Path, chunk_size: int, target_rows: int) -> list[Path]:
    chunk_dir.mkdir(parents=True, exist_ok=True)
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
        path = chunk_dir / f"manifest_chunk_{chunk_id:03d}.jsonl"
        path.write_text("".join(rows[start : start + chunk_size]), encoding="utf-8")
        chunks.append(path)
    return chunks


def concat_jsonl(paths: list[Path], output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with output.open("w", encoding="utf-8") as out_handle:
        for path in paths:
            with path.open(encoding="utf-8") as in_handle:
                for line in in_handle:
                    if line.strip():
                        out_handle.write(line)
                        rows += 1
    return rows


def filter_jsonl_by_candidate_ids(source: Path, id_source: Path, output: Path) -> int:
    keep_ids = {str(row.get("candidate_id") or "") for row in iter_jsonl(id_source)}
    rows = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open(encoding="utf-8") as inp, output.open("w", encoding="utf-8") as out_handle:
        for line in inp:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("candidate_id") or "") in keep_ids:
                out_handle.write(line)
                rows += 1
    return rows


def selected_manifest_ids(chunks: list[Path]) -> set[str]:
    ids: set[str] = set()
    for chunk in chunks:
        for row in iter_jsonl(chunk):
            candidate_id = str(row.get("candidate_id") or "")
            if candidate_id:
                ids.add(candidate_id)
    return ids


def label_payload(label: str, delta: Any = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"label": label}
    if delta not in (None, ""):
        try:
            payload["risk_delta"] = float(delta)
        except (TypeError, ValueError):
            pass
    return payload


def prepare_stage5_labels(stage18h_labels: Path, chunks: list[Path], output: Path) -> dict[str, Any]:
    keep_ids = selected_manifest_ids(chunks)
    rows_written = 0
    counts: dict[str, int] = {}
    missing = set(keep_ids)
    output.parent.mkdir(parents=True, exist_ok=True)
    with stage18h_labels.open(encoding="utf-8", newline="") as in_handle, output.open("w", encoding="utf-8") as out_handle:
        reader = csv.DictReader(in_handle)
        for row in reader:
            candidate_id = str(row.get("candidate_id") or "")
            if candidate_id not in keep_ids:
                continue
            primary = str(row.get("stage18h_primary_effect_label") or row.get("semantic_effect_label") or "missing")
            counts[primary] = counts.get(primary, 0) + 1
            risk_labels = {
                RISK_NAME_BY_ID["R0"]: label_payload(primary, row.get("DeltaH")),
                RISK_NAME_BY_ID["R1"]: label_payload(str(row.get("R1_label") or "missing")),
                RISK_NAME_BY_ID["R2"]: label_payload(str(row.get("R2_label") or "missing")),
                RISK_NAME_BY_ID["R3"]: label_payload(str(row.get("R3_label") or "missing")),
                RISK_NAME_BY_ID["R4"]: label_payload(str(row.get("R4_label") or "missing")),
                RISK_NAME_BY_ID["R5"]: label_payload(str(row.get("R5_label") or "missing")),
            }
            out = {
                "schema_version": "calibguard.stage18i_i2pnet_natural_stage5_label_adapter.v1",
                "candidate_id": candidate_id,
                "sample_token": row.get("sample_token"),
                "split": "i2pnet_natural_common_input_rank0",
                "stage5_primary_risk": RISK_NAME_BY_ID["R0"],
                "stage5_primary_effect_label": primary,
                "semantic_effect_label": primary,
                "risk_optimal_labels": risk_labels,
                "labels_used_for_policy_execution": False,
                "source_stage18h_labels": rel(stage18h_labels),
                "claim_boundary": "Stage18H labels copied for Stage18I offline audit only.",
            }
            out_handle.write(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n")
            rows_written += 1
            missing.discard(candidate_id)
    return {
        "output": rel(output),
        "rows_written": rows_written,
        "expected_rows": len(keep_ids),
        "label_counts": counts,
        "missing_label_rows": len(missing),
        "first_missing_ids": sorted(missing)[:10],
    }


def combine_reports(report_paths: list[Path], output: Path, rows_path: Path, target_rows: int, schema: str) -> dict[str, Any]:
    reports = [read_json(path) for path in report_paths]
    failures: list[str] = []
    for report in reports:
        failures.extend(report.get("failures") or [])
    rows_written = count_jsonl(rows_path)
    report = {
        "schema_version": schema,
        "ready": bool(reports and all(report.get("ready") for report in reports) and not failures),
        "rows_requested": target_rows,
        "rows_written": rows_written,
        "chunk_count": len(reports),
        "output": rel(rows_path),
        "report_chunks": [rel(path) for path in report_paths],
        "failure_count": len(failures),
        "failures": failures,
    }
    write_json(output, report)
    return report


def combine_v6_report(report_paths: list[Path], output: Path, rows_path: Path, target_rows: int) -> dict[str, Any]:
    reports = [read_json(path) for path in report_paths]
    failures: list[str] = []
    for report in reports:
        failures.extend(report.get("failures") or [])
    camera_rows = count_jsonl(rows_path)
    report = {
        "schema_version": "calibguard.stage18i_i2pnet_natural_v6_multicam_combined_report.v1",
        "ready": bool(reports and all(report.get("ready") for report in reports) and not failures and camera_rows == target_rows * 5),
        "rows_requested": target_rows,
        "expected_camera_rows": target_rows * 5,
        "camera_rows": camera_rows,
        "chunk_count": len(reports),
        "semantic_cache_disabled": True,
        "output": rel(rows_path),
        "report_chunks": [rel(path) for path in report_paths],
        "failure_count": len(failures),
        "failures": failures,
    }
    write_json(output, report)
    return report


def main() -> None:
    args = parse_args()
    args.parallel_chunks = max(1, int(args.parallel_chunks))
    prefix = args.output_prefix
    chunk_dir = out(prefix, "chunks")
    log_dir = out(prefix, "chunk_logs")
    run_report = out(prefix, "run_report.json")
    log_dir.mkdir(parents=True, exist_ok=True)
    chunks = split_manifest(args.manifest, chunk_dir, args.chunk_size, args.target_rows)
    target_rows = sum(count_jsonl(chunk) for chunk in chunks)
    if target_rows != args.target_rows:
        raise SystemExit(f"manifest target rows {target_rows} != requested {args.target_rows}")
    steps: list[dict[str, Any]] = []
    start_snapshot = disk_snapshot()

    stage5_labels = out(prefix, "stage5_labels.jsonl")
    label_report = prepare_stage5_labels(args.stage18h_labels, chunks, stage5_labels)
    if label_report["rows_written"] != target_rows:
        raise SystemExit(f"Stage18I label adapter incomplete: {label_report}")

    stage9_v2 = out(prefix, "stage9_v2.jsonl")
    stage9_v2_report = out(prefix, "stage9_v2_report.json")
    if not args.skip_front:
        v2_chunks: list[Path] = []
        v2_reports: list[Path] = []
        front_jobs: list[tuple[str, list[str], Path]] = []
        for chunk_index, chunk_path in enumerate(chunks):
            start_index = chunk_index * args.chunk_size
            row_count = count_jsonl(chunk_path)
            v2_out = chunk_dir / f"stage9_v2_chunk_{chunk_index:03d}.jsonl"
            v2_report = chunk_dir / f"stage9_v2_chunk_{chunk_index:03d}_report.json"
            if not (args.skip_existing and command_done([v2_out, v2_report])):
                front_jobs.append(
                    (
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
                        log_dir / f"front_temporal_chunk_{chunk_index:03d}.log",
                    )
                )
            v2_chunks.append(v2_out)
            v2_reports.append(v2_report)
        if front_jobs:
            steps.extend(run_commands_parallel(front_jobs, args.heartbeat_s, args.parallel_chunks))
        concat_jsonl(v2_chunks, stage9_v2)
        combine_reports(
            v2_reports,
            stage9_v2_report,
            stage9_v2,
            target_rows,
            "calibguard.stage18i_i2pnet_natural_stage9_v2_combined_report.v1",
        )

    if not args.skip_derived:
        v3_raw = out(prefix, "v3_raw_geometric.jsonl")
        v3_raw_report = out(prefix, "v3_raw_geometric_report.json")
        dense_source = out(prefix, "stage9_v2_dense_source.jsonl")
        v4_3d = out(prefix, "v4_multisweep_3d_occupancy.jsonl")
        v4_3d_report = out(prefix, "v4_multisweep_3d_occupancy_report.json")
        v5_full = out(prefix, "v5_full_sensor.jsonl")
        v5_full_report = out(prefix, "v5_full_sensor_report.json")
        v5_1 = out(prefix, "v5_1_local_alignment.jsonl")
        v5_1_report = out(prefix, "v5_1_local_alignment_report.json")
        v5_3 = out(prefix, "v5_3_dense_token_set_dataset.jsonl")
        v5_3_report = out(prefix, "v5_3_dense_token_set_dataset_report.json")
        derived_commands: list[tuple[str, list[str], list[Path], bool]] = [
            (
                "v3_raw_geometric",
                [
                    sys.executable,
                    "scripts/generate_stage9_v3_raw_geometric_evidence.py",
                    "--evidence",
                    str(stage9_v2),
                    "--output",
                    str(v3_raw),
                    "--report",
                    str(v3_raw_report),
                ],
                [v3_raw, v3_raw_report],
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
                    str(v4_3d),
                    "--report",
                    str(v4_3d_report),
                ],
                [v4_3d, v4_3d_report],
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
                    str(v3_raw),
                    "--stage9-v4",
                    str(v4_3d),
                    "--output",
                    str(v5_full),
                    "--report",
                    str(v5_full_report),
                ],
                [v5_full, v5_full_report],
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
                    str(v3_raw),
                    "--stage9-v4",
                    str(v4_3d),
                    "--stage9-v5",
                    str(v5_full),
                    "--output",
                    str(v5_1),
                    "--report",
                    str(v5_1_report),
                ],
                [v5_1, v5_1_report],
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
                    str(v5_full),
                    "--stage9-v5-1",
                    str(v5_1),
                    "--candidates",
                    str(args.candidates),
                    "--output",
                    str(v5_3),
                    "--report",
                    str(v5_3_report),
                    "--semantic-local-files-only",
                    "--semantic-device",
                    args.semantic_device,
                    "--semantic-on-the-fly-no-cache",
                ],
                [v5_3, v5_3_report],
                False,
            ),
        ]
        for name, cmd, outputs, fail_on_nonzero in derived_commands:
            if args.skip_existing and command_done(outputs):
                continue
            result = run_command(name, cmd, log_dir / f"{name}.log", args.heartbeat_s, fail_on_nonzero=fail_on_nonzero)
            if name == "v3_raw_geometric":
                if count_jsonl(v3_raw) <= 0:
                    raise RuntimeError("v3_raw_geometric produced no usable rows")
                dense_rows = filter_jsonl_by_candidate_ids(stage9_v2, v3_raw, dense_source)
                result["accepted_partial_v3_for_dense_branch"] = True
                result["dense_source"] = rel(dense_source)
                result["dense_source_rows"] = dense_rows
            steps.append(result)
        if not dense_source.exists():
            filter_jsonl_by_candidate_ids(stage9_v2, v3_raw, dense_source)

    v6_rows = out(prefix, "multicam_semantic_cache.jsonl")
    v6_report = out(prefix, "multicam_semantic_cache_report.json")
    if not args.skip_v6:
        v6_chunks: list[Path] = []
        v6_reports: list[Path] = []
        v6_jobs: list[tuple[str, list[str], Path]] = []
        for chunk_index, chunk_path in enumerate(chunks):
            row_count = count_jsonl(chunk_path)
            v6_out = chunk_dir / f"v6_multicam_chunk_{chunk_index:03d}.jsonl"
            per_report = chunk_dir / f"v6_multicam_chunk_{chunk_index:03d}_report.json"
            if not (args.skip_existing and command_done([v6_out, per_report], expected_rows=row_count * 5)):
                v6_jobs.append(
                    (
                        f"v6_multicam_chunk_{chunk_index:03d}",
                        [
                            sys.executable,
                            "scripts/generate_stage9_v6_multicam_semantic_cache_probe.py",
                            "--selection-mode",
                            "ordinary_all",
                            "--ordinary-token-set",
                            str(chunk_path),
                            "--stage5-labels",
                            str(stage5_labels),
                            "--candidates",
                            str(args.candidates),
                            "--max-ordinary-rows",
                            str(row_count),
                            "--output",
                            str(v6_out),
                            "--report",
                            str(per_report),
                            "--semantic-local-files-only",
                            "--semantic-device",
                            args.semantic_device,
                            "--disable-semantic-cache",
                        ],
                        log_dir / f"v6_multicam_chunk_{chunk_index:03d}.log",
                    )
                )
            v6_chunks.append(v6_out)
            v6_reports.append(per_report)
        if v6_jobs:
            steps.extend(run_commands_parallel(v6_jobs, args.heartbeat_s, args.parallel_chunks))
        concat_jsonl(v6_chunks, v6_rows)
        combine_v6_report(v6_reports, v6_report, v6_rows, target_rows)

    if not args.skip_policy:
        v5_3 = out(prefix, "v5_3_dense_token_set_dataset.jsonl")
        v6_quality = out(prefix, "multicam_semantic_cache_quality_audit.json")
        visibility_rows = out(prefix, "visibility_guided_probe.jsonl")
        visibility_report = out(prefix, "visibility_guided_probe_audit.json")
        stage10_1_table = out(prefix, "stage10_1_transfer_table.json")
        stage10_4_table = out(prefix, "stage10_4_transfer_table.json")
        policy_table = out(prefix, "frozen_policy_table.json")
        raw_transfer_report = out(prefix, "policy_transfer_raw_report.json")
        policy_steps: list[tuple[str, list[str], list[Path], bool]] = [
            (
                "v6_quality",
                [
                    sys.executable,
                    "scripts/audit_stage9_v6_multicam_semantic_cache_quality.py",
                    "--rows",
                    str(v6_rows),
                    "--probe-report",
                    str(v6_report),
                    "--output",
                    str(v6_quality),
                ],
                [v6_quality],
                True,
            ),
            (
                "v6_visibility",
                [
                    sys.executable,
                    "scripts/audit_stage9_v6_visibility_guided_dense_correspondence_probe.py",
                    "--rows",
                    str(v6_rows),
                    "--quality-audit",
                    str(v6_quality),
                    "--stage5-labels",
                    str(stage5_labels),
                    "--output",
                    str(visibility_rows),
                    "--report",
                    str(visibility_report),
                ],
                [visibility_rows, visibility_report],
                True,
            ),
            (
                "stage18i_policy_transfer",
                [
                    sys.executable,
                    "scripts/audit_stage10_9_controlled_wider_policy_transfer.py",
                    "--v6-rows",
                    str(visibility_rows),
                    "--cache-report",
                    str(v6_report),
                    "--quality-audit",
                    str(v6_quality),
                    "--visibility-audit",
                    str(visibility_report),
                    "--v5-3-token-set",
                    str(v5_3),
                    "--stage5-labels",
                    str(stage5_labels),
                    "--stage9-v2-evidence",
                    str(stage9_v2),
                    "--missing-evidence-action",
                    args.missing_evidence_action,
                    "--source-scope",
                    "stage18i_i2pnet_natural_full_common_input",
                    "--expected-min-rows",
                    str(target_rows),
                    "--stage10-1-transfer-table",
                    str(stage10_1_table),
                    "--stage10-4-transfer-table",
                    str(stage10_4_table),
                    "--policy-table",
                    str(policy_table),
                    "--report",
                    str(raw_transfer_report),
                ],
                [policy_table, raw_transfer_report],
                False,
            ),
        ]
        for name, cmd, outputs, fail_on_nonzero in policy_steps:
            if args.skip_existing and command_done(outputs):
                continue
            steps.append(run_command(name, cmd, log_dir / f"{name}.log", args.heartbeat_s, fail_on_nonzero=fail_on_nonzero))

    if not args.skip_audit:
        policy_table = out(prefix, "frozen_policy_table.json")
        raw_transfer_report = out(prefix, "policy_transfer_raw_report.json")
        audit_cmd = [
            sys.executable,
            "scripts/audit_stage18i_i2pnet_natural_frozen_policy.py",
            "--policy-table",
            str(policy_table),
            "--raw-report",
            str(raw_transfer_report),
            "--stage5-labels",
            str(stage5_labels),
            "--stage9-v2",
            str(stage9_v2),
            "--v5-3-token-set",
            str(out(prefix, "v5_3_dense_token_set_dataset.jsonl")),
            "--v6-rows",
            str(v6_rows),
            "--visibility-rows",
            str(out(prefix, "visibility_guided_probe.jsonl")),
            "--expected-rows",
            str(target_rows),
            "--frozen-audit",
            str(out(prefix, "frozen_policy_audit.csv")),
            "--bucket-composition",
            str(out(prefix, "bucket_composition.csv")),
            "--magnitude-evidence-shift",
            str(out(prefix, "magnitude_evidence_shift.csv")),
            "--compatible-diagnostic",
            str(out(prefix, "compatible_diagnostic.csv")),
            "--report",
            str(out(prefix, "transfer_report.json")),
            "--audit-md",
            str(out(prefix, "transfer_audit.md")),
        ]
        steps.append(run_command("stage18i_audit", audit_cmd, log_dir / "stage18i_audit.log", args.heartbeat_s))

    final_snapshot = disk_snapshot()
    transfer_report = read_json(out(prefix, "transfer_report.json"))
    raw_report = read_json(out(prefix, "policy_transfer_raw_report.json"))
    semantic_cache_file_delta = final_snapshot["semantic_cache"]["files"] - start_snapshot["semantic_cache"]["files"]
    report = {
        "schema_version": "calibguard.stage18i_i2pnet_natural_run_report.v1",
        "ready": bool(transfer_report.get("ready")) and semantic_cache_file_delta == 0,
        "stage": "stage18i_i2pnet_natural_frozen_policy_audit",
        "manifest": rel(args.manifest),
        "candidates": str(args.candidates),
        "stage18h_labels": rel(args.stage18h_labels),
        "stage5_label_adapter": label_report,
        "target_rows": target_rows,
        "chunk_size": args.chunk_size,
        "parallel_chunks": args.parallel_chunks,
        "missing_evidence_action": args.missing_evidence_action,
        "semantic_cache_writes_disabled": True,
        "semantic_cache_file_delta": semantic_cache_file_delta,
        "semantic_cache_byte_delta": final_snapshot["semantic_cache"]["bytes"] - start_snapshot["semantic_cache"]["bytes"],
        "start_snapshot": start_snapshot,
        "final_snapshot": final_snapshot,
        "row_counts": {
            "stage9_v2": count_jsonl(stage9_v2),
            "v5_3_token_set": count_jsonl(out(prefix, "v5_3_dense_token_set_dataset.jsonl")),
            "v6_camera_rows": count_jsonl(v6_rows),
            "visibility_rows": count_jsonl(out(prefix, "visibility_guided_probe.jsonl")),
            "policy_rows": len((read_json(out(prefix, "frozen_policy_table.json")).get("rows") or [])),
        },
        "raw_transfer_ready": raw_report.get("ready"),
        "transfer_status": transfer_report.get("transfer_status"),
        "accepted_counts": transfer_report.get("accepted_counts"),
        "outputs": {
            "raw_transfer_report": rel(out(prefix, "policy_transfer_raw_report.json")),
            "policy_table": rel(out(prefix, "frozen_policy_table.json")),
            "transfer_report": rel(out(prefix, "transfer_report.json")),
            "transfer_audit": rel(out(prefix, "transfer_audit.md")),
        },
        "steps": steps,
    }
    write_json(run_report, report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
