#!/usr/bin/env python3
"""Run Stage 10.12 full 68,298 frozen transfer in low-disk mode.

The runner does not change the frozen Stage 10.8 policy. It only orchestrates
new evidence materialization in chunks and disables semantic cache writes for
the expensive segmentation steps.
"""

from __future__ import annotations

import argparse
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
MANIFEST = OUTPUTS / "nuscenes_bevfusion_metric_harm_10sweep_manifest.jsonl"
CHUNK_DIR = OUTPUTS / "stage10_12_full_68298_chunks"
LOG_DIR = OUTPUTS / "stage10_12_full_68298_chunk_logs"
RUN_REPORT = OUTPUTS / "stage10_12_full_68298_low_disk_run_report.json"


def out_path(name: str) -> Path:
    return OUTPUTS / name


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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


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
    return {
        "files": count,
        "bytes": total,
        "gb": round(total / 1024 / 1024 / 1024, 3),
    }


def disk_snapshot() -> dict[str, Any]:
    usage_anchor = OUTPUTS if OUTPUTS.exists() else OUTPUTS.parent
    usage = shutil.disk_usage(usage_anchor)
    return {
        "output_root": str(OUTPUTS),
        "root_free_gb": round(usage.free / 1024 / 1024 / 1024, 3),
        "outputs_gb": round(path_size(OUTPUTS) / 1024 / 1024 / 1024, 3),
        "semantic_cache": semantic_cache_stats(),
    }


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def summarize_stage_report(path: Path) -> dict[str, Any]:
    report = read_json(path)
    if not report:
        return {"ready": False, "missing": rel(path)}
    result: dict[str, Any] = {"ready": bool(report.get("ready"))}
    for key in ("rows_requested", "max_rows", "rows_written", "unique_samples", "failure_count"):
        if key in report:
            result[key] = report.get(key)
    return result


def build_final_audit_summary(
    transfer_report: dict[str, Any],
    policy_table: Path,
    transfer_report_path: Path,
) -> dict[str, Any]:
    hard_checks = transfer_report.get("overall_hard_checks") or {}
    claim_boundary = transfer_report.get("claim_boundary") or {}
    ready = (
        bool(transfer_report.get("ready"))
        and int(transfer_report.get("validation_rows", 0) or 0) == 68298
        and all(bool(value) for value in hard_checks.values())
        and bool(claim_boundary.get("full_68298_validation_complete"))
        and not bool(claim_boundary.get("learning_started"))
        and not bool(claim_boundary.get("smoke_only"))
        and policy_table.exists()
    )
    return {
        "schema_version": "calibguard.stage10_12_full_68298_final_audit_summary.v1",
        "ready": ready,
        "stage": "stage10_12_full_68298_frozen_transfer",
        "note": (
            "Full evidence generation completed via low-disk runner. "
            "Policy thresholds and frozen rules were not changed."
        ),
        "source_report": rel(transfer_report_path),
        "source_policy_table": rel(policy_table),
        "validation_rows": transfer_report.get("validation_rows"),
        "unique_samples": transfer_report.get("unique_samples"),
        "overall_policy_bucket_counts": transfer_report.get("overall_policy_bucket_counts"),
        "missing_evidence_handling": transfer_report.get("missing_evidence_handling"),
        "overall_hard_checks": hard_checks,
        "claim_boundary": claim_boundary,
    }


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
    print(f"[stage10.12] start {name}", flush=True)
    print(f"[stage10.12] command log: {rel(log_path)}", flush=True)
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
                elapsed = int(now - started)
                print(
                    "[stage10.12] still running "
                    f"{name} elapsed={elapsed}s "
                    f"outputs={snap['outputs_gb']}GB "
                    f"semantic_cache={snap['semantic_cache']['gb']}GB/"
                    f"{snap['semantic_cache']['files']}files",
                    flush=True,
                )
                last_heartbeat = now
        selector.close()
    ended = time.time()
    after = disk_snapshot()
    result = {
        "name": name,
        "command": list(cmd),
        "log": rel(log_path),
        "return_code": return_code,
        "elapsed_s": round(ended - started, 3),
        "disk_before": before,
        "disk_after": after,
        "semantic_cache_file_delta": after["semantic_cache"]["files"] - before["semantic_cache"]["files"],
        "semantic_cache_byte_delta": after["semantic_cache"]["bytes"] - before["semantic_cache"]["bytes"],
    }
    print(
        f"[stage10.12] done {name} rc={return_code} "
        f"elapsed={int(result['elapsed_s'])}s "
        f"semantic_cache_delta_files={result['semantic_cache_file_delta']}",
        flush=True,
    )
    if return_code != 0 and fail_on_nonzero:
        raise RuntimeError(f"{name} failed; see {log_path}")
    return result


def run_commands_parallel(
    jobs: list[tuple[str, list[str], Path]],
    heartbeat_s: int,
    max_workers: int,
) -> list[dict[str, Any]]:
    if max_workers <= 1 or len(jobs) <= 1:
        return [run_command(name, cmd, log_path, heartbeat_s) for name, cmd, log_path in jobs]

    pending = list(jobs)
    running: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    last_heartbeat = time.time()

    def start_next() -> None:
        if not pending:
            return
        name, cmd, log_path = pending.pop(0)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        before = disk_snapshot()
        log = log_path.open("w", encoding="utf-8")
        log.write("$ " + " ".join(cmd) + "\n\n")
        log.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        running.append(
            {
                "name": name,
                "cmd": cmd,
                "log_path": log_path,
                "log": log,
                "proc": proc,
                "started": time.time(),
                "disk_before": before,
            }
        )
        print(f"[stage10.12] start {name}", flush=True)
        print(f"[stage10.12] command log: {rel(log_path)}", flush=True)

    while pending and len(running) < max_workers:
        start_next()

    while running:
        now = time.time()
        finished_indexes: list[int] = []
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
                "command": list(item["cmd"]),
                "log": rel(item["log_path"]),
                "return_code": return_code,
                "elapsed_s": elapsed,
                "disk_before": item["disk_before"],
                "disk_after": after,
                "semantic_cache_file_delta": after["semantic_cache"]["files"]
                - item["disk_before"]["semantic_cache"]["files"],
                "semantic_cache_byte_delta": after["semantic_cache"]["bytes"]
                - item["disk_before"]["semantic_cache"]["bytes"],
            }
            print(
                f"[stage10.12] done {item['name']} rc={return_code} "
                f"elapsed={int(elapsed)}s "
                f"semantic_cache_delta_files={result['semantic_cache_file_delta']}",
                flush=True,
            )
            results.append(result)
            finished_indexes.append(index)

        for index in reversed(finished_indexes):
            running.pop(index)
        while pending and len(running) < max_workers:
            start_next()

        if any(int(result["return_code"]) != 0 for result in results):
            for item in running:
                item["proc"].terminate()
                item["log"].close()
            failed = [result for result in results if int(result["return_code"]) != 0][0]
            raise RuntimeError(f"{failed['name']} failed; see {failed['log']}")

        if running and now - last_heartbeat >= heartbeat_s:
            snap = disk_snapshot()
            names = ",".join(str(item["name"]) for item in running)
            print(
                "[stage10.12] still running parallel chunks "
                f"active={len(running)} pending={len(pending)} "
                f"names={names} outputs={snap['outputs_gb']}GB "
                f"semantic_cache={snap['semantic_cache']['gb']}GB/"
                f"{snap['semantic_cache']['files']}files",
                flush=True,
            )
            last_heartbeat = now
        time.sleep(1.0)

    return sorted(results, key=lambda item: str(item.get("name") or ""))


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


def combine_v2_reports(
    report_paths: list[Path],
    output: Path,
    evidence_output: Path,
    manifest_rows: int,
) -> dict[str, Any]:
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in report_paths]
    rows_written = sum(int(report.get("rows_written") or 0) for report in reports)
    skipped = sum(int(report.get("skipped_no_temporal_window") or 0) for report in reports)
    failures = []
    for report in reports:
        failures.extend(report.get("failures") or [])
    combined = dict(reports[-1]) if reports else {}
    combined.update(
        {
            "schema_version": "calibguard.stage9_paired_semantic_temporal_fusion_report.v2.low_disk_combined",
            "ready": bool(reports and all(report.get("ready") for report in reports) and not failures),
            "input_manifest": rel(MANIFEST),
            "max_rows": manifest_rows,
            "rows_requested": manifest_rows,
            "rows_written": rows_written,
            "skipped_no_temporal_window": skipped,
            "chunk_count": len(reports),
            "semantic_cache_disabled": True,
            "output": rel(evidence_output),
            "report_chunks": [rel(path) for path in report_paths],
            "failures": failures,
            "failure_count": len(failures),
        }
    )
    write_json(output, combined)
    return combined


def build_combined_v6_report(v6_rows: Path, output: Path, manifest_rows: int, args: argparse.Namespace) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts"))
    import generate_stage9_v6_multicam_semantic_cache_probe as v6_gen  # noqa: PLC0415

    v6_args = argparse.Namespace(
        attribution=v6_gen.DEFAULT_ATTRIBUTION,
        ordinary_token_set=args.manifest,
        stage5_labels=v6_gen.DEFAULT_STAGE5_LABELS,
        candidates=v6_gen.DEFAULT_CANDIDATES,
        info_pkl=v6_gen.DEFAULT_INFO,
        fallback_info_pkl=v6_gen.DEFAULT_TRAIN_INFO,
        dataroot=v6_gen.NUSCENES_ROOT,
        semantic_cache_dir=v6_gen.temporal.DEFAULT_SEMANTIC_CACHE_DIR,
        semantic_model=v6_gen.temporal.DEFAULT_SEMANTIC_MODEL,
        semantic_model_dir=v6_gen.temporal.DEFAULT_SEMANTIC_MODEL_DIR,
        semantic_device=args.semantic_device,
        semantic_local_files_only=True,
        disable_semantic_cache=True,
        output=v6_rows,
        report=output,
        selection_mode="ordinary_all",
        max_missed_beneficial=0,
        max_ordinary_rows=manifest_rows,
        control_per_label=32,
        max_sweeps=10,
        max_points_per_sweep=1600,
        patch_radius_px=5,
        cache_samples=4,
        cache_images=8,
        low_confidence_threshold=0.5,
        min_usable_projected_points=256,
        min_support_projected_fraction=0.005,
    )
    selected, selection, failures = v6_gen.select_rows(v6_args)
    rows = list(iter_jsonl(v6_rows))
    summary = v6_gen.summarize(rows, selected, v6_args)
    expected = summary["expected_camera_rows"]
    ready = (
        len(rows) == expected
        and not failures
        and summary.get("image_readable_fraction") == 1.0
        and summary.get("cache_ready_fraction") == 1.0
        and (summary.get("projection_aligned_fraction") or 0.0) >= 0.95
    )
    report = {
        "schema_version": "calibguard.stage9_v6_multicam_semantic_cache_probe_report.v1.low_disk_combined",
        "ready": bool(ready),
        "stage": "Stage 9 v6 Non-front Semantic Cache Minimum Loop",
        "claim_boundary": (
            "This is a cache and pre-writeback observability probe run in low-disk mode. "
            "Semantic maps may be computed in memory but are not written to the semantic cache."
        ),
        "inputs": {
            "ordinary_token_set": rel(args.manifest),
            "stage5_labels_used_only_for_control_selection": True,
            "semantic_cache_disabled": True,
        },
        "outputs": {
            "camera_rows": rel(v6_rows),
            "report": rel(output),
        },
        "selection": selection,
        "non_front_cameras": v6_gen.NON_FRONT_CAMERAS,
        "summary": summary,
        "failure_count": len(failures),
        "failures": failures,
        "stage10_unblocked": False,
        "deepsets_started": False,
        "state_marker": (
            "audit_stage9_v6_multicam_semantic_cache_quality"
            if ready
            else "repair_stage9_v6_multicam_semantic_cache_minimum_loop"
        ),
    }
    write_json(output, report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--target-rows", type=int, default=68298)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--parallel-chunks", type=int, default=1)
    parser.add_argument("--semantic-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--missing-evidence-action", choices=("defer",), default="defer")
    parser.add_argument("--heartbeat-s", type=int, default=30)
    parser.add_argument("--skip-front", action="store_true")
    parser.add_argument("--skip-derived", action="store_true")
    parser.add_argument("--skip-v6", action="store_true")
    parser.add_argument("--skip-policy", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.parallel_chunks = max(1, int(args.parallel_chunks))
    chunks = split_manifest(args.manifest, args.chunk_size, args.target_rows)
    steps: list[dict[str, Any]] = []
    start_snapshot = disk_snapshot()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    v2_chunks: list[Path] = []
    v2_reports: list[Path] = []
    if not args.skip_front:
        front_jobs: list[tuple[str, list[str], Path]] = []
        for chunk_index, chunk_path in enumerate(chunks):
            start_index = chunk_index * args.chunk_size
            row_count = count_jsonl(chunk_path)
            v2_out = CHUNK_DIR / f"stage9_v2_chunk_{chunk_index:03d}.jsonl"
            v2_report = CHUNK_DIR / f"stage9_v2_chunk_{chunk_index:03d}_report.json"
            cmd = [
                sys.executable,
                "scripts/run_target_semantic_temporal_evidence.py",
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
            ]
            front_jobs.append(
                (
                    f"front_temporal_chunk_{chunk_index:03d}",
                    cmd,
                    LOG_DIR / f"front_temporal_chunk_{chunk_index:03d}.log",
                )
            )
            v2_chunks.append(v2_out)
            v2_reports.append(v2_report)
        steps.extend(run_commands_parallel(front_jobs, args.heartbeat_s, args.parallel_chunks))
        v2_full = out_path("stage10_12_full_68298_stage9_v2.jsonl")
        concat_jsonl(v2_chunks, v2_full)
        combine_v2_reports(
            v2_reports,
            out_path("stage10_12_full_68298_stage9_v2_report.json"),
            v2_full,
            args.target_rows,
        )

    if not args.skip_derived:
        v2_full = out_path("stage10_12_full_68298_stage9_v2.jsonl")
        v3_raw = out_path("stage10_12_full_68298_v3_raw_geometric.jsonl")
        v3_raw_report = out_path("stage10_12_full_68298_v3_raw_geometric_report.json")
        v4_3d = out_path("stage10_12_full_68298_v4_multisweep_3d_occupancy.jsonl")
        v4_3d_report = out_path("stage10_12_full_68298_v4_multisweep_3d_occupancy_report.json")
        v5_full = out_path("stage10_12_full_68298_v5_full_sensor.jsonl")
        v5_full_report = out_path("stage10_12_full_68298_v5_full_sensor_report.json")
        v5_1 = out_path("stage10_12_full_68298_v5_1_local_alignment.jsonl")
        v5_1_report = out_path("stage10_12_full_68298_v5_1_local_alignment_report.json")
        v5_3 = out_path("stage10_12_full_68298_v5_3_dense_token_set_dataset.jsonl")
        v5_3_report = out_path("stage10_12_full_68298_v5_3_dense_token_set_dataset_report.json")
        derived_commands = [
            (
                "v3_raw_geometric",
                [
                    sys.executable,
                    "scripts/generate_stage9_v3_raw_geometric_evidence.py",
                    "--evidence",
                    str(v2_full),
                    "--output",
                    str(v3_raw),
                    "--report",
                    str(v3_raw_report),
                ],
            ),
            (
                "v4_multisweep_3d",
                [
                    sys.executable,
                    "scripts/generate_stage9_v4_multisweep_3d_occupancy_evidence.py",
                    "--source-evidence",
                    str(v2_full),
                    "--output",
                    str(v4_3d),
                    "--report",
                    str(v4_3d_report),
                ],
            ),
            (
                "v5_full_sensor",
                [
                    sys.executable,
                    "scripts/generate_stage9_v5_full_sensor_feature_cache.py",
                    "--stage9-v2",
                    str(v2_full),
                    "--stage9-v31",
                    str(v3_raw),
                    "--stage9-v4",
                    str(v4_3d),
                    "--output",
                    str(v5_full),
                    "--report",
                    str(v5_full_report),
                ],
            ),
            (
                "v5_1_local_alignment",
                [
                    sys.executable,
                    "scripts/generate_stage9_v5_1_local_alignment_feature_cache.py",
                    "--stage9-v2",
                    str(v2_full),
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
            ),
            (
                "v5_3_dense_token_set",
                [
                    sys.executable,
                    "scripts/generate_stage9_v5_3_dense_token_set_dataset.py",
                    "--source-evidence",
                    str(v2_full),
                    "--stage9-v5",
                    str(v5_full),
                    "--stage9-v5-1",
                    str(v5_1),
                    "--output",
                    str(v5_3),
                    "--report",
                    str(v5_3_report),
                    "--semantic-local-files-only",
                    "--semantic-device",
                    args.semantic_device,
                    "--semantic-on-the-fly-no-cache",
                ],
            ),
        ]
        for name, cmd in derived_commands:
            result = run_command(
                name,
                cmd,
                LOG_DIR / f"{name}.log",
                args.heartbeat_s,
                fail_on_nonzero=name != "v3_raw_geometric",
            )
            if name == "v3_raw_geometric":
                report_path = v3_raw_report
                report = json.loads(report_path.read_text(encoding="utf-8"))
                if int(report.get("rows_written") or 0) <= 0:
                    raise RuntimeError("v3_raw_geometric produced no usable rows")
                dense_source = out_path("stage10_12_full_68298_stage9_v2_dense_source.jsonl")
                dense_rows = filter_jsonl_by_candidate_ids(
                    v2_full,
                    v3_raw,
                    dense_source,
                )
                result["accepted_partial_v3_for_dense_branch"] = True
                result["dense_source"] = rel(dense_source)
                result["dense_source_rows"] = dense_rows
                for _, downstream_cmd in derived_commands:
                    for index, value in enumerate(downstream_cmd):
                        if value == str(v2_full):
                            downstream_cmd[index] = str(dense_source)
            steps.append(result)

    if not args.skip_v6:
        v6_chunks: list[Path] = []
        v6_jobs: list[tuple[str, list[str], Path]] = []
        for chunk_index, chunk_path in enumerate(chunks):
            row_count = count_jsonl(chunk_path)
            v6_out = CHUNK_DIR / f"v6_multicam_chunk_{chunk_index:03d}.jsonl"
            v6_report = CHUNK_DIR / f"v6_multicam_chunk_{chunk_index:03d}_report.json"
            cmd = [
                sys.executable,
                "scripts/generate_stage9_v6_multicam_semantic_cache_probe.py",
                "--selection-mode",
                "ordinary_all",
                "--ordinary-token-set",
                str(chunk_path),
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
            ]
            v6_jobs.append(
                (
                    f"v6_multicam_chunk_{chunk_index:03d}",
                    cmd,
                    LOG_DIR / f"v6_multicam_chunk_{chunk_index:03d}.log",
                )
            )
            v6_chunks.append(v6_out)
        steps.extend(run_commands_parallel(v6_jobs, args.heartbeat_s, args.parallel_chunks))
        v6_full = out_path("stage10_12_full_68298_multicam_semantic_cache.jsonl")
        concat_jsonl(v6_chunks, v6_full)
        build_combined_v6_report(
            v6_full,
            out_path("stage10_12_full_68298_multicam_semantic_cache_report.json"),
            args.target_rows,
            args,
        )

    if not args.skip_policy:
        v6_full = out_path("stage10_12_full_68298_multicam_semantic_cache.jsonl")
        v6_report = out_path("stage10_12_full_68298_multicam_semantic_cache_report.json")
        v6_quality = out_path("stage10_12_full_68298_multicam_semantic_cache_quality_audit.json")
        visibility_rows = out_path("stage10_12_full_68298_visibility_guided_probe.jsonl")
        visibility_report = out_path("stage10_12_full_68298_visibility_guided_probe_audit.json")
        v5_3 = out_path("stage10_12_full_68298_v5_3_dense_token_set_dataset.jsonl")
        stage10_1_transfer = out_path("stage10_12_full_68298_stage10_1_transfer_table.json")
        stage10_4_transfer = out_path("stage10_12_full_68298_stage10_4_transfer_table.json")
        frozen_policy_table = out_path("stage10_12_full_68298_frozen_policy_table.json")
        frozen_transfer_report = out_path("stage10_12_full_68298_frozen_transfer_report.json")
        policy_commands = [
            (
                "v6_quality",
                [
                    sys.executable,
                    "scripts/audit_stage9_v6_multicam_semantic_cache_quality.py",
                    "--rows",
                    str(v6_full),
                    "--probe-report",
                    str(v6_report),
                    "--output",
                    str(v6_quality),
                ],
            ),
            (
                "v6_visibility",
                [
                    sys.executable,
                    "scripts/audit_stage9_v6_visibility_guided_dense_correspondence_probe.py",
                    "--rows",
                    str(v6_full),
                    "--quality-audit",
                    str(v6_quality),
                    "--output",
                    str(visibility_rows),
                    "--report",
                    str(visibility_report),
                ],
            ),
            (
                "stage10_12_policy_transfer",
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
                    "--stage9-v2-evidence",
                    str(out_path("stage10_12_full_68298_stage9_v2.jsonl")),
                    "--missing-evidence-action",
                    args.missing_evidence_action,
                    "--source-scope",
                    "full_68298_frozen_transfer",
                    "--expected-min-rows",
                    str(args.target_rows),
                    "--stage10-1-transfer-table",
                    str(stage10_1_transfer),
                    "--stage10-4-transfer-table",
                    str(stage10_4_transfer),
                    "--policy-table",
                    str(frozen_policy_table),
                    "--report",
                    str(frozen_transfer_report),
                ],
            ),
        ]
        for name, cmd in policy_commands:
            steps.append(run_command(name, cmd, LOG_DIR / f"{name}.log", args.heartbeat_s))

    final_snapshot = disk_snapshot()
    frozen_transfer_report = out_path("stage10_12_full_68298_frozen_transfer_report.json")
    frozen_policy_table = out_path("stage10_12_full_68298_frozen_policy_table.json")
    final_audit_summary = out_path("stage10_12_full_68298_final_audit_summary.json")
    transfer_report = read_json(frozen_transfer_report)
    final_summary = build_final_audit_summary(
        transfer_report,
        frozen_policy_table,
        frozen_transfer_report,
    )
    write_json(final_audit_summary, final_summary)
    stage_reports = {
        "stage10_12_full_68298_stage9_v2_report.json": summarize_stage_report(
            out_path("stage10_12_full_68298_stage9_v2_report.json")
        ),
        "stage10_12_full_68298_v5_3_dense_token_set_dataset_report.json": summarize_stage_report(
            out_path("stage10_12_full_68298_v5_3_dense_token_set_dataset_report.json")
        ),
        "stage10_12_full_68298_multicam_semantic_cache_report.json": summarize_stage_report(
            out_path("stage10_12_full_68298_multicam_semantic_cache_report.json")
        ),
        "stage10_12_full_68298_multicam_semantic_cache_quality_audit.json": summarize_stage_report(
            out_path("stage10_12_full_68298_multicam_semantic_cache_quality_audit.json")
        ),
        "stage10_12_full_68298_visibility_guided_probe_audit.json": summarize_stage_report(
            out_path("stage10_12_full_68298_visibility_guided_probe_audit.json")
        ),
    }
    semantic_cache_file_delta = (
        final_snapshot["semantic_cache"]["files"] - start_snapshot["semantic_cache"]["files"]
    )
    semantic_cache_byte_delta = (
        final_snapshot["semantic_cache"]["bytes"] - start_snapshot["semantic_cache"]["bytes"]
    )
    hard_checks = transfer_report.get("overall_hard_checks") or {}
    report = {
        "schema_version": "calibguard.stage10_12_full_68298_low_disk_run_report.v2",
        "ready": bool(final_summary.get("ready"))
        and all(bool(item.get("ready")) for item in stage_reports.values())
        and semantic_cache_file_delta == 0,
        "stage": "stage10_12_full_68298_frozen_transfer",
        "manifest": rel(args.manifest),
        "target_rows": args.target_rows,
        "validation_rows": transfer_report.get("validation_rows"),
        "chunk_size": args.chunk_size,
        "parallel_chunks": args.parallel_chunks,
        "missing_evidence_action": args.missing_evidence_action,
        "semantic_cache_writes_disabled": True,
        "semantic_on_the_fly_no_cache_for_dense_tokens": True,
        "start_snapshot": start_snapshot,
        "final_snapshot": final_snapshot,
        "semantic_cache_file_delta": semantic_cache_file_delta,
        "semantic_cache_byte_delta": semantic_cache_byte_delta,
        "semantic_cache_current_files": final_snapshot["semantic_cache"]["files"],
        "semantic_cache_current_gb": final_snapshot["semantic_cache"]["gb"],
        "stage_reports": stage_reports,
        "final_audit_summary": rel(final_audit_summary),
        "frozen_transfer_report": rel(frozen_transfer_report),
        "frozen_policy_table": rel(frozen_policy_table),
        "hard_checks": hard_checks,
        "steps": steps,
    }
    write_json(RUN_REPORT, report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
