#!/usr/bin/env python3
"""Stage18H I2PNet-natural direct-writeback effect-label audit.

Stage18H is deliberately narrower than Stage18I.  It materializes offline
direct-writeback labels for the I2PNet-natural rank0 common-input pool, without
executing the frozen CalibGuard policy or changing any Stage10 table.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_stage5_risk_optimal_effect_labels as stage5  # noqa: E402


DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
OUTPUTS = ROOT / "outputs"

STAGE10_25_REPORT = OUTPUTS / "stage10_25_paper_facing_closure_report.json"
STAGE10_19_REPORT = OUTPUTS / "stage10_19_final_locked_full_audit_report.json"
STAGE10_19_CANDIDATE_AUDIT = OUTPUTS / "stage10_19_final_locked_candidate_audit.jsonl"
STAGE18F_REPORT = OUTPUTS / "stage18f_i2pnet_natural_transfer_report.json"
STAGE18F_MAGNITUDE_BINS = OUTPUTS / "stage18f_i2pnet_natural_magnitude_bins.csv"
STAGE18F_COMPATIBLE = OUTPUTS / "stage18f_i2pnet_natural_compatible_subset_manifest.csv"
STAGE18G_REPORT = OUTPUTS / "stage18g_universal_common_input_protocol_report.json"
STAGE18G_COMMON_INPUT = OUTPUTS / "stage18g_common_input_candidate_manifest.csv"

I2PNET_NATURAL_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "i2pnet_natural_candidates_nuscenes_trainval.jsonl"
OLD_STAGE18I_METRIC_CACHE = OUTPUTS / "stage18i_i2pnet_natural_bevfusion_metric_harm_10sweep.jsonl"

STAGE18H_MANIFEST = OUTPUTS / "stage18h_i2pnet_natural_direct_metric_harm_manifest.jsonl"
STAGE18H_METRIC_HARM = OUTPUTS / "stage18h_i2pnet_natural_bevfusion_metric_harm_10sweep.jsonl"
STAGE18H_METRIC_AUDIT = OUTPUTS / "stage18h_i2pnet_natural_metric_harm_audit.json"
STAGE18H_EFFECT_LABELS = OUTPUTS / "stage18h_i2pnet_natural_effect_labels.csv"
STAGE18H_DIRECT_AUDIT = OUTPUTS / "stage18h_i2pnet_natural_direct_writeback_audit.csv"
STAGE18H_MAGNITUDE_BINS = OUTPUTS / "stage18h_i2pnet_natural_magnitude_bins.csv"
STAGE18H_COMPATIBLE_DIAGNOSTIC = OUTPUTS / "stage18h_i2pnet_natural_compatible_subset_diagnostic.csv"
STAGE18H_REPORT = OUTPUTS / "stage18h_i2pnet_natural_effect_label_report.json"
STAGE18H_AUDIT_MD = OUTPUTS / "stage18h_i2pnet_natural_effect_label_audit.md"

REPORT_SCHEMA_VERSION = "calibguard.stage18h_i2pnet_natural_effect_label_report.v1"
MANIFEST_SCHEMA_VERSION = "calibguard.stage18h_i2pnet_natural_direct_metric_harm_manifest.v1"
EFFECT_LABEL_SCHEMA_VERSION = "calibguard.stage18h_i2pnet_natural_effect_label.v1"
TARGET_COMMON_INPUT_POOL = 34149
CLAIM_BOUNDARY = "stage18h_i2pnet_natural_direct_writeback_effect_label_audit"
METRIC_MANIFEST_BOUNDARY = "stage18h_i2pnet_natural_rank0_direct_writeback_no_calibguard_policy"
DISTANCES = {"0.5", "1.0", "2.0", "4.0"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--common-input", type=Path, default=STAGE18G_COMMON_INPUT)
    parser.add_argument("--candidate-cache", type=Path, default=I2PNET_NATURAL_CANDIDATES)
    parser.add_argument("--old-metric-cache", type=Path, default=OLD_STAGE18I_METRIC_CACHE)
    parser.add_argument("--manifest", type=Path, default=STAGE18H_MANIFEST)
    parser.add_argument("--metric-harm", type=Path, default=STAGE18H_METRIC_HARM)
    parser.add_argument("--metric-audit", type=Path, default=STAGE18H_METRIC_AUDIT)
    parser.add_argument("--effect-labels", type=Path, default=STAGE18H_EFFECT_LABELS)
    parser.add_argument("--direct-audit", type=Path, default=STAGE18H_DIRECT_AUDIT)
    parser.add_argument("--magnitude-bins", type=Path, default=STAGE18H_MAGNITUDE_BINS)
    parser.add_argument("--compatible-diagnostic", type=Path, default=STAGE18H_COMPATIBLE_DIAGNOSTIC)
    parser.add_argument("--report", type=Path, default=STAGE18H_REPORT)
    parser.add_argument("--audit-md", type=Path, default=STAGE18H_AUDIT_MD)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Write partial audit outputs without failing when metric-harm rows are incomplete.",
    )
    return parser.parse_args()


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
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def finite_float(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def normalize_no_risk(label: str | None) -> str:
    if label in {"no-risk", "no_risk", "neutral"}:
        return "no_risk_change"
    return str(label or "missing")


def manifest_rows(common_input: Path) -> tuple[list[dict[str, Any]], list[str]]:
    failures: list[str] = []
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_samples: set[str] = set()
    for row in read_csv(common_input):
        if row.get("protocol") != "I2PNet-natural":
            continue
        if str(row.get("candidate_rank")) != "0":
            continue
        candidate_id = str(row.get("candidate_id") or "")
        sample_token = str(row.get("sample_token") or "")
        if not candidate_id or not sample_token:
            failures.append("missing candidate_id or sample_token in Stage18G common input row")
            continue
        if candidate_id in seen_ids:
            failures.append(f"duplicate rank0 candidate_id: {candidate_id}")
        if sample_token in seen_samples:
            failures.append(f"duplicate rank0 sample_token: {sample_token}")
        seen_ids.add(candidate_id)
        seen_samples.add(sample_token)
        rows.append(
            {
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "manifest_index": len(rows),
                "candidate_id": candidate_id,
                "sample_token": sample_token,
                "split": "i2pnet_natural_common_input_rank0",
                "source_info": rel(common_input),
                "upstream_source": "I2PNet",
                "protocol": "I2PNet-natural",
                "candidate_rank": 0,
                "metric_route": "direct_upstream_writeback_no_calibguard",
                "claim_boundary": METRIC_MANIFEST_BOUNDARY,
            }
        )
    if len(rows) != TARGET_COMMON_INPUT_POOL:
        failures.append(f"rank0 manifest rows={len(rows)}, expected {TARGET_COMMON_INPUT_POOL}")
    return rows, failures


def metric_row_complete(row: dict[str, Any]) -> tuple[bool, list[str]]:
    failures: list[str] = []
    for key in ("candidate_id", "sample_token", "current_metric", "candidate_metric", "metric_delta", "effect_metrics_by_match_distance_m"):
        if key not in row:
            failures.append(f"missing {key}")
    metrics = row.get("effect_metrics_by_match_distance_m")
    if not isinstance(metrics, dict):
        failures.append("effect_metrics_by_match_distance_m is not an object")
        return False, failures
    missing_distances = sorted(DISTANCES - {str(key) for key in metrics})
    if missing_distances:
        failures.append(f"missing effect distances: {','.join(missing_distances)}")
    for distance in DISTANCES:
        bundle = metrics.get(distance)
        if not isinstance(bundle, dict):
            continue
        for role in ("current_metric", "candidate_metric"):
            metric = bundle.get(role)
            if not isinstance(metric, dict):
                failures.append(f"{distance}.{role} missing")
                continue
            if not isinstance(metric.get("per_class_gt"), dict):
                failures.append(f"{distance}.{role}.per_class_gt missing")
            if not isinstance(metric.get("per_class_matched_gt"), dict):
                failures.append(f"{distance}.{role}.per_class_matched_gt missing")
    for legacy in ("metric_label", "label_rule", "effect_label_protocol"):
        if legacy in row:
            failures.append(f"legacy label field present: {legacy}")
    return not failures, failures


def load_metric_rows(
    *,
    manifest: list[dict[str, Any]],
    canonical_path: Path,
    old_cache_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sample_by_id = {row["candidate_id"]: row["sample_token"] for row in manifest}
    manifest_ids = set(sample_by_id)
    selected: dict[str, dict[str, Any]] = {}
    stats = Counter()
    rejected: list[dict[str, Any]] = []

    def load_source(path: Path, source_name: str, prefer_existing: bool) -> None:
        if not path.exists():
            return
        for row in iter_jsonl(path) or []:
            candidate_id = str(row.get("candidate_id") or "")
            stats[f"{source_name}_rows_read"] += 1
            if candidate_id not in manifest_ids:
                stats[f"{source_name}_rows_not_in_rank0_manifest"] += 1
                continue
            if selected.get(candidate_id) is not None and not prefer_existing:
                stats[f"{source_name}_rows_skipped_existing"] += 1
                continue
            if str(row.get("sample_token") or "") != sample_by_id[candidate_id]:
                stats[f"{source_name}_sample_mismatch"] += 1
                rejected.append({"candidate_id": candidate_id, "source": source_name, "reason": "sample_token_mismatch"})
                continue
            complete, issues = metric_row_complete(row)
            if not complete:
                stats[f"{source_name}_incomplete_rows"] += 1
                if len(rejected) < 20:
                    rejected.append({"candidate_id": candidate_id, "source": source_name, "reason": ";".join(issues)})
                continue
            normalized = dict(row)
            normalized["schema_version"] = "calibguard.nuscenes_openpcdet_metric_harm.v1"
            normalized["split"] = "i2pnet_natural_common_input_rank0"
            normalized["stage18h_metric_cache_source"] = source_name
            normalized["stage18h_original_claim_boundary"] = row.get("claim_boundary")
            normalized["claim_boundary"] = CLAIM_BOUNDARY
            normalized["metric_route"] = "OpenPCDet-BEVFusion-I2PNet-natural MAX_SWEEPS=10 sample_detection_quality"
            selected[candidate_id] = normalized
            stats[f"{source_name}_rows_imported"] += 1

    load_source(canonical_path, "stage18h_canonical", prefer_existing=True)
    load_source(old_cache_path, "stage18i_legacy_cache", prefer_existing=False)

    ordered = [selected[row["candidate_id"]] for row in manifest if row["candidate_id"] in selected]
    stats["metric_rows_materialized"] = len(ordered)
    stats["metric_rows_missing"] = len(manifest) - len(ordered)
    stats["unique_metric_candidate_ids"] = len(selected)
    return ordered, {"stats": dict(stats), "first_rejected_metric_rows": rejected[:20]}


def consensus_label(labels: list[str]) -> str:
    return stage5.consensus_label(labels)


def build_effect_labels(metric_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    functions = stage5.risk_functions()
    rows: list[dict[str, Any]] = []
    primary_counts: Counter[str] = Counter()
    risk_counts: dict[str, Counter[str]] = {name: Counter() for name in functions}
    risk_delta_values: dict[str, list[float]] = {name: [] for name in functions}
    failures: list[str] = []
    for row in metric_rows:
        candidate_id = str(row.get("candidate_id") or "")
        risk_outputs: dict[str, dict[str, Any]] = {}
        labels: list[str] = []
        try:
            for name, (computer, _) in functions.items():
                result = computer(row)
                delta = float(result["risk_delta"])
                label = stage5.label_from_delta(delta)
                labels.append(label)
                risk_counts[name][label] += 1
                risk_delta_values[name].append(delta)
                risk_outputs[name] = {
                    "label": label,
                    "optimal_action": stage5.optimal_action(label),
                    "risk_delta": stage5.compact_float(delta),
                    "current_risk": stage5.compact_float(result["current_risk"]),
                    "candidate_risk": stage5.compact_float(result["candidate_risk"]),
                    "raw_risk_delta": stage5.compact_float(result["raw_risk_delta"]),
                }
        except Exception as exc:  # noqa: BLE001 - audit reports all label failures.
            failures.append(f"{candidate_id}: {type(exc).__name__}: {exc}")
            continue
        primary = str(risk_outputs["R0_nuscenes_match_uniform"]["label"])
        primary_counts[primary] += 1
        rows.append(
            {
                "schema_version": EFFECT_LABEL_SCHEMA_VERSION,
                "candidate_id": candidate_id,
                "sample_token": row.get("sample_token"),
                "split": "i2pnet_natural_common_input_rank0",
                "upstream_source": "I2PNet",
                "protocol": "I2PNet-natural",
                "stage18h_primary_risk": "R0_nuscenes_match_uniform",
                "stage18h_primary_effect_label": primary,
                "semantic_effect_label": primary,
                "stage18h_primary_optimal_action": stage5.optimal_action(primary),
                "DeltaH": risk_outputs["R0_nuscenes_match_uniform"]["risk_delta"],
                "R1_label": risk_outputs["R1_nuscenes_nds_recall_quality_proxy"]["label"],
                "R2_label": risk_outputs["R2_strict_localization"]["label"],
                "R3_label": risk_outputs["R3_vru_safety"]["label"],
                "R4_label": risk_outputs["R4_precision_pressure"]["label"],
                "R5_label": risk_outputs["R5_confidence_quality"]["label"],
                "risk_consensus_label": consensus_label(labels),
                "labels_used_for_convention_selection": False,
                "labels_used_for_policy_execution": False,
                "policy_executed": False,
                "label_rule": "DeltaH=H_R0(T_prop)-H_R0(T_base); beneficial if DeltaH<0, harmful if DeltaH>0, no-risk within EPS",
                "claim_boundary": "Stage18H labels are direct-writeback offline evaluation labels only; they are not CalibGuard transfer results.",
            }
        )
    return rows, {
        "primary_effect_label_counts": dict(primary_counts),
        "risk_label_counts": {name: dict(counts) for name, counts in risk_counts.items()},
        "risk_delta_summary": {name: stage5.quantiles(values) for name, values in risk_delta_values.items()},
        "label_failures": failures[:20],
        "label_failure_count": len(failures),
    }


def count_bevcalib_rank0_labels(rank0_ids: set[str]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    rows_seen = 0
    missing_label = 0
    for row in iter_jsonl(STAGE10_19_CANDIDATE_AUDIT) or []:
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id not in rank0_ids:
            continue
        label = normalize_no_risk(row.get("offline_label") or row.get("semantic_effect_label"))
        counts[label] += 1
        rows_seen += 1
        if label == "missing":
            missing_label += 1
    return {
        "rows": rows_seen,
        "label_counts": dict(counts),
        "missing_label_rows": missing_label,
        "missing_rank0_rows": max(0, len(rank0_ids) - rows_seen),
    }


def build_direct_audit_rows(
    manifest: list[dict[str, Any]],
    labels: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stage10 = read_json(STAGE10_19_REPORT)
    full_counts = (stage10.get("effect_label_summary") or {}).get("label_counts") or {}
    stage10_methods = stage10.get("method_table") or []
    label_counts = Counter(row["stage18h_primary_effect_label"] for row in labels)

    bevcalib_rank0_ids = {
        row.get("candidate_id")
        for row in read_csv(STAGE18G_COMMON_INPUT)
        if row.get("protocol") == "BEVCalib-natural" and str(row.get("candidate_rank")) == "0"
    }
    bevcalib_rank0 = count_bevcalib_rank0_labels({str(item) for item in bevcalib_rank0_ids if item})
    rows = [
        {
            "source": "BEVCalib-natural",
            "pool": "full_native_stage10_anchor",
            "pool_candidates": int((stage10.get("effect_label_summary") or {}).get("rows", 0) or 0),
            "effect_labels_materialized": int((stage10.get("effect_label_summary") or {}).get("rows", 0) or 0),
            "direct_writeback_accepted": int((stage10.get("effect_label_summary") or {}).get("rows", 0) or 0),
            "beneficial": int(full_counts.get("beneficial", 0) or 0),
            "harmful": int(full_counts.get("harmful", 0) or 0),
            "no_risk_change": int(full_counts.get("no_risk_change", 0) or 0),
            "interpretation": "main_source_risk_anchor",
            "use": "Stage10 frozen context only; not a Stage18H merge",
            "materialized_complete": True,
        },
        {
            "source": "BEVCalib-natural",
            "pool": "rank0_common_input_comparable",
            "pool_candidates": TARGET_COMMON_INPUT_POOL,
            "effect_labels_materialized": int(bevcalib_rank0["rows"]),
            "direct_writeback_accepted": int(bevcalib_rank0["rows"]),
            "beneficial": int((bevcalib_rank0["label_counts"] or {}).get("beneficial", 0) or 0),
            "harmful": int((bevcalib_rank0["label_counts"] or {}).get("harmful", 0) or 0),
            "no_risk_change": int((bevcalib_rank0["label_counts"] or {}).get("no_risk_change", 0) or 0),
            "interpretation": "main_source_common_input_reference",
            "use": "fair rank0 common-input comparison only",
            "materialized_complete": int(bevcalib_rank0["rows"]) == TARGET_COMMON_INPUT_POOL,
        },
        {
            "source": "I2PNet-natural",
            "pool": "rank0_common_input_stage18h",
            "pool_candidates": len(manifest),
            "effect_labels_materialized": len(labels),
            "direct_writeback_accepted": len(labels),
            "beneficial": int(label_counts.get("beneficial", 0)),
            "harmful": int(label_counts.get("harmful", 0)),
            "no_risk_change": int(label_counts.get("no_risk_change", 0)),
            "interpretation": "second_upstream_direct_writeback_risk",
            "use": "Stage18H main result; not frozen-policy transfer",
            "materialized_complete": len(labels) == len(manifest) == TARGET_COMMON_INPUT_POOL,
        },
    ]
    return rows, {
        "stage10_method_table": stage10_methods,
        "bevcalib_rank0": bevcalib_rank0,
    }


def bin3(value: Any, small: float, medium: float) -> str:
    out = finite_float(value)
    if not math.isfinite(out):
        return "invalid"
    if out <= small:
        return "small"
    if out <= medium:
        return "medium"
    return "large"


def build_magnitude_bins(
    *,
    manifest_ids: set[str],
    label_by_id: dict[str, str],
    stage18f_report: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    thresholds = stage18f_report.get("thresholds") or {}
    rot_small = finite_float(thresholds.get("rot_p95_deg"), 1.0325663922560298)
    rot_medium = finite_float(thresholds.get("rot_p99_deg"), 1.2133428734639808)
    trans_small = finite_float(thresholds.get("trans_p95_m"), 0.14935888720732665)
    trans_medium = finite_float(thresholds.get("trans_p99_m"), 0.19232951646613958)
    reproj_small = finite_float(thresholds.get("p95_reproj_p95_px"), 17.570795959183187)
    reproj_medium = finite_float(thresholds.get("p95_reproj_p99_px"), 22.23145485135817)
    counters: dict[tuple[str, str], Counter[str]] = {}
    total_rows = 0
    for row in read_csv(STAGE18F_MAGNITUDE_BINS):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id not in manifest_ids:
            continue
        total_rows += 1
        bins = {
            "rotation": bin3(row.get("rot_delta_deg"), rot_small, rot_medium),
            "translation": bin3(row.get("trans_delta_m"), trans_small, trans_medium),
            "reprojection": bin3(row.get("p95_reproj_shift_px"), reproj_small, reproj_medium),
        }
        label = label_by_id.get(candidate_id, "unlabeled")
        for family, bucket in bins.items():
            key = (family, bucket)
            counters.setdefault(key, Counter())
            counters[key]["count"] += 1
            counters[key][label] += 1
            if label != "unlabeled":
                counters[key]["effect_labels_materialized"] += 1
    rows: list[dict[str, Any]] = []
    for family in ("rotation", "translation", "reprojection"):
        for bucket in ("small", "medium", "large", "invalid"):
            counts = counters.get((family, bucket), Counter())
            rows.append(
                {
                    "bin_family": family,
                    "bin": bucket,
                    "count": int(counts.get("count", 0)),
                    "effect_labels_materialized": int(counts.get("effect_labels_materialized", 0)),
                    "beneficial": int(counts.get("beneficial", 0)),
                    "harmful": int(counts.get("harmful", 0)),
                    "no_risk_change": int(counts.get("no_risk_change", 0)),
                    "unlabeled": int(counts.get("unlabeled", 0)),
                    "use": "diagnostic_only",
                }
            )
    return rows, {"rank0_magnitude_rows": total_rows, "thresholds": thresholds}


def label_counts_for_ids(ids: set[str], label_by_id: dict[str, str]) -> dict[str, int]:
    counts = Counter(label_by_id.get(candidate_id, "unlabeled") for candidate_id in ids)
    return {
        "effect_labels_materialized": int(sum(value for key, value in counts.items() if key != "unlabeled")),
        "beneficial": int(counts.get("beneficial", 0)),
        "harmful": int(counts.get("harmful", 0)),
        "no_risk_change": int(counts.get("no_risk_change", 0)),
        "unlabeled": int(counts.get("unlabeled", 0)),
    }


def build_compatible_diagnostic(
    *,
    manifest_ids: set[str],
    label_by_id: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    native_compatible_ids = {
        str(row.get("candidate_id") or "")
        for row in read_csv(STAGE18F_COMPATIBLE)
        if row.get("candidate_id")
    }
    rank0_compatible_ids = native_compatible_ids & manifest_ids
    full_counts = label_counts_for_ids(manifest_ids, label_by_id)
    rank0_counts = label_counts_for_ids(rank0_compatible_ids, label_by_id)
    rows = [
        {
            "pool": "full_common_input_rank0",
            "count": len(manifest_ids),
            **full_counts,
            "use": "main_stage18h",
            "note": "Stage18H direct-writeback effect-label main pool",
        },
        {
            "pool": "rank0_compatible_subset",
            "count": len(rank0_compatible_ids),
            **rank0_counts,
            "use": "diagnostic_only",
            "note": "compatible subset filtered to rank0 common-input rows",
        },
        {
            "pool": "native_compatible_subset_reference",
            "count": len(native_compatible_ids),
            "effect_labels_materialized": "",
            "beneficial": "",
            "harmful": "",
            "no_risk_change": "",
            "unlabeled": "",
            "use": "reference_count_only",
            "note": "Stage18F native 68,298-row compatible count; not a Stage18H label pool",
        },
    ]
    return rows, {
        "rank0_compatible_rows": len(rank0_compatible_ids),
        "native_compatible_reference_rows": len(native_compatible_ids),
    }


def preflight_failures() -> list[str]:
    failures: list[str] = []
    stage10_25 = read_json(STAGE10_25_REPORT)
    stage18f = read_json(STAGE18F_REPORT)
    stage18g = read_json(STAGE18G_REPORT)
    if stage10_25.get("ready") is not True or stage10_25.get("stage18_not_merged_into_main_table") is not True:
        failures.append("Stage10.25 paper-facing closure is not ready or Stage18 merge boundary failed")
    if stage18f.get("ready") is not True or stage18f.get("generalization_level") != "G1_adapter_compatible":
        failures.append("Stage18F I2PNet-natural adapter is not ready")
    if stage18g.get("ready") is not True or stage18g.get("target_common_input_pool") != TARGET_COMMON_INPUT_POOL:
        failures.append("Stage18G common-input protocol is not ready")
    return failures


def build_metric_audit(manifest: list[dict[str, Any]], metrics: list[dict[str, Any]]) -> dict[str, Any]:
    manifest_ids = [row["candidate_id"] for row in manifest]
    metric_ids = [row["candidate_id"] for row in metrics]
    metric_by_id = {row["candidate_id"]: row for row in metrics}
    missing = [candidate_id for candidate_id in manifest_ids if candidate_id not in metric_by_id]
    extra = [candidate_id for candidate_id in metric_ids if candidate_id not in set(manifest_ids)]
    bad_boundary = [
        row["candidate_id"]
        for row in metrics
        if CLAIM_BOUNDARY not in str(row.get("claim_boundary") or "")
    ]
    incomplete = []
    for row in metrics:
        ok, issues = metric_row_complete(row)
        if not ok and len(incomplete) < 20:
            incomplete.append({"candidate_id": row.get("candidate_id"), "issues": issues})
    ready = len(metrics) == len(manifest) == TARGET_COMMON_INPUT_POOL and not extra and not bad_boundary and not incomplete
    return {
        "schema_version": "calibguard.stage18h_i2pnet_natural_metric_harm_audit.v1",
        "ready": ready,
        "manifest_rows": len(manifest),
        "result_rows": len(metrics),
        "missing_result_rows": len(missing),
        "extra_result_rows": len(extra),
        "claim_boundary": CLAIM_BOUNDARY,
        "bad_claim_boundary_rows": len(bad_boundary),
        "first_missing_result_ids": missing[:20],
        "first_extra_result_ids": extra[:20],
        "first_incomplete_rows": incomplete,
        "full_manifest_result_ready": len(missing) == 0 and len(extra) == 0,
    }


def queue_command(args: argparse.Namespace) -> list[str]:
    return [
        "python",
        "scripts/run_openpcdet_metric_harm_queue.py",
        "--candidates",
        str(args.candidate_cache),
        "--manifest",
        rel(args.manifest),
        "--output",
        rel(args.metric_harm),
        "--report-prefix",
        "outputs/stage18h_i2pnet_natural_bevfusion_metric_harm_10sweep_report",
        "--chunk-size",
        "512",
        "--batch-size",
        "4",
        "--effect-match-distance-m",
        "0.5",
        "--effect-match-distance-m",
        "1.0",
        "--effect-match-distance-m",
        "2.0",
        "--effect-match-distance-m",
        "4.0",
        "--route-name",
        "OpenPCDet-BEVFusion-I2PNet-natural",
        "--claim-boundary",
        CLAIM_BOUNDARY,
    ]


def write_audit_md(path: Path, report: dict[str, Any]) -> None:
    counts = report.get("primary_effect_label_counts") or {}
    metric_stats = report.get("metric_import", {}).get("stats", {})
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Stage18H I2PNet-natural direct writeback effect-label audit",
        "",
        "## Result",
        "",
        f"- Ready: `{str(report.get('ready')).lower()}`.",
        f"- Metric-harm rows: {report.get('metric_harm_rows')} / {TARGET_COMMON_INPUT_POOL}.",
        f"- Effect-label rows: {report.get('effect_label_rows')} / {TARGET_COMMON_INPUT_POOL}.",
        f"- Beneficial / harmful / no-risk: {counts.get('beneficial', 0)} / {counts.get('harmful', 0)} / {counts.get('no_risk_change', 0)}.",
        f"- Materialized metric rows: {metric_stats.get('metric_rows_materialized', 0)}.",
        f"- Missing metric rows: {metric_stats.get('metric_rows_missing', TARGET_COMMON_INPUT_POOL)}.",
        f"- Legacy Stage18I rows newly imported on this run: {metric_stats.get('stage18i_legacy_cache_rows_imported', 0)}.",
        f"- Canonical Stage18H rows reused on this run: {metric_stats.get('stage18h_canonical_rows_imported', 0)}.",
        "",
        "## Boundary",
        "",
        "- Stage18H is direct writeback effect labeling only.",
        "- The frozen CalibGuard policy is not executed.",
        "- No threshold is retuned, and Stage10 remains the BEVCalib-natural main table.",
        "- Compatible subset rows are diagnostic only; native 4,918 compatible rows are a reference count, not the Stage18H label pool.",
        "",
        "## Next command for full materialization",
        "",
        "```bash",
        " ".join(report.get("next_metric_queue_command") or []),
        "```",
        "",
    ]
    failures = report.get("failures") or []
    if failures:
        lines += ["## Failures", "", *(f"- {item}" for item in failures[:20]), ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    failures = preflight_failures()
    manifest, manifest_failures = manifest_rows(args.common_input)
    failures.extend(manifest_failures)
    write_jsonl(args.manifest, manifest)

    metric_rows, metric_import = load_metric_rows(
        manifest=manifest,
        canonical_path=args.metric_harm,
        old_cache_path=args.old_metric_cache,
    )
    write_jsonl(args.metric_harm, metric_rows)
    metric_audit = build_metric_audit(manifest, metric_rows)
    write_json(args.metric_audit, metric_audit)

    effect_rows, label_summary = build_effect_labels(metric_rows)
    label_fieldnames = [
        "schema_version",
        "candidate_id",
        "sample_token",
        "split",
        "upstream_source",
        "protocol",
        "stage18h_primary_risk",
        "stage18h_primary_effect_label",
        "semantic_effect_label",
        "stage18h_primary_optimal_action",
        "DeltaH",
        "R1_label",
        "R2_label",
        "R3_label",
        "R4_label",
        "R5_label",
        "risk_consensus_label",
        "labels_used_for_convention_selection",
        "labels_used_for_policy_execution",
        "policy_executed",
        "label_rule",
        "claim_boundary",
    ]
    write_csv(args.effect_labels, effect_rows, label_fieldnames)

    direct_rows, direct_debug = build_direct_audit_rows(manifest, effect_rows)
    write_csv(args.direct_audit, direct_rows)

    manifest_ids = {row["candidate_id"] for row in manifest}
    label_by_id = {row["candidate_id"]: row["stage18h_primary_effect_label"] for row in effect_rows}
    stage18f = read_json(STAGE18F_REPORT)
    magnitude_rows, magnitude_summary = build_magnitude_bins(
        manifest_ids=manifest_ids,
        label_by_id=label_by_id,
        stage18f_report=stage18f,
    )
    write_csv(args.magnitude_bins, magnitude_rows)
    compatible_rows, compatible_summary = build_compatible_diagnostic(
        manifest_ids=manifest_ids,
        label_by_id=label_by_id,
    )
    write_csv(args.compatible_diagnostic, compatible_rows)

    primary_counts = label_summary.get("primary_effect_label_counts") or {}
    full_labels = len(effect_rows) == len(manifest) == TARGET_COMMON_INPUT_POOL
    invariants = {
        "target_common_input_pool": len(manifest),
        "rank0_only": True,
        "T_prop_convention": "fixed_absolute_pred",
        "labels_used_for_convention_selection": False,
        "policy_executed": False,
        "threshold_retuned": False,
        "stage10_policy_changed": False,
        "stage10_12_main_table_changed": False,
        "full_pool_effect_labels_materialized": full_labels,
        "frozen_policy_audit_materialized": False,
    }
    if label_summary.get("label_failure_count"):
        failures.append(f"effect label failures: {label_summary['label_failure_count']}")
    if not metric_audit["ready"]:
        failures.append(f"metric harm incomplete: {metric_audit['result_rows']}/{metric_audit['manifest_rows']}")
    ready = not failures and full_labels and metric_audit["ready"]
    interpretation = "partial_stage18h_metric_harm_cache_imported"
    if ready:
        if int(primary_counts.get("harmful", 0) or 0) or int(primary_counts.get("no_risk_change", 0) or 0):
            interpretation = "second_upstream_direct_writeback_risk_observed"
        elif int(primary_counts.get("beneficial", 0) or 0) < 20:
            interpretation = "i2pnet_direct_writeback_clean_but_under_effective"
        else:
            interpretation = "i2pnet_direct_writeback_observed_clean_effective_distribution"

    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "ready": ready,
        "audit_ready": args.allow_partial or ready,
        "stage": "stage18h_i2pnet_natural_direct_writeback_effect_labels",
        "protocol": "I2PNet-natural",
        "fixed_downstream": "OpenPCDet-BEVFusion",
        **invariants,
        "metric_harm_rows": len(metric_rows),
        "effect_label_rows": len(effect_rows),
        "primary_effect_label_counts": primary_counts,
        "risk_label_counts": label_summary.get("risk_label_counts"),
        "risk_delta_summary": label_summary.get("risk_delta_summary"),
        "metric_import": metric_import,
        "metric_audit": metric_audit,
        "direct_writeback_audit": direct_rows,
        "magnitude_summary": magnitude_summary,
        "compatible_subset_summary": compatible_summary,
        "direct_debug": direct_debug,
        "interpretation": interpretation,
        "claim_boundary": {
            "stage10_remains_frozen_main_anchor": True,
            "direct_writeback_only": True,
            "not_zero_shot_transfer": True,
            "stage18i_must_run_after_stage18h": True,
            "compatible_subset_diagnostic_only": True,
            "native_4918_compatible_rows_reference_only": True,
            "policy_changed": False,
            "threshold_retuned": False,
            "labels_used_for_policy_execution": False,
            "downstream_used_for_policy_execution": False,
            "downstream_used_for_offline_effect_labels": True,
        },
        "outputs": {
            "direct_metric_harm_manifest": rel(args.manifest),
            "metric_harm_jsonl": rel(args.metric_harm),
            "metric_harm_audit": rel(args.metric_audit),
            "effect_labels_csv": rel(args.effect_labels),
            "direct_writeback_audit": rel(args.direct_audit),
            "magnitude_bins": rel(args.magnitude_bins),
            "compatible_subset_diagnostic": rel(args.compatible_diagnostic),
            "report": rel(args.report),
            "audit_md": rel(args.audit_md),
        },
        "next_metric_queue_command": queue_command(args),
        "failures": failures,
    }
    write_json(args.report, report)
    write_audit_md(args.audit_md, report)
    print(
        json.dumps(
            {
                "ready": ready,
                "audit_ready": report["audit_ready"],
                "metric_harm_rows": len(metric_rows),
                "effect_label_rows": len(effect_rows),
                "primary_effect_label_counts": primary_counts,
                "failures": failures[:5],
                "outputs": report["outputs"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if not ready and not args.allow_partial:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
