#!/usr/bin/env python3
"""Stage22-C I2PNet top-m label materialization and bank-oracle audit.

This stage fills the I2PNet-natural non-rank0 label gap left by Stage22-A/B.
It is still an offline audit: labels may be used for training targets and
oracle upper bounds, but never for policy execution.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_stage5_risk_optimal_effect_labels as stage5


DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
OUTPUTS = ROOT / "outputs"

STAGE22A_REPORT = OUTPUTS / "stage22a_full_data_to_downstream_contract_report.json"
STAGE22A_CANDIDATES = OUTPUTS / "stage22a_candidate_bank_contract.csv"
STAGE22B_REPORT = OUTPUTS / "stage22b_candidate_bank_oracle_report.json"
STAGE18H_LABELS = OUTPUTS / "stage18h_i2pnet_natural_effect_labels.csv"
I2PNET_NATURAL_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "i2pnet_natural_candidates_nuscenes_trainval.jsonl"

MANIFEST = OUTPUTS / "stage22c_i2pnet_topm_direct_metric_harm_manifest.jsonl"
METRIC_HARM = OUTPUTS / "stage22c_i2pnet_topm_bevfusion_metric_harm_10sweep.jsonl"
METRIC_AUDIT = OUTPUTS / "stage22c_i2pnet_topm_metric_harm_audit.json"
NEW_EFFECT_LABELS = OUTPUTS / "stage22c_i2pnet_rank1_effect_labels.csv"
I2PNET_TOPM_LABELS = OUTPUTS / "stage22c_i2pnet_topm_effect_labels.csv"
LABEL_AUDIT = OUTPUTS / "stage22c_label_availability_audit.csv"
METHOD_TABLE = OUTPUTS / "stage22c_topm_oracle_method_table.csv"
ORACLE_DECISIONS = OUTPUTS / "stage22c_topm_oracle_decisions.jsonl"
BEST_SOURCE_RANK = OUTPUTS / "stage22c_best_source_rank_oracle.csv"
SOURCE_RANK_DISAGREEMENT = OUTPUTS / "stage22c_source_rank_disagreement.csv"
REPORT_JSON = OUTPUTS / "stage22c_i2pnet_topm_label_materialization_report.json"
AUDIT_MD = OUTPUTS / "stage22c_i2pnet_topm_label_materialization_audit.md"

STAGE = "stage22c_i2pnet_topm_label_materialization"
SCHEMA_VERSION = "calibguard.stage22c_i2pnet_topm_label_materialization.v1"
MANIFEST_SCHEMA_VERSION = "calibguard.stage22c_i2pnet_topm_metric_manifest.v1"
EFFECT_LABEL_SCHEMA_VERSION = "calibguard.stage22c_i2pnet_topm_effect_label.v1"
TARGET_SAMPLES = 34_149
LABELS = ("beneficial", "harmful", "no_risk_change")
CLAIM_BOUNDARY = "stage22c_i2pnet_topm_direct_writeback_effect_label_materialization"
METRIC_MANIFEST_BOUNDARY = "stage22c_i2pnet_rank1_topm_direct_writeback_no_policy"
DISTANCES = {"0.5", "1.0", "2.0", "4.0"}
SOURCE_PRIORITY = {"BEVCalib-natural": 0, "I2PNet-natural": 1}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means full Stage22-A common-input pool")
    parser.add_argument("--candidate-bank", type=Path, default=STAGE22A_CANDIDATES)
    parser.add_argument("--i2pnet-candidates", type=Path, default=I2PNET_NATURAL_CANDIDATES)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--metric-harm", type=Path, default=METRIC_HARM)
    parser.add_argument("--metric-audit", type=Path, default=METRIC_AUDIT)
    parser.add_argument("--new-effect-labels", type=Path, default=NEW_EFFECT_LABELS)
    parser.add_argument("--i2pnet-topm-labels", type=Path, default=I2PNET_TOPM_LABELS)
    parser.add_argument("--label-audit", type=Path, default=LABEL_AUDIT)
    parser.add_argument("--method-table", type=Path, default=METHOD_TABLE)
    parser.add_argument("--oracle-decisions", type=Path, default=ORACLE_DECISIONS)
    parser.add_argument("--best-source-rank", type=Path, default=BEST_SOURCE_RANK)
    parser.add_argument("--source-rank-disagreement", type=Path, default=SOURCE_RANK_DISAGREEMENT)
    parser.add_argument("--report", type=Path, default=REPORT_JSON)
    parser.add_argument("--audit-md", type=Path, default=AUDIT_MD)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Write partial materialization outputs without failing when metric-harm rows are incomplete.",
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
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")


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


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


def to_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return default


def finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def normalize_label(value: Any) -> str:
    text = str(value or "")
    if text in {"no-risk", "no_risk", "neutral"}:
        return "no_risk_change"
    return text if text in LABELS else "label_missing"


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
    return not failures, failures


def candidate_ids(path: Path) -> set[str]:
    return {str(row.get("candidate_id") or "") for row in iter_jsonl(path) or [] if row.get("candidate_id")}


def load_candidate_bank(path: Path, max_samples: int) -> list[dict[str, str]]:
    rows = read_csv(path)
    if not max_samples:
        return rows
    seen: list[str] = []
    keep: set[str] = set()
    for row in rows:
        token = str(row.get("sample_token") or "")
        if token and token not in keep:
            seen.append(token)
            keep.add(token)
            if len(seen) >= max_samples:
                break
    return [row for row in rows if str(row.get("sample_token") or "") in keep]


def topm_rows(candidate_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        row
        for row in candidate_rows
        if row.get("source") == "I2PNet-natural" and to_int(row.get("rank")) > 0
    ]


def build_manifest(rows: list[dict[str, str]], available_candidate_ids: set[str]) -> tuple[list[dict[str, Any]], list[str]]:
    failures: list[str] = []
    manifest: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_sample_rank: set[tuple[str, int]] = set()
    for row in rows:
        candidate_id = str(row.get("candidate_id") or "")
        sample_token = str(row.get("sample_token") or "")
        rank = to_int(row.get("rank"))
        if not candidate_id or not sample_token:
            failures.append("top-m row missing candidate_id or sample_token")
            continue
        key = (sample_token, rank)
        if candidate_id in seen_ids:
            failures.append(f"duplicate top-m candidate_id: {candidate_id}")
        if key in seen_sample_rank:
            failures.append(f"duplicate top-m sample/rank: {sample_token}/{rank}")
        if candidate_id not in available_candidate_ids:
            failures.append(f"top-m candidate missing from I2PNet natural cache: {candidate_id}")
        seen_ids.add(candidate_id)
        seen_sample_rank.add(key)
        manifest.append(
            {
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "manifest_index": len(manifest),
                "candidate_id": candidate_id,
                "sample_token": sample_token,
                "split": "i2pnet_natural_common_input_rank1_topm",
                "source_info": rel(STAGE22A_CANDIDATES),
                "upstream_source": "I2PNet",
                "protocol": "I2PNet-natural",
                "candidate_rank": rank,
                "metric_route": "direct_upstream_writeback_no_calibguard",
                "claim_boundary": METRIC_MANIFEST_BOUNDARY,
            }
        )
    return manifest, failures


def load_metric_rows(manifest: list[dict[str, Any]], metric_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sample_by_id = {row["candidate_id"]: row["sample_token"] for row in manifest}
    rank_by_id = {row["candidate_id"]: row["candidate_rank"] for row in manifest}
    manifest_ids = set(sample_by_id)
    selected: dict[str, dict[str, Any]] = {}
    stats = Counter()
    rejected: list[dict[str, Any]] = []
    for row in iter_jsonl(metric_path) or []:
        candidate_id = str(row.get("candidate_id") or "")
        stats["rows_read"] += 1
        if candidate_id not in manifest_ids:
            stats["rows_not_in_manifest"] += 1
            continue
        if str(row.get("sample_token") or "") != sample_by_id[candidate_id]:
            stats["sample_mismatch"] += 1
            rejected.append({"candidate_id": candidate_id, "reason": "sample_token_mismatch"})
            continue
        complete, issues = metric_row_complete(row)
        if not complete:
            stats["incomplete_rows"] += 1
            if len(rejected) < 20:
                rejected.append({"candidate_id": candidate_id, "reason": ";".join(issues)})
            continue
        normalized = dict(row)
        normalized["schema_version"] = "calibguard.nuscenes_openpcdet_metric_harm.v1"
        normalized["split"] = "i2pnet_natural_common_input_rank1_topm"
        normalized["candidate_rank"] = rank_by_id[candidate_id]
        normalized["claim_boundary"] = CLAIM_BOUNDARY
        normalized["metric_route"] = "OpenPCDet-BEVFusion-I2PNet-natural-topm MAX_SWEEPS=10 sample_detection_quality"
        selected[candidate_id] = normalized
        stats["rows_imported"] += 1
    ordered = [selected[row["candidate_id"]] for row in manifest if row["candidate_id"] in selected]
    stats["metric_rows_materialized"] = len(ordered)
    stats["metric_rows_missing"] = len(manifest) - len(ordered)
    stats["unique_metric_candidate_ids"] = len(selected)
    return ordered, {"stats": dict(stats), "first_rejected_metric_rows": rejected[:20]}


def build_metric_audit(manifest: list[dict[str, Any]], metrics: list[dict[str, Any]]) -> dict[str, Any]:
    manifest_ids = [row["candidate_id"] for row in manifest]
    metric_ids = [row["candidate_id"] for row in metrics]
    metric_set = set(metric_ids)
    manifest_set = set(manifest_ids)
    missing = [candidate_id for candidate_id in manifest_ids if candidate_id not in metric_set]
    extra = [candidate_id for candidate_id in metric_ids if candidate_id not in manifest_set]
    duplicate_metric_rows = len(metric_ids) - len(metric_set)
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
    return {
        "schema_version": "calibguard.stage22c_i2pnet_topm_metric_harm_audit.v1",
        "ready": len(metrics) == len(manifest) and not missing and not extra and not duplicate_metric_rows and not bad_boundary and not incomplete,
        "manifest_rows": len(manifest),
        "result_rows": len(metrics),
        "missing_result_rows": len(missing),
        "extra_result_rows": len(extra),
        "duplicate_metric_rows": duplicate_metric_rows,
        "claim_boundary": CLAIM_BOUNDARY,
        "bad_claim_boundary_rows": len(bad_boundary),
        "first_missing_result_ids": missing[:20],
        "first_extra_result_ids": extra[:20],
        "first_incomplete_rows": incomplete,
    }


def consensus_label(labels: list[str]) -> str:
    return stage5.consensus_label(labels)


def build_new_effect_labels(metric_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    functions = stage5.risk_functions()
    rows: list[dict[str, Any]] = []
    primary_counts: Counter[str] = Counter()
    risk_counts: dict[str, Counter[str]] = {name: Counter() for name in functions}
    risk_delta_values: dict[str, list[float]] = {name: [] for name in functions}
    failures: list[str] = []
    for metric_row in metric_rows:
        candidate_id = str(metric_row.get("candidate_id") or "")
        risk_outputs: dict[str, dict[str, Any]] = {}
        labels: list[str] = []
        try:
            for name, (computer, _) in functions.items():
                result = computer(metric_row)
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
        except Exception as exc:  # noqa: BLE001 - this is an audit stage.
            failures.append(f"{candidate_id}: {type(exc).__name__}: {exc}")
            continue
        primary = str(risk_outputs["R0_nuscenes_match_uniform"]["label"])
        primary_counts[primary] += 1
        rows.append(
            {
                "schema_version": EFFECT_LABEL_SCHEMA_VERSION,
                "candidate_id": candidate_id,
                "sample_token": metric_row.get("sample_token"),
                "split": "i2pnet_natural_common_input_rank1_topm",
                "upstream_source": "I2PNet",
                "protocol": "I2PNet-natural",
                "candidate_rank": metric_row.get("candidate_rank", 1),
                "stage22c_primary_risk": "R0_nuscenes_match_uniform",
                "stage22c_primary_effect_label": primary,
                "semantic_effect_label": primary,
                "stage22c_primary_optimal_action": stage5.optimal_action(primary),
                "DeltaH": risk_outputs["R0_nuscenes_match_uniform"]["risk_delta"],
                "R1_label": risk_outputs["R1_nuscenes_nds_recall_quality_proxy"]["label"],
                "R2_label": risk_outputs["R2_strict_localization"]["label"],
                "R3_label": risk_outputs["R3_vru_safety"]["label"],
                "R4_label": risk_outputs["R4_precision_pressure"]["label"],
                "R5_label": risk_outputs["R5_confidence_quality"]["label"],
                "risk_consensus_label": consensus_label(labels),
                "labels_used_for_policy_execution": False,
                "policy_executed": False,
                "label_rule": "DeltaH=H_R0(T_prop)-H_R0(T_base); beneficial if DeltaH<0, harmful if DeltaH>0, no-risk within EPS",
                "claim_boundary": "Stage22-C top-m labels are offline training/audit labels only; they are not execution inputs.",
            }
        )
    return rows, {
        "primary_effect_label_counts": dict(primary_counts),
        "risk_label_counts": {name: dict(counts) for name, counts in risk_counts.items()},
        "risk_delta_summary": {name: stage5.quantiles(values) for name, values in risk_delta_values.items()},
        "label_failures": failures[:20],
        "label_failure_count": len(failures),
    }


def load_stage18h_rank0_labels(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in read_csv(path):
        candidate_id = str(row.get("candidate_id") or "")
        if not candidate_id:
            continue
        out[candidate_id] = {
            "label": normalize_label(row.get("stage18h_primary_effect_label") or row.get("semantic_effect_label")),
            "DeltaH": row.get("DeltaH", ""),
            "R1_label": row.get("R1_label", ""),
            "R2_label": row.get("R2_label", ""),
            "R3_label": row.get("R3_label", ""),
            "R4_label": row.get("R4_label", ""),
            "R5_label": row.get("R5_label", ""),
            "risk_consensus_label": row.get("risk_consensus_label", ""),
            "label_source": "stage18h_rank0_reused",
        }
    return out


def build_i2pnet_topm_label_table(
    candidate_rows: list[dict[str, str]],
    rank0_labels: dict[str, dict[str, Any]],
    new_labels: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    new_by_id = {
        str(row["candidate_id"]): {
            "label": normalize_label(row.get("stage22c_primary_effect_label")),
            "DeltaH": row.get("DeltaH", ""),
            "R1_label": row.get("R1_label", ""),
            "R2_label": row.get("R2_label", ""),
            "R3_label": row.get("R3_label", ""),
            "R4_label": row.get("R4_label", ""),
            "R5_label": row.get("R5_label", ""),
            "risk_consensus_label": row.get("risk_consensus_label", ""),
            "label_source": "stage22c_topm_materialized",
        }
        for row in new_labels
    }
    table: list[dict[str, Any]] = []
    label_by_id: dict[str, dict[str, Any]] = {}
    for row in candidate_rows:
        if row.get("source") != "I2PNet-natural":
            continue
        candidate_id = str(row.get("candidate_id") or "")
        rank = to_int(row.get("rank"))
        label = rank0_labels.get(candidate_id) if rank == 0 else new_by_id.get(candidate_id)
        if label is None:
            label = {
                "label": "label_missing",
                "DeltaH": "",
                "R1_label": "",
                "R2_label": "",
                "R3_label": "",
                "R4_label": "",
                "R5_label": "",
                "risk_consensus_label": "",
                "label_source": "stage22c_metric_missing",
            }
        label_available = normalize_label(label.get("label")) in LABELS
        out = {
            "schema_version": "calibguard.stage22c_i2pnet_topm_effect_label_table.v1",
            "candidate_id": candidate_id,
            "sample_token": row.get("sample_token", ""),
            "source": "I2PNet-natural",
            "protocol": "I2PNet-natural",
            "rank": rank,
            "label_available_for_training_or_audit": label_available,
            "audit_label": normalize_label(label.get("label")),
            "DeltaH_for_audit_only": label.get("DeltaH", ""),
            "R1_label": label.get("R1_label", ""),
            "R2_label": label.get("R2_label", ""),
            "R3_label": label.get("R3_label", ""),
            "R4_label": label.get("R4_label", ""),
            "R5_label": label.get("R5_label", ""),
            "risk_consensus_label": label.get("risk_consensus_label", ""),
            "label_source": label.get("label_source", ""),
            "labels_used_for_policy_execution": False,
            "policy_executed": False,
            "claim_boundary": "Stage22-C labels are for offline training/audit and candidate-bank oracle only.",
        }
        table.append(out)
        label_by_id[candidate_id] = {
            "label": out["audit_label"],
            "DeltaH": out["DeltaH_for_audit_only"],
            "available": label_available,
            "label_source": out["label_source"],
        }
    return table, label_by_id


def combined_label_view(candidate_rows: list[dict[str, str]], i2pnet_label_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in candidate_rows:
        candidate_id = str(row.get("candidate_id") or "")
        source = str(row.get("source") or "")
        if source == "I2PNet-natural":
            label = i2pnet_label_by_id.get(candidate_id, {"label": "label_missing", "DeltaH": "", "available": False})
            audit_label = normalize_label(label.get("label"))
            delta = label.get("DeltaH", "")
            available = bool(label.get("available"))
        else:
            audit_label = normalize_label(row.get("audit_label"))
            delta = row.get("DeltaH_for_audit_only", "")
            available = audit_label in LABELS and to_bool(row.get("label_available_for_oracle"))
        out.append(
            {
                "candidate_id": candidate_id,
                "sample_token": row.get("sample_token", ""),
                "source": source,
                "protocol": row.get("protocol", ""),
                "rank": to_int(row.get("rank")),
                "audit_label": audit_label,
                "DeltaH_for_audit_only": delta,
                "label_available_for_oracle": available,
            }
        )
    return out


def direct_metric(rows: list[dict[str, Any]], method: str, role: str) -> dict[str, Any]:
    counts = Counter(normalize_label(row.get("audit_label")) for row in rows)
    return {
        "method": method,
        "pool_samples": len({row.get("sample_token") for row in rows}),
        "candidate_rows": len(rows),
        "accepted": len(rows),
        "beneficial": int(counts.get("beneficial", 0)),
        "harmful": int(counts.get("harmful", 0)),
        "no_risk_change": int(counts.get("no_risk_change", 0)),
        "label_missing": int(counts.get("label_missing", 0)),
        "oracle_uses_offline_labels": False,
        "oracle_used_for_policy_execution": False,
        "generated_new_extrinsics": False,
        "role": role,
    }


def oracle_sort_key(row: dict[str, Any]) -> tuple[float, int, int, str]:
    delta = finite_float(row.get("DeltaH_for_audit_only"))
    delta_key = delta if delta is not None else 0.0
    return (
        delta_key,
        to_int(row.get("rank"), 999),
        SOURCE_PRIORITY.get(str(row.get("source") or ""), 999),
        str(row.get("candidate_id") or ""),
    )


def select_oracle(rows: list[dict[str, Any]], mode: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_sample[str(row.get("sample_token") or "")].append(row)
    decisions: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    for token in sorted(by_sample):
        candidates = by_sample[token]
        beneficial = [
            row
            for row in candidates
            if normalize_label(row.get("audit_label")) == "beneficial" and to_bool(row.get("label_available_for_oracle"))
        ]
        beneficial.sort(key=oracle_sort_key)
        chosen = beneficial[0] if beneficial else None
        label_counts = Counter(normalize_label(row.get("audit_label")) for row in candidates)
        decision = {
            "schema_version": "calibguard.stage22c_topm_oracle_decision.v1",
            "oracle_mode": mode,
            "sample_token": token,
            "candidate_count": len(candidates),
            "label_available_candidates": sum(1 for row in candidates if to_bool(row.get("label_available_for_oracle"))),
            "label_missing_candidates": sum(1 for row in candidates if not to_bool(row.get("label_available_for_oracle"))),
            "beneficial_candidates": int(label_counts.get("beneficial", 0)),
            "harmful_candidates": int(label_counts.get("harmful", 0)),
            "no_risk_candidates": int(label_counts.get("no_risk_change", 0)),
            "selected_candidate_id": chosen.get("candidate_id") if chosen else "",
            "selected_source": chosen.get("source") if chosen else "",
            "selected_rank": chosen.get("rank") if chosen else "",
            "selected_label": normalize_label(chosen.get("audit_label")) if chosen else "",
            "selected_DeltaH": chosen.get("DeltaH_for_audit_only") if chosen else "",
            "oracle_action": "accept_existing_candidate" if chosen else "defer",
            "oracle_uses_offline_labels": True,
            "oracle_used_for_policy_execution": False,
            "generated_new_extrinsics": False,
        }
        decisions.append(decision)
        if chosen:
            selected.append(decision)
    return decisions, selected


def oracle_metric(rows: list[dict[str, Any]], selected: list[dict[str, Any]], method: str, role: str) -> dict[str, Any]:
    counts = Counter(normalize_label(row.get("selected_label")) for row in selected)
    return {
        "method": method,
        "pool_samples": len({row.get("sample_token") for row in rows}),
        "candidate_rows": len(rows),
        "accepted": len(selected),
        "beneficial": int(counts.get("beneficial", 0)),
        "harmful": int(counts.get("harmful", 0)),
        "no_risk_change": int(counts.get("no_risk_change", 0)),
        "label_missing": int(counts.get("label_missing", 0)),
        "oracle_uses_offline_labels": True,
        "oracle_used_for_policy_execution": False,
        "generated_new_extrinsics": False,
        "role": role,
    }


def label_audit_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row.get("source")), str(row.get("protocol")), to_int(row.get("rank")))].append(row)
    out: list[dict[str, Any]] = []
    for (source, protocol, rank), group in sorted(grouped.items()):
        counts = Counter(normalize_label(row.get("audit_label")) for row in group)
        missing = sum(1 for row in group if not to_bool(row.get("label_available_for_oracle")))
        out.append(
            {
                "source": source,
                "protocol": protocol,
                "rank": rank,
                "rows": len(group),
                "samples": len({row.get("sample_token") for row in group}),
                "label_available": len(group) - missing,
                "label_missing": missing,
                "beneficial": int(counts.get("beneficial", 0)),
                "harmful": int(counts.get("harmful", 0)),
                "no_risk_change": int(counts.get("no_risk_change", 0)),
                "use": "oracle_ready" if missing == 0 else "materialization_incomplete",
            }
        )
    return out


def best_source_rank_rows(decisions: list[dict[str, Any]], combined_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_sample: dict[str, dict[tuple[str, int], dict[str, Any]]] = defaultdict(dict)
    for row in combined_rows:
        by_sample[str(row.get("sample_token") or "")][(str(row.get("source") or ""), to_int(row.get("rank")))] = row
    out: list[dict[str, Any]] = []
    for decision in decisions:
        token = str(decision.get("sample_token") or "")
        cells = by_sample.get(token, {})
        item: dict[str, Any] = {
            "sample_token": token,
            "oracle_action": decision.get("oracle_action", ""),
            "selected_candidate_id": decision.get("selected_candidate_id", ""),
            "selected_source": decision.get("selected_source", ""),
            "selected_rank": decision.get("selected_rank", ""),
            "selected_DeltaH": decision.get("selected_DeltaH", ""),
            "beneficial_candidates": decision.get("beneficial_candidates", 0),
            "harmful_candidates": decision.get("harmful_candidates", 0),
            "no_risk_candidates": decision.get("no_risk_candidates", 0),
            "label_missing_candidates": decision.get("label_missing_candidates", 0),
            "oracle_uses_offline_labels": True,
            "oracle_used_for_policy_execution": False,
        }
        for source, prefix in (("BEVCalib-natural", "bevcalib"), ("I2PNet-natural", "i2pnet")):
            for rank in (0, 1):
                row = cells.get((source, rank), {})
                item[f"{prefix}_rank{rank}_label"] = normalize_label(row.get("audit_label"))
                item[f"{prefix}_rank{rank}_DeltaH"] = row.get("DeltaH_for_audit_only", "")
        out.append(item)
    return out


def disagreement_rows(best_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: Counter[tuple[Any, ...]] = Counter()
    for row in best_rows:
        key = (
            row.get("bevcalib_rank0_label"),
            row.get("bevcalib_rank1_label"),
            row.get("i2pnet_rank0_label"),
            row.get("i2pnet_rank1_label"),
            row.get("selected_source") or "defer",
            row.get("selected_rank") if row.get("selected_source") else "defer",
        )
        grouped[key] += 1
    return [
        {
            "bevcalib_rank0_label": key[0],
            "bevcalib_rank1_label": key[1],
            "i2pnet_rank0_label": key[2],
            "i2pnet_rank1_label": key[3],
            "oracle_selected_source": key[4],
            "oracle_selected_rank": key[5],
            "samples": count,
        }
        for key, count in sorted(grouped.items(), key=lambda item: (-item[1], item[0]))
    ]


def method_rows_and_decisions(combined_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rank0 = [row for row in combined_rows if to_int(row.get("rank")) == 0]
    bev_all = [row for row in combined_rows if row.get("source") == "BEVCalib-natural"]
    bev_rank0 = [row for row in rank0 if row.get("source") == "BEVCalib-natural"]
    i2p_all = [row for row in combined_rows if row.get("source") == "I2PNet-natural"]
    i2p_rank0 = [row for row in rank0 if row.get("source") == "I2PNet-natural"]
    method_rows: list[dict[str, Any]] = [
        {
            "method": "No update",
            "pool_samples": len({row.get("sample_token") for row in rank0}),
            "candidate_rows": 0,
            "accepted": 0,
            "beneficial": 0,
            "harmful": 0,
            "no_risk_change": 0,
            "label_missing": 0,
            "oracle_uses_offline_labels": False,
            "oracle_used_for_policy_execution": False,
            "generated_new_extrinsics": False,
            "role": "safe_lower_bound",
        },
        direct_metric(bev_all, "BEVCalib native top-m direct writeback", "main_source_topm_direct_baseline"),
        direct_metric(i2p_all, "I2PNet native top-m direct writeback", "second_source_topm_direct_baseline"),
        direct_metric(rank0, "BEVCalib + I2PNet rank0 direct writeback", "rank0_multiwrite_baseline"),
        direct_metric(combined_rows, "BEVCalib + I2PNet top-m direct writeback", "non_executable_multiwrite_topm_baseline"),
    ]
    decision_rows: list[dict[str, Any]] = []
    primary_decisions: list[dict[str, Any]] = []
    for mode, rows, role in (
        ("BEVCalib native top-m oracle", bev_all, "bevcalib_existing_topm_headroom"),
        ("I2PNet rank0 common oracle", i2p_rank0, "i2pnet_rank0_headroom"),
        ("I2PNet native top-m oracle", i2p_all, "i2pnet_existing_topm_headroom"),
        ("BEVCalib + I2PNet rank0 bank oracle", rank0, "rank0_multi_source_headroom"),
        ("BEVCalib + I2PNet top-m bank oracle", combined_rows, "primary_multi_source_topm_headroom"),
    ):
        decisions, selected = select_oracle(rows, mode)
        decision_rows.extend(decisions)
        if mode == "BEVCalib + I2PNet top-m bank oracle":
            primary_decisions = decisions
        method_rows.append(oracle_metric(rows, selected, mode, role))
    return method_rows, decision_rows, primary_decisions


def queue_command(args: argparse.Namespace) -> list[str]:
    return [
        "python",
        "scripts/run_openpcdet_metric_harm_queue.py",
        "--candidates",
        str(args.i2pnet_candidates),
        "--manifest",
        rel(args.manifest),
        "--output",
        rel(args.metric_harm),
        "--report-prefix",
        "outputs/stage22c_i2pnet_topm_bevfusion_metric_harm_10sweep_report",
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
        "OpenPCDet-BEVFusion-I2PNet-natural-topm",
        "--claim-boundary",
        CLAIM_BOUNDARY,
    ]


def write_audit_md(path: Path, report: dict[str, Any]) -> None:
    primary = report.get("primary_topm_bank_oracle") or {}
    i2p = report.get("i2pnet_topm_oracle") or {}
    counts = report.get("new_rank1_effect_label_counts") or {}
    lines = [
        "# Stage22-C I2PNet top-m label materialization",
        "",
        "## Result",
        "",
        f"- Ready: `{str(report.get('ready')).lower()}`.",
        f"- Smoke only: `{str(report.get('smoke_only')).lower()}`.",
        f"- I2PNet rank1/top-m labels materialized: {report.get('topm_effect_label_rows')} / {report.get('topm_manifest_rows')}.",
        f"- Rank1 beneficial / harmful / no-risk: {counts.get('beneficial', 0)} / {counts.get('harmful', 0)} / {counts.get('no_risk_change', 0)}.",
        f"- I2PNet top-m oracle: {i2p.get('beneficial', 0)} / {i2p.get('harmful', 0)} / {i2p.get('no_risk_change', 0)}.",
        f"- BEVCalib+I2PNet top-m bank oracle: {primary.get('beneficial', 0)} / {primary.get('harmful', 0)} / {primary.get('no_risk_change', 0)}.",
        "",
        "## Boundary",
        "",
        "- Stage22-C labels are offline effect labels for training and audit only.",
        "- No CalibGuard policy threshold is selected or changed.",
        "- No candidate extrinsic is generated, fused, or optimized.",
        "- Oracle rows use offline labels and are not executable policy decisions.",
        "",
        "## Resume metric materialization",
        "",
        "```bash",
        " ".join(report.get("next_metric_queue_command") or []),
        "```",
        "",
    ]
    failures = report.get("failures") or []
    if failures:
        lines += ["## Failures", "", *(f"- {item}" for item in failures[:20]), ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    stage22a = read_json(STAGE22A_REPORT)
    stage22b = read_json(STAGE22B_REPORT)
    failures: list[str] = []
    if stage22a.get("ready") is not True:
        failures.append("Stage22-A report is not ready")
    if stage22b.get("ready") is not True:
        failures.append("Stage22-B report is not ready")

    candidate_rows = load_candidate_bank(args.candidate_bank, args.max_samples)
    target_samples = len({row.get("sample_token") for row in candidate_rows if to_int(row.get("rank")) == 0})
    expected_topm = target_samples
    rank1_rows = topm_rows(candidate_rows)
    manifest, manifest_failures = build_manifest(rank1_rows, candidate_ids(args.i2pnet_candidates))
    failures.extend(manifest_failures)
    write_jsonl(args.manifest, manifest)

    metric_rows, metric_import = load_metric_rows(manifest, args.metric_harm)
    write_jsonl(args.metric_harm, metric_rows)
    metric_audit = build_metric_audit(manifest, metric_rows)
    write_json(args.metric_audit, metric_audit)

    new_effect_rows, label_summary = build_new_effect_labels(metric_rows)
    new_label_fields = [
        "schema_version",
        "candidate_id",
        "sample_token",
        "split",
        "upstream_source",
        "protocol",
        "candidate_rank",
        "stage22c_primary_risk",
        "stage22c_primary_effect_label",
        "semantic_effect_label",
        "stage22c_primary_optimal_action",
        "DeltaH",
        "R1_label",
        "R2_label",
        "R3_label",
        "R4_label",
        "R5_label",
        "risk_consensus_label",
        "labels_used_for_policy_execution",
        "policy_executed",
        "label_rule",
        "claim_boundary",
    ]
    write_csv(args.new_effect_labels, new_effect_rows, new_label_fields)

    rank0_labels = load_stage18h_rank0_labels(STAGE18H_LABELS)
    i2pnet_topm_table, i2pnet_label_by_id = build_i2pnet_topm_label_table(candidate_rows, rank0_labels, new_effect_rows)
    write_csv(args.i2pnet_topm_labels, i2pnet_topm_table)

    combined_rows = combined_label_view(candidate_rows, i2pnet_label_by_id)
    label_rows = label_audit_rows(combined_rows)
    write_csv(args.label_audit, label_rows)

    method_rows, decisions, primary_decisions = method_rows_and_decisions(combined_rows)
    write_csv(args.method_table, method_rows)
    write_jsonl(args.oracle_decisions, decisions)
    best_rows = best_source_rank_rows(primary_decisions, combined_rows)
    write_csv(args.best_source_rank, best_rows)
    disagreement = disagreement_rows(best_rows)
    write_csv(args.source_rank_disagreement, disagreement)

    if len(rank1_rows) != expected_topm:
        failures.append(f"I2PNet top-m rows {len(rank1_rows)} != expected {expected_topm}")
    if label_summary.get("label_failure_count"):
        failures.append(f"effect label failures: {label_summary['label_failure_count']}")
    if not metric_audit["ready"]:
        failures.append(f"metric harm incomplete: {metric_audit['result_rows']}/{metric_audit['manifest_rows']}")
    missing_labels = sum(1 for row in combined_rows if not to_bool(row.get("label_available_for_oracle")))
    full_run = args.max_samples == 0
    smoke_only = args.max_samples > 0
    materialized_complete = len(new_effect_rows) == len(manifest) == expected_topm
    ready = not failures and materialized_complete and (not full_run or expected_topm == TARGET_SAMPLES)
    audit_ready = ready or bool(args.allow_partial)

    primary = next(
        row for row in method_rows if row["method"] == "BEVCalib + I2PNet top-m bank oracle"
    )
    rank0_primary = next(
        row for row in method_rows if row["method"] == "BEVCalib + I2PNet rank0 bank oracle"
    )
    i2p_topm = next(row for row in method_rows if row["method"] == "I2PNet native top-m oracle")
    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "ready": ready,
        "audit_ready": audit_ready,
        "smoke_only": smoke_only,
        "target_common_input_pool": TARGET_SAMPLES,
        "sample_rows": target_samples,
        "topm_manifest_rows": len(manifest),
        "metric_harm_rows": len(metric_rows),
        "topm_effect_label_rows": len(new_effect_rows),
        "i2pnet_topm_label_table_rows": len(i2pnet_topm_table),
        "label_missing_rows_after_stage22c": missing_labels,
        "new_rank1_effect_label_counts": label_summary.get("primary_effect_label_counts") or {},
        "risk_label_counts": label_summary.get("risk_label_counts"),
        "risk_delta_summary": label_summary.get("risk_delta_summary"),
        "metric_import": metric_import,
        "metric_audit": metric_audit,
        "primary_rank0_bank_oracle": rank0_primary,
        "i2pnet_topm_oracle": i2p_topm,
        "primary_topm_bank_oracle": primary,
        "topm_oracle_delta_vs_rank0_oracle": {
            "accepted_delta": int(primary.get("accepted", 0)) - int(rank0_primary.get("accepted", 0)),
            "beneficial_delta": int(primary.get("beneficial", 0)) - int(rank0_primary.get("beneficial", 0)),
        },
        "label_availability_summary": label_rows,
        "execution_boundary": {
            "labels_used_for_training_or_audit": True,
            "labels_used_for_policy_execution": False,
            "oracle_used_for_policy_execution": False,
            "policy_changed": False,
            "threshold_retuned": False,
            "stage10_main_table_unchanged": True,
            "generated_new_extrinsics": False,
            "downstream_used_for_offline_effect_labels": True,
            "downstream_used_for_policy_execution": False,
        },
        "inputs": {
            "stage22a_report": rel(STAGE22A_REPORT),
            "stage22b_report": rel(STAGE22B_REPORT),
            "candidate_bank": rel(args.candidate_bank),
            "i2pnet_natural_candidates": rel(args.i2pnet_candidates),
            "stage18h_rank0_labels": rel(STAGE18H_LABELS),
        },
        "outputs": {
            "direct_metric_harm_manifest": rel(args.manifest),
            "metric_harm_jsonl": rel(args.metric_harm),
            "metric_harm_audit": rel(args.metric_audit),
            "new_rank1_effect_labels": rel(args.new_effect_labels),
            "i2pnet_topm_effect_labels": rel(args.i2pnet_topm_labels),
            "label_availability_audit": rel(args.label_audit),
            "oracle_method_table": rel(args.method_table),
            "oracle_decisions": rel(args.oracle_decisions),
            "best_source_rank_oracle": rel(args.best_source_rank),
            "source_rank_disagreement": rel(args.source_rank_disagreement),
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
                "audit_ready": audit_ready,
                "smoke_only": smoke_only,
                "topm_effect_label_rows": len(new_effect_rows),
                "topm_manifest_rows": len(manifest),
                "primary_topm_bank_oracle": primary,
                "label_missing_rows_after_stage22c": missing_labels,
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
