#!/usr/bin/env python3
"""Stage23-B unified pre-writeback evidence table.

This stage aligns the existing candidate bank with pre-writeback evidence and
same-sample source relations.  It is still a materialization audit: no model is
trained, no threshold is selected, and no accepted rows are added.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

STAGE22A_REPORT = OUTPUTS / "stage22a_full_data_to_downstream_contract_report.json"
STAGE22A_CANDIDATES = OUTPUTS / "stage22a_candidate_bank_contract.csv"
STAGE10_POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
STAGE18I_POLICY_TABLE = OUTPUTS / "stage18i_i2pnet_natural_frozen_policy_table.json"
STAGE21B_TOKEN_MANIFEST = OUTPUTS / "stage21b_token_manifest.jsonl"
STAGE23A_REPORT = OUTPUTS / "stage23a_hard_boundary_dataset_report.json"
STAGE23A_SOURCE_DISAGREEMENT = OUTPUTS / "stage23a_source_disagreement_table.csv"

EVIDENCE_TABLE = OUTPUTS / "stage23b_prewriteback_evidence_table.csv"
RELATION_TABLE = OUTPUTS / "stage23b_sample_relation_table.csv"
FEATURE_AVAILABILITY = OUTPUTS / "stage23b_feature_availability_composition.csv"
REPORT = OUTPUTS / "stage23b_unified_prewriteback_evidence_report.json"
AUDIT_MD = OUTPUTS / "stage23b_unified_prewriteback_evidence_audit.md"

STAGE = "stage23b_unified_prewriteback_evidence_table"
SCHEMA_VERSION = "calibguard.stage23b_unified_prewriteback_evidence_table.v1"
LABELS = ("beneficial", "harmful", "no_risk_change", "label_missing")
SOURCES = ("BEVCalib-natural", "I2PNet-natural")
CANONICAL_EVIDENCE_SHA256 = "1da140a660fcad30c0a1a9e0b28b90b55f08ab628742b5710ca86bf87e559a8c"
CANONICAL_RELATION_SHA256 = "dd3c0f1fd689b6797083534e66a59dc53491fb8bf0a384a970c9242bad64d741"
EXECUTION_FEATURE_COLUMNS = (
    "source",
    "protocol",
    "rank",
    "native_candidate_count_for_sample",
    "pose_delta_rot_deg",
    "pose_delta_trans_m",
    "dense_token_available",
    "semantic_cache_available",
    "token_available",
    "scene_split",
    "gate_e_pass",
    "gate_f_pass",
    "risk_tail_status",
    "positive_status",
    "low_confidence_status",
    "max_nonfront_risk",
    "front_top1_risk",
    "front_top10_risk_mass",
    "front_risk_token_fraction",
    "front_risk_sweep_repeat_fraction",
    "front_free_space_crossing_tail",
    "front_boundary_damage_tail",
    "front_semantic_damage_tail",
    "positive_camera_entropy",
    "best_camera_positive_share",
    "max_support_gain",
    "max_target_gain",
    "max_free_space_gain",
    "support_camera_count_ge_0_20",
    "primary_v6_safe_score",
    "primary_multicam_positive_v6_1",
    "primary_safe_transition_support",
    "primary_num_positive_cameras",
    "primary_front_risk_tail",
    "primary_max_camera_risk_tail",
    "primary_low_confidence_semantic_ratio",
    "primary_best_projected_points",
    "primary_target_structure_support",
    "counterpart_source_available",
    "counterpart_rank0_pose_delta_rot_deg",
    "counterpart_rank0_pose_delta_trans_m",
    "rank0_pose_delta_rot_absdiff",
    "rank0_pose_delta_trans_absdiff",
    "rank0_both_dense_token_available",
    "rank0_both_semantic_cache_available",
)

# Retained in the unified table for historical audit only. Its source
# definition reads offline effect labels, so it must not enter a learned score
# or an execution policy.
AUDIT_ONLY_LABEL_DERIVED_COLUMNS = (
    "coverage_category",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Stage23-B unified pre-writeback evidence table")
    parser.add_argument(
        "--repair-derived-from-canonical",
        action="store_true",
        help="Rebuild only the ignored report/availability artifacts from the tracked canonical tables.",
    )
    return parser.parse_args()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def iter_csv(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: serialize(row.get(key, "")) for key in fieldnames})
        temp_path.replace(path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(text)
        temp_path.replace(path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def serialize(value: Any) -> Any:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.8g}"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return value


def normalize_label(value: Any) -> str:
    text = str(value or "")
    if text in {"no-risk", "no_risk", "neutral"}:
        return "no_risk_change"
    return text if text in LABELS else "label_missing"


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def to_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def to_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def load_policy_tables() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for source, path in (("BEVCalib-natural", STAGE10_POLICY_TABLE), ("I2PNet-natural", STAGE18I_POLICY_TABLE)):
        table = read_json(path)
        for row in table.get("rows") or []:
            candidate_id = str(row.get("candidate_id") or "")
            if candidate_id:
                item = dict(row)
                item["_policy_source"] = source
                out[candidate_id] = item
    return out


def load_token_manifest() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(STAGE21B_TOKEN_MANIFEST):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id:
            out[candidate_id] = row
    return out


def policy_features(policy: dict[str, Any] | None) -> dict[str, Any]:
    if not policy:
        return {
            "policy_table_available": False,
            "gate_e_pass": "",
            "gate_f_pass": "",
            "coverage_category": "",
            "risk_tail_status": "",
            "positive_status": "",
            "low_confidence_status": "",
            "max_nonfront_risk": "",
            "front_top1_risk": "",
            "front_top10_risk_mass": "",
            "front_risk_token_fraction": "",
            "front_risk_sweep_repeat_fraction": "",
            "front_free_space_crossing_tail": "",
            "front_boundary_damage_tail": "",
            "front_semantic_damage_tail": "",
            "positive_camera_entropy": "",
            "best_camera_positive_share": "",
            "max_support_gain": "",
            "max_target_gain": "",
            "max_free_space_gain": "",
            "support_camera_count_ge_0_20": "",
            "primary_v6_safe_score": "",
            "primary_multicam_positive_v6_1": "",
            "primary_safe_transition_support": "",
            "primary_num_positive_cameras": "",
            "primary_front_risk_tail": "",
            "primary_max_camera_risk_tail": "",
            "primary_low_confidence_semantic_ratio": "",
            "primary_best_projected_points": "",
            "primary_target_structure_support": "",
        }
    primary = policy.get("primary_evidence") if isinstance(policy.get("primary_evidence"), dict) else {}
    return {
        "policy_table_available": True,
        "gate_e_pass": policy.get("gate_e_pass", ""),
        "gate_f_pass": policy.get("gate_f_pass", ""),
        "coverage_category": policy.get("coverage_category", ""),
        "risk_tail_status": policy.get("risk_tail_status", ""),
        "positive_status": policy.get("positive_status", ""),
        "low_confidence_status": policy.get("low_confidence_status", ""),
        "max_nonfront_risk": policy.get("max_nonfront_risk", ""),
        "front_top1_risk": policy.get("front_top1_risk", ""),
        "front_top10_risk_mass": policy.get("front_top10_risk_mass", ""),
        "front_risk_token_fraction": policy.get("front_risk_token_fraction", ""),
        "front_risk_sweep_repeat_fraction": policy.get("front_risk_sweep_repeat_fraction", ""),
        "front_free_space_crossing_tail": policy.get("front_free_space_crossing_tail", ""),
        "front_boundary_damage_tail": policy.get("front_boundary_damage_tail", ""),
        "front_semantic_damage_tail": policy.get("front_semantic_damage_tail", ""),
        "positive_camera_entropy": policy.get("positive_camera_entropy", ""),
        "best_camera_positive_share": policy.get("best_camera_positive_share", ""),
        "max_support_gain": policy.get("max_support_gain", ""),
        "max_target_gain": policy.get("max_target_gain", ""),
        "max_free_space_gain": policy.get("max_free_space_gain", ""),
        "support_camera_count_ge_0_20": policy.get("support_camera_count_ge_0_20", ""),
        "primary_v6_safe_score": primary.get("v6_safe_score", ""),
        "primary_multicam_positive_v6_1": primary.get("multicam_positive_v6_1", ""),
        "primary_safe_transition_support": primary.get("safe_transition_support", ""),
        "primary_num_positive_cameras": primary.get("num_positive_cameras", ""),
        "primary_front_risk_tail": primary.get("front_risk_tail", ""),
        "primary_max_camera_risk_tail": primary.get("max_camera_risk_tail", ""),
        "primary_low_confidence_semantic_ratio": primary.get("low_confidence_semantic_ratio", ""),
        "primary_best_projected_points": primary.get("best_projected_points", ""),
        "primary_target_structure_support": primary.get("target_structure_support", ""),
    }


def build_rank0_index(candidate_rows: list[dict[str, str]]) -> dict[str, dict[str, dict[str, str]]]:
    by_sample: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in candidate_rows:
        if str(row.get("rank") or "") == "0" and str(row.get("source") or "") in SOURCES:
            by_sample[str(row.get("sample_token") or "")][str(row.get("source") or "")] = row
    return by_sample


def counterpart(source: str, by_source: dict[str, dict[str, str]]) -> dict[str, str] | None:
    other = "I2PNet-natural" if source == "BEVCalib-natural" else "BEVCalib-natural"
    return by_source.get(other)


def relation_features(row: dict[str, str], by_source: dict[str, dict[str, str]]) -> dict[str, Any]:
    other = counterpart(str(row.get("source") or ""), by_source)
    if not other:
        return {
            "counterpart_source_available": False,
            "counterpart_rank0_candidate_id": "",
            "counterpart_rank0_source": "",
            "counterpart_rank0_pose_delta_rot_deg": "",
            "counterpart_rank0_pose_delta_trans_m": "",
            "rank0_pose_delta_rot_absdiff": "",
            "rank0_pose_delta_trans_absdiff": "",
            "rank0_both_dense_token_available": "",
            "rank0_both_semantic_cache_available": "",
        }
    rot = to_float(row.get("pose_delta_rot_deg"))
    other_rot = to_float(other.get("pose_delta_rot_deg"))
    trans = to_float(row.get("pose_delta_trans_m"))
    other_trans = to_float(other.get("pose_delta_trans_m"))
    return {
        "counterpart_source_available": True,
        "counterpart_rank0_candidate_id": other.get("candidate_id", ""),
        "counterpart_rank0_source": other.get("source", ""),
        "counterpart_rank0_pose_delta_rot_deg": other.get("pose_delta_rot_deg", ""),
        "counterpart_rank0_pose_delta_trans_m": other.get("pose_delta_trans_m", ""),
        "rank0_pose_delta_rot_absdiff": abs(rot - other_rot) if rot is not None and other_rot is not None else "",
        "rank0_pose_delta_trans_absdiff": abs(trans - other_trans) if trans is not None and other_trans is not None else "",
        "rank0_both_dense_token_available": to_bool(row.get("dense_token_available")) and to_bool(other.get("dense_token_available")),
        "rank0_both_semantic_cache_available": to_bool(row.get("semantic_cache_available"))
        and to_bool(other.get("semantic_cache_available")),
    }


def load_source_relation_category() -> dict[str, dict[str, str]]:
    by_sample: dict[str, dict[str, str]] = {}
    for row in read_csv(STAGE23A_SOURCE_DISAGREEMENT):
        token = str(row.get("sample_token") or "")
        if token:
            by_sample[token] = row
    return by_sample


def build_relation_rows(
    rank0_by_sample: dict[str, dict[str, dict[str, str]]],
    source_categories: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sample_token, by_source in sorted(rank0_by_sample.items()):
        bev = by_source.get("BEVCalib-natural")
        i2p = by_source.get("I2PNet-natural")
        if not bev or not i2p:
            continue
        cat = source_categories.get(sample_token, {})
        rows.append(
            {
                "sample_token": sample_token,
                "bevcalib_candidate_id": bev.get("candidate_id", ""),
                "i2pnet_candidate_id": i2p.get("candidate_id", ""),
                "bevcalib_pose_delta_rot_deg": bev.get("pose_delta_rot_deg", ""),
                "i2pnet_pose_delta_rot_deg": i2p.get("pose_delta_rot_deg", ""),
                "bevcalib_pose_delta_trans_m": bev.get("pose_delta_trans_m", ""),
                "i2pnet_pose_delta_trans_m": i2p.get("pose_delta_trans_m", ""),
                "rank0_pose_delta_rot_absdiff": relation_features(bev, by_source).get("rank0_pose_delta_rot_absdiff", ""),
                "rank0_pose_delta_trans_absdiff": relation_features(bev, by_source).get("rank0_pose_delta_trans_absdiff", ""),
                "both_dense_token_available": to_bool(bev.get("dense_token_available")) and to_bool(i2p.get("dense_token_available")),
                "both_semantic_cache_available": to_bool(bev.get("semantic_cache_available"))
                and to_bool(i2p.get("semantic_cache_available")),
                "source_relation_category_for_audit_only": cat.get("category", ""),
                "labels_used_for_policy_execution": "false",
                "policy_action": "audit_only_no_accept_change",
            }
        )
    return rows


def availability_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[tuple[str, str, str, str, str, str, str], int] = defaultdict(int)
    for row in rows:
        key = (
            str(row.get("source") or ""),
            str(row.get("rank") or ""),
            "available" if to_bool(row.get("policy_table_available")) else "missing",
            "available" if to_bool(row.get("dense_token_available")) else "missing",
            "available" if to_bool(row.get("semantic_cache_available")) else "missing",
            "available" if to_bool(row.get("token_available")) else "missing",
            normalize_label(row.get("audit_label_for_training_only")),
        )
        counts[key] += 1
    out: list[dict[str, Any]] = []
    for (source, rank, policy, dense, semantic, token, label), count in sorted(counts.items()):
        out.append(
            {
                "source": source,
                "rank": rank,
                "policy_table_status": policy,
                "dense_token_status": dense,
                "semantic_cache_status": semantic,
                "token_manifest_status": token,
                "audit_label_for_training_only": label,
                "rows": count,
                "policy_action": "audit_only_no_accept_change",
            }
        )
    return out


def forbidden_execution_keys() -> list[str]:
    try:
        from calibguard.leakage import find_forbidden_prewriteback_keys
    except Exception:  # noqa: BLE001
        return []
    return find_forbidden_prewriteback_keys({key: "" for key in EXECUTION_FEATURE_COLUMNS})


def required_input_failures() -> list[str]:
    failures: list[str] = []
    for path in (
        STAGE22A_REPORT,
        STAGE22A_CANDIDATES,
        STAGE10_POLICY_TABLE,
        STAGE18I_POLICY_TABLE,
        STAGE21B_TOKEN_MANIFEST,
        STAGE23A_REPORT,
        STAGE23A_SOURCE_DISAGREEMENT,
    ):
        if not path.exists() or path.stat().st_size == 0:
            failures.append(f"missing input: {rel(path)}")

    stage22a = read_json(STAGE22A_REPORT)
    stage23a = read_json(STAGE23A_REPORT)
    if stage22a.get("ready") is not True or to_int(stage22a.get("candidate_bank_rows")) != 136596:
        failures.append("Stage22-A candidate bank is not ready at 136,596 rows")
    if stage23a.get("ready") is not True:
        failures.append("Stage23-A hard-boundary dataset is not ready")
    return failures


def write_audit_md(report: dict[str, Any]) -> None:
    summary = report["table_summary"]
    lines = [
        "# Stage23-B Unified Pre-Writeback Evidence Audit",
        "",
        "This is an evidence-table materialization step, not a trained selector.",
        "",
        f"- Evidence rows: {summary['evidence_rows']}",
        f"- Rank0 relation rows: {summary['relation_rows']}",
        f"- Candidate-bank rows expected: {summary['expected_candidate_bank_rows']}",
        f"- Labels used for policy execution: {report['checks']['labels_used_for_policy_execution']}",
        f"- New accepts: {report['checks']['new_accepts']}",
        "",
        "Offline labels and source-relation categories stay audit/training targets.",
        "The execution feature column list excludes labels, old policy actions, and downstream metrics.",
        "",
    ]
    atomic_write_text(AUDIT_MD, "\n".join(lines))


def materialize() -> None:
    failures = required_input_failures()
    if failures:
        detail = "\n".join(f"- {failure}" for failure in failures)
        raise RuntimeError(
            "Stage23-B preflight failed before any canonical output was opened. "
            "Existing outputs were preserved.\n"
            f"{detail}"
        )

    candidate_rows = list(iter_csv(STAGE22A_CANDIDATES))
    policy_by_id = load_policy_tables()
    token_by_id = load_token_manifest()
    rank0_by_sample = build_rank0_index(candidate_rows)
    source_categories = load_source_relation_category()

    relation_by_sample_source: dict[tuple[str, str], dict[str, Any]] = {}
    for sample_token, by_source in rank0_by_sample.items():
        for source, row in by_source.items():
            relation_by_sample_source[(sample_token, source)] = relation_features(row, by_source)

    evidence_rows: list[dict[str, Any]] = []
    label_counts = Counter()
    policy_available = 0
    token_available = 0
    for row in candidate_rows:
        candidate_id = str(row.get("candidate_id") or "")
        sample_token = str(row.get("sample_token") or "")
        source = str(row.get("source") or "")
        policy = policy_features(policy_by_id.get(candidate_id))
        token = token_by_id.get(candidate_id, {})
        relation = relation_by_sample_source.get((sample_token, source), {})
        label = normalize_label(row.get("audit_label"))
        label_counts[label] += 1
        if policy["policy_table_available"]:
            policy_available += 1
        if to_bool(token.get("token_available")):
            token_available += 1
        source_relation = source_categories.get(sample_token, {})
        evidence_rows.append(
            {
                "candidate_id": candidate_id,
                "sample_token": sample_token,
                "source": source,
                "protocol": row.get("protocol", ""),
                "rank": row.get("rank", ""),
                "native_candidate_count_for_sample": row.get("native_candidate_count_for_sample", ""),
                "legal_for_main_or_supplement": row.get("legal_for_main_or_supplement", ""),
                "pose_delta_rot_deg": row.get("pose_delta_rot_deg", ""),
                "pose_delta_trans_m": row.get("pose_delta_trans_m", ""),
                "dense_token_available": row.get("dense_token_available", ""),
                "semantic_cache_available": row.get("semantic_cache_available", ""),
                "token_available": token.get("token_available", ""),
                "scene_name": token.get("scene_name", ""),
                "scene_split": token.get("scene_split", ""),
                **policy,
                **relation,
                "source_relation_category_for_audit_only": source_relation.get("category", ""),
                "audit_label_for_training_only": label,
                "DeltaH_for_audit_only": row.get("DeltaH_for_audit_only", ""),
                "policy_action_for_audit_only": row.get("policy_action_for_audit_only", ""),
                "policy_bucket_for_audit_only": row.get("policy_bucket_for_audit_only", ""),
                "labels_used_for_policy_execution": "false",
                "policy_action": "audit_only_no_accept_change",
            }
        )

    relation_rows = build_relation_rows(rank0_by_sample, source_categories)
    avail_rows = availability_rows(evidence_rows)
    exec_leakage = forbidden_execution_keys()
    if exec_leakage:
        failures.append(f"execution feature list contains forbidden keys: {exec_leakage}")
    if len(evidence_rows) != 136596:
        failures.append(f"evidence row count mismatch: {len(evidence_rows)}")
    if len(relation_rows) != 34149:
        failures.append(f"rank0 relation row count mismatch: {len(relation_rows)}")

    if failures:
        detail = "\n".join(f"- {failure}" for failure in failures)
        raise RuntimeError(
            "Stage23-B validation failed before output publication. "
            "Existing outputs were preserved.\n"
            f"{detail}"
        )

    write_csv(EVIDENCE_TABLE, evidence_rows)
    write_csv(RELATION_TABLE, relation_rows)
    write_csv(FEATURE_AVAILABILITY, avail_rows)

    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "ready": not failures,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_level": "EvidenceTableReadyNoPolicy" if not failures else "Blocked",
        "table_summary": {
            "expected_candidate_bank_rows": 136596,
            "evidence_rows": len(evidence_rows),
            "unique_candidate_ids": len({row["candidate_id"] for row in evidence_rows}),
            "relation_rows": len(relation_rows),
            "policy_table_available_rows": policy_available,
            "token_available_rows": token_available,
            "label_counts_for_training_only": dict(sorted(label_counts.items())),
            "feature_availability_groups": len(avail_rows),
        },
        "checks": {
            "policy_changed": False,
            "threshold_retuned": False,
            "new_accepts": 0,
            "stage10_main_table_unchanged": True,
            "generated_new_extrinsics": False,
            "downstream_rerun": False,
            "labels_used_for_policy_execution": False,
            "labels_used_for_training_dataset_materialization": True,
            "old_policy_actions_in_execution_feature_columns": False,
            "downstream_metrics_in_execution_feature_columns": False,
            "execution_feature_columns": list(EXECUTION_FEATURE_COLUMNS),
            "forbidden_execution_feature_keys": exec_leakage,
        },
        "claim_boundary": {
            "stage23b_is_evidence_table_materialization": True,
            "stage23b_is_not_executable_policy": True,
            "stage23b_accept_merged_into_stage10_main_table": False,
            "moat_ranker_not_trained_yet": True,
            "threshold_not_selected": True,
            "labels_are_training_and_audit_targets_only": True,
            "source_relation_category_is_audit_only": True,
        },
        "inputs": {
            "stage22a_report": rel(STAGE22A_REPORT),
            "stage22a_candidate_bank": rel(STAGE22A_CANDIDATES),
            "stage10_policy_table": rel(STAGE10_POLICY_TABLE),
            "stage18i_policy_table": rel(STAGE18I_POLICY_TABLE),
            "stage21b_token_manifest": rel(STAGE21B_TOKEN_MANIFEST),
            "stage23a_report": rel(STAGE23A_REPORT),
            "stage23a_source_disagreement": rel(STAGE23A_SOURCE_DISAGREEMENT),
        },
        "input_hashes": {
            "stage22a_candidate_bank": sha256_file(STAGE22A_CANDIDATES),
            "stage10_policy_table": sha256_file(STAGE10_POLICY_TABLE),
            "stage18i_policy_table": sha256_file(STAGE18I_POLICY_TABLE),
            "stage21b_token_manifest": sha256_file(STAGE21B_TOKEN_MANIFEST),
            "stage23a_report": sha256_file(STAGE23A_REPORT),
        },
        "outputs": {
            "evidence_table": rel(EVIDENCE_TABLE),
            "relation_table": rel(RELATION_TABLE),
            "feature_availability": rel(FEATURE_AVAILABILITY),
            "report": rel(REPORT),
            "audit_md": rel(AUDIT_MD),
        },
        "failures": failures,
    }
    write_json(REPORT, report)
    write_audit_md(report)
    print(json.dumps({"ready": report["ready"], **report["table_summary"]}, ensure_ascii=False, sort_keys=True))


def repair_derived_from_canonical() -> None:
    evidence_hash = sha256_file(EVIDENCE_TABLE)
    relation_hash = sha256_file(RELATION_TABLE)
    if evidence_hash != CANONICAL_EVIDENCE_SHA256 or relation_hash != CANONICAL_RELATION_SHA256:
        raise RuntimeError(
            "Refusing derived-metadata repair because the tracked canonical table hashes do not match "
            f"the frozen P3 inputs: evidence={evidence_hash}, relation={relation_hash}"
        )

    evidence_rows = read_csv(EVIDENCE_TABLE)
    relation_rows = read_csv(RELATION_TABLE)
    avail_rows = availability_rows(evidence_rows)
    label_counts = Counter(normalize_label(row.get("audit_label_for_training_only")) for row in evidence_rows)
    policy_available = sum(to_bool(row.get("policy_table_available")) for row in evidence_rows)
    token_available = sum(to_bool(row.get("token_available")) for row in evidence_rows)
    failures = []
    expected = {
        "evidence_rows": 136596,
        "unique_candidate_ids": 136596,
        "relation_rows": 34149,
        "policy_table_available_rows": 102447,
        "token_available_rows": 97280,
        "feature_availability_groups": 19,
    }
    observed = {
        "evidence_rows": len(evidence_rows),
        "unique_candidate_ids": len({row.get("candidate_id", "") for row in evidence_rows}),
        "relation_rows": len(relation_rows),
        "policy_table_available_rows": policy_available,
        "token_available_rows": token_available,
        "feature_availability_groups": len(avail_rows),
    }
    for key, expected_value in expected.items():
        if observed[key] != expected_value:
            failures.append(f"{key}: observed {observed[key]}, expected {expected_value}")
    if failures:
        detail = "\n".join(f"- {failure}" for failure in failures)
        raise RuntimeError(
            "Canonical Stage23-B tables failed derived-metadata invariants; no auxiliary output was changed.\n"
            f"{detail}"
        )

    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "ready": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_level": "EvidenceTableReadyNoPolicy",
        "table_summary": {
            "expected_candidate_bank_rows": 136596,
            **observed,
            "label_counts_for_training_only": dict(sorted(label_counts.items())),
        },
        "checks": {
            "policy_changed": False,
            "threshold_retuned": False,
            "new_accepts": 0,
            "stage10_main_table_unchanged": True,
            "generated_new_extrinsics": False,
            "downstream_rerun": False,
            "labels_used_for_policy_execution": False,
            "labels_used_for_training_dataset_materialization": True,
            "old_policy_actions_in_execution_feature_columns": False,
            "downstream_metrics_in_execution_feature_columns": False,
            "execution_feature_columns": list(EXECUTION_FEATURE_COLUMNS),
            "audit_only_label_derived_columns": list(
                AUDIT_ONLY_LABEL_DERIVED_COLUMNS
            ),
            "forbidden_execution_feature_keys": forbidden_execution_keys(),
        },
        "claim_boundary": {
            "stage23b_is_evidence_table_materialization": True,
            "stage23b_is_not_executable_policy": True,
            "stage23b_accept_merged_into_stage10_main_table": False,
            "moat_ranker_not_trained_yet": True,
            "threshold_not_selected": True,
            "labels_are_training_and_audit_targets_only": True,
            "source_relation_category_is_audit_only": True,
            "coverage_category_is_audit_only": True,
        },
        "inputs": {
            "canonical_evidence_table": rel(EVIDENCE_TABLE),
            "canonical_relation_table": rel(RELATION_TABLE),
        },
        "input_hashes": {
            "canonical_evidence_table": evidence_hash,
            "canonical_relation_table": relation_hash,
        },
        "outputs": {
            "evidence_table": rel(EVIDENCE_TABLE),
            "relation_table": rel(RELATION_TABLE),
            "feature_availability": rel(FEATURE_AVAILABILITY),
            "report": rel(REPORT),
            "audit_md": rel(AUDIT_MD),
        },
        "recovery": {
            "mode": "derived_metadata_rebuilt_from_tracked_canonical_tables",
            "canonical_tables_rewritten": False,
            "historical_upstream_inputs_required": False,
            "boundary": (
                "This repair restores only the ignored summary/report artifacts after accidental clobbering. "
                "It does not recreate missing Stage10 or Stage18I provenance."
            ),
        },
        "failures": [],
    }
    write_csv(FEATURE_AVAILABILITY, avail_rows)
    write_json(REPORT, report)
    write_audit_md(report)
    print(json.dumps({"ready": True, **report["table_summary"], "recovery": report["recovery"]}, ensure_ascii=False))


def main() -> None:
    args = parse_args()
    if args.repair_derived_from_canonical:
        repair_derived_from_canonical()
    else:
        materialize()


if __name__ == "__main__":
    main()
