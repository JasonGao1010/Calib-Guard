#!/usr/bin/env python3
"""Stage23-A hard-boundary dataset materialization.

This stage is a read-only bridge from prior failures to the next method route.
It turns the observed Stage10/21/22 boundary evidence into training and audit
tables for a future risk-aware candidate selector.  It does not execute a new
policy, retune thresholds, or add accepts.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

STAGE10_19_REPORT = OUTPUTS / "stage10_19_final_locked_full_audit_report.json"
STAGE10_23_REPORT = OUTPUTS / "stage10_23_defer_boundary_report.json"
STAGE10_23_NEAREST = OUTPUTS / "stage10_23_nearest_neighbor_ambiguity.csv"
STAGE21C_REPORT = OUTPUTS / "stage21c_clause_veto_induction_report.json"
STAGE21C_FULL_AUDIT = OUTPUTS / "stage21c_full_audit.csv"
STAGE21C_I2PNET_AUDIT = OUTPUTS / "stage21c_i2pnet_audit.csv"
STAGE21E_REPORT = OUTPUTS / "stage21e_bounded_fullres_fullpoint_report.json"
STAGE21E_SUBSET = OUTPUTS / "stage21e_subset_manifest.csv"
STAGE22A_REPORT = OUTPUTS / "stage22a_full_data_to_downstream_contract_report.json"
STAGE22A_CANDIDATES = OUTPUTS / "stage22a_candidate_bank_contract.csv"
STAGE22B_REPORT = OUTPUTS / "stage22b_candidate_bank_oracle_report.json"

HARD_CANDIDATES = OUTPUTS / "stage23a_hard_boundary_candidates.csv"
HARD_PAIRS = OUTPUTS / "stage23a_hard_boundary_pairs.csv"
TRIPLETS = OUTPUTS / "stage23a_hard_boundary_triplets.csv"
SOURCE_DISAGREEMENT = OUTPUTS / "stage23a_source_disagreement_table.csv"
EVIDENCE_MISSING = OUTPUTS / "stage23a_evidence_missing_table.csv"
COMPOSITION = OUTPUTS / "stage23a_hard_boundary_composition.csv"
REPORT = OUTPUTS / "stage23a_hard_boundary_dataset_report.json"
AUDIT_MD = OUTPUTS / "stage23a_hard_boundary_dataset_audit.md"

STAGE = "stage23a_hard_boundary_dataset"
SCHEMA_VERSION = "calibguard.stage23a_hard_boundary_dataset.v1"
LABELS = ("beneficial", "harmful", "no_risk_change", "label_missing")
RANK0_SOURCES = ("BEVCalib-natural", "I2PNet-natural")
EXECUTION_FEATURE_FIELDS = (
    "source",
    "protocol",
    "rank",
    "native_candidate_count_for_sample",
    "pose_delta_rot_deg",
    "pose_delta_trans_m",
    "dense_token_available",
    "semantic_cache_available",
)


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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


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
        writer.writerows([{key: serialize(row.get(key, "")) for key in fieldnames} for row in rows])


def serialize(value: Any) -> Any:
    if isinstance(value, bool):
        return "true" if value else "false"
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


def to_float(value: Any, default: str = "") -> str:
    if value in (None, ""):
        return default
    try:
        return f"{float(value):.8g}"
    except (TypeError, ValueError):
        return default


def to_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def add_tag(tags: dict[str, set[str]], candidate_id: str, tag: str) -> None:
    if candidate_id:
        tags[candidate_id].add(tag)


def add_meta(meta: dict[str, dict[str, Any]], candidate_id: str, payload: dict[str, Any]) -> None:
    if not candidate_id:
        return
    item = meta.setdefault(candidate_id, {})
    for key, value in payload.items():
        if value not in (None, ""):
            item.setdefault(key, value)


def candidate_category(bev_label: str, i2p_label: str) -> str:
    if bev_label == "beneficial" and i2p_label == "beneficial":
        return "both_beneficial"
    if bev_label == "beneficial" and i2p_label != "beneficial":
        return "bev_beneficial_i2p_unsafe"
    if i2p_label == "beneficial" and bev_label != "beneficial":
        return "i2p_beneficial_bev_unsafe"
    if bev_label == i2p_label:
        return f"both_{bev_label}"
    return f"unsafe_disagreement_{bev_label}_vs_{i2p_label}"


def load_candidate_bank() -> tuple[dict[str, dict[str, str]], dict[str, dict[str, dict[str, str]]], list[dict[str, Any]]]:
    by_id: dict[str, dict[str, str]] = {}
    rank0_by_sample: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    evidence_rows: list[dict[str, Any]] = []
    evidence_counts: dict[tuple[str, str, str, str, str], int] = defaultdict(int)

    for row in iter_csv(STAGE22A_CANDIDATES):
        candidate_id = str(row.get("candidate_id") or "")
        if not candidate_id:
            continue
        by_id[candidate_id] = row
        source = str(row.get("source") or "")
        rank = str(row.get("rank") or "")
        label = normalize_label(row.get("audit_label"))
        dense = "available" if to_bool(row.get("dense_token_available")) else "missing"
        semantic = "available" if to_bool(row.get("semantic_cache_available")) else "missing"
        evidence_counts[(source, rank, dense, semantic, label)] += 1
        if rank == "0" and source in RANK0_SOURCES:
            rank0_by_sample[str(row.get("sample_token") or "")][source] = row

    for (source, rank, dense, semantic, label), rows in sorted(evidence_counts.items()):
        evidence_rows.append(
            {
                "source": source,
                "rank": rank,
                "dense_token_status": dense,
                "semantic_cache_status": semantic,
                "audit_label": label,
                "rows": rows,
                "policy_action": "audit_only_no_accept_change",
            }
        )
    return by_id, rank0_by_sample, evidence_rows


def build_source_disagreement(
    rank0_by_sample: dict[str, dict[str, dict[str, str]]],
    tags: dict[str, set[str]],
    meta: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sample_token, by_source in sorted(rank0_by_sample.items()):
        bev = by_source.get("BEVCalib-natural")
        i2p = by_source.get("I2PNet-natural")
        if not bev or not i2p:
            continue
        bev_label = normalize_label(bev.get("audit_label"))
        i2p_label = normalize_label(i2p.get("audit_label"))
        category = candidate_category(bev_label, i2p_label)
        oracle_source = ""
        oracle_candidate_id = ""
        if bev_label == "beneficial":
            oracle_source = "BEVCalib-natural"
            oracle_candidate_id = str(bev.get("candidate_id") or "")
        elif i2p_label == "beneficial":
            oracle_source = "I2PNet-natural"
            oracle_candidate_id = str(i2p.get("candidate_id") or "")

        row = {
            "sample_token": sample_token,
            "category": category,
            "bevcalib_candidate_id": bev.get("candidate_id", ""),
            "bevcalib_label": bev_label,
            "i2pnet_candidate_id": i2p.get("candidate_id", ""),
            "i2pnet_label": i2p_label,
            "oracle_selected_source_for_audit_only": oracle_source,
            "oracle_selected_candidate_id_for_audit_only": oracle_candidate_id,
            "labels_used_for_policy_execution": "false",
            "policy_action": "audit_only_no_accept_change",
        }
        rows.append(row)

        if category in {
            "both_beneficial",
            "bev_beneficial_i2p_unsafe",
            "i2p_beneficial_bev_unsafe",
            "unsafe_disagreement_harmful_vs_no_risk_change",
            "unsafe_disagreement_no_risk_change_vs_harmful",
            "both_harmful",
        }:
            for item in (bev, i2p):
                cid = str(item.get("candidate_id") or "")
                add_tag(tags, cid, f"stage23a_source:{category}")
                add_meta(meta, cid, {"source_disagreement_category": category})
    return rows


def build_nearest_boundary_tables(
    tags: dict[str, set[str]],
    meta: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pairs: list[dict[str, Any]] = []
    triplets: list[dict[str, Any]] = []
    for idx, row in enumerate(read_csv(STAGE10_23_NEAREST), start=1):
        missed_id = str(row.get("candidate_id") or "")
        accepted_id = str(row.get("nearest_accepted_beneficial_id") or "")
        harmful_id = str(row.get("nearest_deferred_harmful_id") or "")
        norisk_id = str(row.get("nearest_deferred_no_risk_id") or "")
        nonbeneficial_id = str(row.get("nearest_nonbeneficial_id") or "")
        nonbeneficial_label = normalize_label(row.get("nearest_nonbeneficial_label"))
        sample_token = str(row.get("sample_token") or "")

        add_tag(tags, missed_id, "stage10_23_missed_beneficial_boundary")
        add_tag(tags, accepted_id, "stage10_23_nearest_accepted_anchor")
        add_tag(tags, harmful_id, "stage10_23_nearest_harmful_boundary")
        add_tag(tags, norisk_id, "stage10_23_nearest_norisk_boundary")
        add_meta(
            meta,
            missed_id,
            {
                "stage10_23_distance_to_accept": to_float(row.get("distance_to_nearest_accepted_beneficial")),
                "stage10_23_distance_to_nonbeneficial": to_float(row.get("distance_to_nearest_nonbeneficial")),
            },
        )

        pair_specs = [
            (
                "missed_beneficial_vs_nearest_harmful",
                missed_id,
                harmful_id,
                "harmful",
                row.get("distance_to_nearest_deferred_harmful"),
            ),
            (
                "missed_beneficial_vs_nearest_no_risk",
                missed_id,
                norisk_id,
                "no_risk_change",
                row.get("distance_to_nearest_deferred_no_risk"),
            ),
            (
                "accepted_anchor_vs_nearest_harmful_context",
                accepted_id,
                harmful_id,
                "harmful",
                row.get("distance_to_nearest_deferred_harmful"),
            ),
            (
                "accepted_anchor_vs_nearest_no_risk_context",
                accepted_id,
                norisk_id,
                "no_risk_change",
                row.get("distance_to_nearest_deferred_no_risk"),
            ),
        ]
        for pair_type, pos_id, neg_id, neg_label, distance in pair_specs:
            if not pos_id or not neg_id:
                continue
            pairs.append(
                {
                    "pair_id": f"stage23a_pair_{len(pairs) + 1:06d}",
                    "pair_type": pair_type,
                    "sample_token": sample_token,
                    "positive_candidate_id": pos_id,
                    "positive_label": "beneficial",
                    "negative_candidate_id": neg_id,
                    "negative_label": neg_label,
                    "context_candidate_id": missed_id,
                    "feature_space_distance_from_context": to_float(distance),
                    "pair_source": "stage10_23_nearest_neighbor_ambiguity",
                    "labels_used_for_policy_execution": "false",
                    "policy_action": "audit_only_no_accept_change",
                }
            )

        unsafe_id = nonbeneficial_id or harmful_id or norisk_id
        unsafe_label = nonbeneficial_label if nonbeneficial_id else ("harmful" if harmful_id else "no_risk_change")
        if accepted_id and missed_id and unsafe_id:
            triplets.append(
                {
                    "triplet_id": f"stage23a_triplet_{len(triplets) + 1:06d}",
                    "triplet_type": "accepted_anchor_missed_positive_unsafe_neighbor",
                    "sample_token": sample_token,
                    "anchor_beneficial_id": accepted_id,
                    "positive_beneficial_id": missed_id,
                    "unsafe_neighbor_id": unsafe_id,
                    "unsafe_neighbor_label": unsafe_label,
                    "distance_positive_to_anchor": to_float(row.get("distance_to_nearest_accepted_beneficial")),
                    "distance_positive_to_unsafe": to_float(row.get("distance_to_nearest_nonbeneficial")),
                    "accepted_minus_unsafe_distance": to_float(row.get("accepted_minus_nonbeneficial_distance")),
                    "triplet_source": "stage10_23_nearest_neighbor_ambiguity",
                    "labels_used_for_policy_execution": "false",
                    "policy_action": "audit_only_no_accept_change",
                }
            )
    return pairs, triplets


def add_stage21e_tags(tags: dict[str, set[str]], meta: dict[str, dict[str, Any]]) -> None:
    for row in read_csv(STAGE21E_SUBSET):
        cid = str(row.get("candidate_id") or "")
        tag = str(row.get("subset_tag") or "stage21e_subset")
        add_tag(tags, cid, f"stage21e:{tag}")
        add_meta(
            meta,
            cid,
            {
                "stage21e_subset_tag": tag,
                "stage21e_subset_priority": row.get("subset_priority", ""),
                "stage10_23_distance_to_accept": row.get("stage10_23_distance_to_accept", ""),
                "distance_from_missed_beneficial": row.get("distance_from_missed_beneficial", ""),
            },
        )


def add_stage21c_pollution_tags(tags: dict[str, set[str]], meta: dict[str, dict[str, Any]]) -> None:
    for source, path in (("BEVCalib-natural", STAGE21C_FULL_AUDIT), ("I2PNet-natural", STAGE21C_I2PNET_AUDIT)):
        for row in read_csv(path):
            if row.get("stage21c_decision") != "accept":
                continue
            label = normalize_label(row.get("audit_label"))
            if label == "beneficial":
                continue
            cid = str(row.get("candidate_id") or "")
            add_tag(tags, cid, "stage21c_pollution_accept")
            add_meta(
                meta,
                cid,
                {
                    "stage21c_source": source,
                    "stage21c_split": row.get("split", ""),
                    "stage21c_accepted_by_islands": row.get("accepted_by_islands", ""),
                },
            )


def add_source_pairs(source_rows: list[dict[str, Any]], pairs: list[dict[str, Any]]) -> None:
    for row in source_rows:
        category = str(row.get("category") or "")
        bev_label = str(row.get("bevcalib_label") or "")
        i2p_label = str(row.get("i2pnet_label") or "")
        if category == "bev_beneficial_i2p_unsafe":
            pos_id = str(row.get("bevcalib_candidate_id") or "")
            neg_id = str(row.get("i2pnet_candidate_id") or "")
            neg_label = i2p_label
        elif category == "i2p_beneficial_bev_unsafe":
            pos_id = str(row.get("i2pnet_candidate_id") or "")
            neg_id = str(row.get("bevcalib_candidate_id") or "")
            neg_label = bev_label
        else:
            continue
        pairs.append(
            {
                "pair_id": f"stage23a_pair_{len(pairs) + 1:06d}",
                "pair_type": "rank0_source_disagreement_beneficial_vs_unsafe",
                "sample_token": row.get("sample_token", ""),
                "positive_candidate_id": pos_id,
                "positive_label": "beneficial",
                "negative_candidate_id": neg_id,
                "negative_label": neg_label,
                "context_candidate_id": "",
                "feature_space_distance_from_context": "",
                "pair_source": "stage22a_rank0_candidate_bank",
                "labels_used_for_policy_execution": "false",
                "policy_action": "audit_only_no_accept_change",
            }
        )


def build_hard_candidates(
    candidate_bank: dict[str, dict[str, str]],
    tags: dict[str, set[str]],
    meta: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for candidate_id in sorted(tags):
        base = candidate_bank.get(candidate_id, {})
        extra = meta.get(candidate_id, {})
        label = normalize_label(base.get("audit_label") or extra.get("audit_label"))
        execution_features = {key: base.get(key, "") for key in EXECUTION_FEATURE_FIELDS}
        rows.append(
            {
                "candidate_id": candidate_id,
                "sample_token": base.get("sample_token", extra.get("sample_token", "")),
                "source": base.get("source", extra.get("source", "")),
                "protocol": base.get("protocol", ""),
                "rank": base.get("rank", ""),
                "audit_label_for_training_only": label,
                "label_available_for_oracle": base.get("label_available_for_oracle", ""),
                "policy_action_for_audit_only": base.get("policy_action_for_audit_only", ""),
                "policy_bucket_for_audit_only": base.get("policy_bucket_for_audit_only", ""),
                "pose_delta_rot_deg": base.get("pose_delta_rot_deg", ""),
                "pose_delta_trans_m": base.get("pose_delta_trans_m", ""),
                "dense_token_available": base.get("dense_token_available", ""),
                "semantic_cache_available": base.get("semantic_cache_available", ""),
                "hard_role_tags": ";".join(sorted(tags[candidate_id])),
                "stage21e_subset_tag": extra.get("stage21e_subset_tag", ""),
                "source_disagreement_category": extra.get("source_disagreement_category", ""),
                "stage10_23_distance_to_accept": extra.get("stage10_23_distance_to_accept", ""),
                "stage10_23_distance_to_nonbeneficial": extra.get("stage10_23_distance_to_nonbeneficial", ""),
                "distance_from_missed_beneficial": extra.get("distance_from_missed_beneficial", ""),
                "stage21c_split": extra.get("stage21c_split", ""),
                "execution_feature_json": execution_features,
                "labels_used_for_policy_execution": "false",
                "policy_action": "audit_only_no_accept_change",
            }
        )
    return rows


def composition_rows(
    hard_rows: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    triplets: list[dict[str, Any]],
    source_rows: list[dict[str, Any]],
    evidence_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def add_group(group_type: str, group_name: str, labels: list[str]) -> None:
        counts = Counter(normalize_label(label) for label in labels)
        total = sum(counts.values())
        out.append(
            {
                "group_type": group_type,
                "group_name": group_name,
                "rows": total,
                "beneficial": counts.get("beneficial", 0),
                "harmful": counts.get("harmful", 0),
                "no_risk_change": counts.get("no_risk_change", 0),
                "label_missing": counts.get("label_missing", 0),
                "policy_action": "audit_only_no_accept_change",
            }
        )

    add_group("hard_candidates", "all", [str(row.get("audit_label_for_training_only")) for row in hard_rows])
    by_tag: dict[str, list[str]] = defaultdict(list)
    for row in hard_rows:
        label = str(row.get("audit_label_for_training_only"))
        for tag in str(row.get("hard_role_tags") or "").split(";"):
            if tag:
                by_tag[tag].append(label)
    for tag, labels in sorted(by_tag.items()):
        add_group("hard_candidate_tag", tag, labels)

    pair_counts = Counter(str(row.get("pair_type") or "") for row in pairs)
    for name, count in sorted(pair_counts.items()):
        out.append(
            {
                "group_type": "pair_type",
                "group_name": name,
                "rows": count,
                "beneficial": "",
                "harmful": "",
                "no_risk_change": "",
                "label_missing": "",
                "policy_action": "audit_only_no_accept_change",
            }
        )
    triplet_counts = Counter(str(row.get("triplet_type") or "") for row in triplets)
    for name, count in sorted(triplet_counts.items()):
        out.append(
            {
                "group_type": "triplet_type",
                "group_name": name,
                "rows": count,
                "beneficial": "",
                "harmful": "",
                "no_risk_change": "",
                "label_missing": "",
                "policy_action": "audit_only_no_accept_change",
            }
        )

    source_counts = Counter(str(row.get("category") or "") for row in source_rows)
    for name, count in sorted(source_counts.items()):
        out.append(
            {
                "group_type": "source_disagreement_category",
                "group_name": name,
                "rows": count,
                "beneficial": "",
                "harmful": "",
                "no_risk_change": "",
                "label_missing": "",
                "policy_action": "audit_only_no_accept_change",
            }
        )

    for row in evidence_rows:
        out.append(
            {
                "group_type": "evidence_missing",
                "group_name": (
                    f"{row['source']}|rank={row['rank']}|dense={row['dense_token_status']}|"
                    f"semantic={row['semantic_cache_status']}|label={row['audit_label']}"
                ),
                "rows": row["rows"],
                "beneficial": row["rows"] if row["audit_label"] == "beneficial" else 0,
                "harmful": row["rows"] if row["audit_label"] == "harmful" else 0,
                "no_risk_change": row["rows"] if row["audit_label"] == "no_risk_change" else 0,
                "label_missing": row["rows"] if row["audit_label"] == "label_missing" else 0,
                "policy_action": "audit_only_no_accept_change",
            }
        )
    return out


def forbidden_execution_keys() -> list[str]:
    try:
        from calibguard.leakage import find_forbidden_prewriteback_keys
    except Exception:  # noqa: BLE001 - this keeps the audit runnable if imported standalone.
        return []
    return find_forbidden_prewriteback_keys({key: "" for key in EXECUTION_FEATURE_FIELDS})


def write_audit_md(report: dict[str, Any]) -> None:
    summary = report["dataset_summary"]
    lines = [
        "# Stage23-A Hard-Boundary Dataset Audit",
        "",
        "This is a dataset materialization step, not an executable policy.",
        "",
        f"- Hard candidate rows: {summary['hard_candidate_rows']}",
        f"- Hard pairs: {summary['hard_pair_rows']}",
        f"- Triplets: {summary['triplet_rows']}",
        f"- Rank0 source rows: {summary['source_disagreement_rows']}",
        f"- Stage10 main anchor unchanged: {report['checks']['stage10_main_table_unchanged']}",
        f"- Labels used for policy execution: {report['checks']['labels_used_for_policy_execution']}",
        "",
        "Boundary: labels are present only as training/audit targets for later Stage23 work.",
        "No candidate is promoted, no threshold is selected, and no downstream run is triggered.",
        "",
    ]
    AUDIT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    failures: list[str] = []
    for path in (
        STAGE10_19_REPORT,
        STAGE10_23_REPORT,
        STAGE10_23_NEAREST,
        STAGE21C_REPORT,
        STAGE21C_FULL_AUDIT,
        STAGE21C_I2PNET_AUDIT,
        STAGE21E_REPORT,
        STAGE21E_SUBSET,
        STAGE22A_REPORT,
        STAGE22A_CANDIDATES,
        STAGE22B_REPORT,
    ):
        if not path.exists() or path.stat().st_size == 0:
            failures.append(f"missing input: {rel(path)}")

    stage10 = read_json(STAGE10_19_REPORT)
    stage21e = read_json(STAGE21E_REPORT)
    stage22a = read_json(STAGE22A_REPORT)
    stage22b = read_json(STAGE22B_REPORT)
    if stage10.get("accepted_label_counts") != {"accepted": 332, "beneficial": 332, "harmful": 0, "no_risk": 0}:
        failures.append("Stage10.19 main anchor is not the expected 332/0/0 lock")
    if stage21e.get("result_level") != "NegativeOrMixedDiagnosticSignal":
        failures.append("Stage21-E is not the expected mixed/negative diagnostic source")
    if stage22a.get("ready") is not True or int(stage22a.get("candidate_bank_rows", 0) or 0) != 136596:
        failures.append("Stage22-A candidate bank contract is not ready")
    primary_oracle = stage22b.get("primary_rank0_bank_oracle") or {}
    if (
        to_int(primary_oracle.get("beneficial")) != 4586
        or to_int(primary_oracle.get("harmful")) != 0
        or to_int(primary_oracle.get("no_risk_change")) != 0
    ):
        failures.append("Stage22-B rank0 oracle headroom is not the expected 4,586/0/0")

    candidate_bank, rank0_by_sample, evidence_rows = load_candidate_bank()
    tags: dict[str, set[str]] = defaultdict(set)
    meta: dict[str, dict[str, Any]] = defaultdict(dict)

    add_stage21e_tags(tags, meta)
    add_stage21c_pollution_tags(tags, meta)
    pairs, triplets = build_nearest_boundary_tables(tags, meta)
    source_rows = build_source_disagreement(rank0_by_sample, tags, meta)
    add_source_pairs(source_rows, pairs)
    hard_rows = build_hard_candidates(candidate_bank, tags, meta)
    comp_rows = composition_rows(hard_rows, pairs, triplets, source_rows, evidence_rows)

    source_counts = Counter(str(row.get("category") or "") for row in source_rows)
    hard_label_counts = Counter(str(row.get("audit_label_for_training_only") or "") for row in hard_rows)
    pair_counts = Counter(str(row.get("pair_type") or "") for row in pairs)

    exec_leakage = forbidden_execution_keys()
    if exec_leakage:
        failures.append(f"execution feature list contains forbidden keys: {exec_leakage}")

    write_csv(HARD_CANDIDATES, hard_rows)
    write_csv(HARD_PAIRS, pairs)
    write_csv(TRIPLETS, triplets)
    write_csv(SOURCE_DISAGREEMENT, source_rows)
    write_csv(EVIDENCE_MISSING, evidence_rows)
    write_csv(COMPOSITION, comp_rows)

    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "ready": not failures,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_level": "DatasetReadyNoPolicy" if not failures else "Blocked",
        "dataset_summary": {
            "hard_candidate_rows": len(hard_rows),
            "hard_candidate_label_counts": dict(sorted(hard_label_counts.items())),
            "hard_pair_rows": len(pairs),
            "hard_pair_type_counts": dict(sorted(pair_counts.items())),
            "triplet_rows": len(triplets),
            "source_disagreement_rows": len(source_rows),
            "source_disagreement_category_counts": dict(sorted(source_counts.items())),
            "evidence_missing_groups": len(evidence_rows),
        },
        "stage22_headroom_context": {
            "rank0_bank_oracle_beneficial": to_int(primary_oracle.get("beneficial")),
            "rank0_bank_oracle_harmful": to_int(primary_oracle.get("harmful")),
            "rank0_bank_oracle_no_risk_change": to_int(primary_oracle.get("no_risk_change")),
            "topm_label_missing_rows": to_int(stage22b.get("topm_label_missing_rows")),
            "oracle_used_for_policy_execution": bool(stage22b.get("oracle_used_for_policy_execution")),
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
            "oracle_used_for_policy_execution": False,
            "execution_feature_fields": list(EXECUTION_FEATURE_FIELDS),
            "forbidden_execution_feature_keys": exec_leakage,
        },
        "claim_boundary": {
            "stage23a_is_dataset_materialization": True,
            "stage23a_is_not_executable_policy": True,
            "stage23a_accept_merged_into_stage10_main_table": False,
            "labels_are_training_and_audit_targets_only": True,
            "stage10_frozen_rule_remains_main_anchor": True,
            "stage22_oracle_remains_upper_bound": True,
            "moat_ranker_not_trained_yet": True,
        },
        "inputs": {
            "stage10_19_report": rel(STAGE10_19_REPORT),
            "stage10_23_nearest_neighbor_ambiguity": rel(STAGE10_23_NEAREST),
            "stage21c_full_audit": rel(STAGE21C_FULL_AUDIT),
            "stage21c_i2pnet_audit": rel(STAGE21C_I2PNET_AUDIT),
            "stage21e_subset": rel(STAGE21E_SUBSET),
            "stage22a_candidate_bank": rel(STAGE22A_CANDIDATES),
            "stage22b_report": rel(STAGE22B_REPORT),
        },
        "input_hashes": {
            "stage10_23_nearest_neighbor_ambiguity": sha256_file(STAGE10_23_NEAREST),
            "stage21e_subset": sha256_file(STAGE21E_SUBSET),
            "stage22a_candidate_bank": sha256_file(STAGE22A_CANDIDATES),
            "stage22b_report": sha256_file(STAGE22B_REPORT),
        },
        "outputs": {
            "hard_candidates": rel(HARD_CANDIDATES),
            "hard_pairs": rel(HARD_PAIRS),
            "triplets": rel(TRIPLETS),
            "source_disagreement": rel(SOURCE_DISAGREEMENT),
            "evidence_missing": rel(EVIDENCE_MISSING),
            "composition": rel(COMPOSITION),
            "report": rel(REPORT),
            "audit_md": rel(AUDIT_MD),
        },
        "failures": failures,
    }
    write_json(REPORT, report)
    write_audit_md(report)
    print(json.dumps({"ready": report["ready"], **report["dataset_summary"]}, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
