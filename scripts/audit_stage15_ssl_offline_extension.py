#!/usr/bin/env python3
"""Offline label-based audit for Stage 14 SSL embeddings.

This script may read labels and the frozen policy table for evaluation, but it
never writes a new policy table or changes CalibGuard-Rule.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.neighbors import NearestNeighbors


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

STAGE14_AUDIT = OUTPUTS / "stage14_ssl_representation_audit.json"
EMBEDDINGS = OUTPUTS / "stage14_ssl_candidate_embeddings.npz"
EMBEDDING_INDEX = OUTPUTS / "stage14_ssl_candidate_embedding_index.csv"
FULL_POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
DEFER_TAXONOMY = OUTPUTS / "stage10_13_full_defer_taxonomy_table.csv"
RECOVERY_CANDIDATES = OUTPUTS / "stage10_13_low_risk_recovery_candidates.csv"

REPORT = OUTPUTS / "stage15_ssl_baseline_preserving_extension_report.json"
RETRIEVAL_TABLE = OUTPUTS / "stage15_ssl_retrieval_audit.csv"
TOPK_TABLE = OUTPUTS / "stage15_ssl_topk_extension_audit.csv"

LABELS = ("beneficial", "harmful", "no_risk_change")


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


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = fieldnames or (list(rows[0]) if rows else [])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        if names:
            writer.writeheader()
        writer.writerows(rows)


def parse_rwise(value: Any) -> dict[str, str]:
    if isinstance(value, dict):
        raw = value
    elif isinstance(value, str) and value.strip():
        try:
            raw = json.loads(value)
        except json.JSONDecodeError:
            raw = {}
    else:
        raw = {}
    return {key: str(raw.get(key) or "missing") for key in ("R1", "R2", "R3", "R4", "R5")}


def is_secondary_risk_no_risk(row: dict[str, Any]) -> bool:
    if str(row.get("R0_label_for_audit") or "") != "no_risk_change":
        return False
    rwise = parse_rwise(row.get("R1_R5_labels_for_audit"))
    return any(value == "harmful" for value in rwise.values())


def load_policy_rows() -> dict[str, dict[str, Any]]:
    payload = read_json(FULL_POLICY_TABLE)
    rows = payload.get("rows") if isinstance(payload.get("rows"), list) else []
    return {str(row.get("candidate_id") or ""): row for row in rows if row.get("candidate_id")}


def missing_reasons(row: dict[str, Any]) -> list[str]:
    reasons = row.get("stage10_12_missing_evidence_reasons")
    if isinstance(reasons, list):
        return [str(reason) for reason in reasons if str(reason)]
    if isinstance(reasons, str) and reasons.strip():
        return [part for part in reasons.split("|") if part]
    return []


def load_embeddings() -> tuple[np.ndarray, list[dict[str, str]]]:
    with np.load(EMBEDDINGS, allow_pickle=False) as data:
        emb = data["embeddings"].astype(np.float32)
    return emb, read_csv(EMBEDDING_INDEX)


def normalize(emb: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(emb, axis=1, keepdims=True)
    denom[denom == 0] = 1.0
    return emb / denom


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(row.get("R0_label_for_audit") or "missing") for row in rows)
    return {label: int(counts.get(label, 0)) for label in LABELS}


def nearest_summary(
    emb_norm: np.ndarray,
    labels: list[str],
    query_indices: list[int],
    max_query: int,
    k: int,
) -> dict[str, Any]:
    if not query_indices or emb_norm.shape[0] < 2:
        return {"query_rows": 0, "neighbor_rows": 0, "neighbor_label_counts": {}}
    selected = query_indices[:max_query]
    n_neighbors = min(k + 1, emb_norm.shape[0])
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
    nn.fit(emb_norm)
    _, indices = nn.kneighbors(emb_norm[selected])
    neighbor_labels: list[str] = []
    for row_indices, query_idx in zip(indices, selected):
        added_for_query = 0
        for idx in row_indices:
            if int(idx) == int(query_idx):
                continue
            neighbor_labels.append(labels[int(idx)])
            added_for_query += 1
            if added_for_query >= k:
                break
    counts = Counter(neighbor_labels)
    return {
        "query_rows": len(selected),
        "neighbor_rows": len(neighbor_labels),
        "neighbor_label_counts": {label: int(counts.get(label, 0)) for label in LABELS},
    }


def extension_allowed(row: dict[str, Any]) -> bool:
    bucket = str(row.get("stage10_9_policy_bucket") or "")
    if bucket == "R0_safe_accept":
        return False
    if bucket in {"risk_conflict_defer", "secondary_risk_defer"}:
        return False
    if missing_reasons(row):
        return False
    reason_text = str(row.get("stage10_9_policy_reason") or "")
    if reason_text.startswith("missing_evidence_defer"):
        return False
    return True


def coverage_audit(
    policy_rows: list[dict[str, Any]],
    embedded_ids: set[str],
    recovery_ids: set[str],
) -> dict[str, Any]:
    taxonomy_by_id = {
        row["candidate_id"]: row
        for row in read_csv(DEFER_TAXONOMY)
        if row.get("candidate_id")
    }

    def group_summary(predicate) -> dict[str, int | float]:
        total = 0
        embedded = 0
        for row in policy_rows:
            if not predicate(row):
                continue
            total += 1
            if str(row.get("candidate_id") or "") in embedded_ids:
                embedded += 1
        rate = round(embedded / total, 6) if total else 0.0
        return {"total": total, "embedded": embedded, "excluded": total - embedded, "embedded_rate": rate}

    def taxonomy_bucket(row: dict[str, Any]) -> str:
        candidate_id = str(row.get("candidate_id") or "")
        return str((taxonomy_by_id.get(candidate_id) or {}).get("taxonomy_bucket") or "")

    groups = {
        "all_candidates": group_summary(lambda row: True),
        "rule_accept": group_summary(
            lambda row: str(row.get("stage10_9_policy_bucket") or "") == "R0_safe_accept"
        ),
        "rule_defer": group_summary(
            lambda row: str(row.get("stage10_9_policy_bucket") or "") != "R0_safe_accept"
        ),
        "recovery_pool": group_summary(
            lambda row: str(row.get("candidate_id") or "") in recovery_ids
        ),
        "missing_evidence_defer": group_summary(lambda row: bool(missing_reasons(row))),
        "temporal_incomplete": group_summary(
            lambda row: "temporal_incomplete" in set(missing_reasons(row))
        ),
        "dense_missing_or_unusable": group_summary(
            lambda row: "dense_missing_or_unusable" in set(missing_reasons(row))
        ),
        "hard_risk_conflict_defer": group_summary(
            lambda row: taxonomy_bucket(row) == "hard_risk_conflict_defer"
        ),
        "secondary_risk_defer": group_summary(
            lambda row: taxonomy_bucket(row) == "secondary_risk_defer"
        ),
        "low_confidence_or_observability_defer": group_summary(
            lambda row: taxonomy_bucket(row) == "low_confidence_or_observability_defer"
        ),
    }
    return {
        "policy_rows": len(policy_rows),
        "embedded_policy_rows": len(embedded_ids),
        "coverage_groups": groups,
        "coverage_boundary": (
            "Full SSL still requires temporal, multicam, and dense-token evidence. "
            "Rows without those inputs are excluded from representation training and remain defer-only."
        ),
    }


def topk_audit(ranked_rows: list[dict[str, Any]], ks: list[int]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    first_harmful_rank: int | None = None
    max_zero_harm_zero_no_risk = 0
    max_zero_harm_no_risk_le5 = 0
    running = Counter()
    k_set = set(ks)
    k_counts: dict[int, dict[str, int]] = {}
    for rank, row in enumerate(ranked_rows, start=1):
        label = str(row.get("R0_label_for_audit") or "missing")
        running[label] += 1
        if label == "harmful" and first_harmful_rank is None:
            first_harmful_rank = rank
        counts = {label_name: int(running.get(label_name, 0)) for label_name in LABELS}
        if counts["harmful"] == 0 and counts["no_risk_change"] == 0:
            max_zero_harm_zero_no_risk = counts["beneficial"]
        if counts["harmful"] == 0 and counts["no_risk_change"] <= 5:
            max_zero_harm_no_risk_le5 = max(max_zero_harm_no_risk_le5, counts["beneficial"])
        if rank in k_set:
            k_counts[rank] = counts.copy()
    for k in ks:
        prefix_len = min(k, len(ranked_rows))
        counts = k_counts.get(prefix_len)
        if counts is None:
            counts = label_counts(ranked_rows[:prefix_len])
        rows.append(
            {
                "k": k,
                "rows": prefix_len,
                **counts,
                "zero_harmful": counts["harmful"] == 0,
                "no_risk_le5": counts["no_risk_change"] <= 5,
            }
        )
    summary = {
        "candidate_rows_ranked": len(ranked_rows),
        "first_harmful_rank": first_harmful_rank,
        "max_zero_harm_zero_no_risk_beneficial": max_zero_harm_zero_no_risk,
        "max_zero_harm_no_risk_le5_beneficial": max_zero_harm_no_risk_le5,
    }
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-query-per-group", type=int, default=200)
    parser.add_argument("--neighbor-k", type=int, default=10)
    args = parser.parse_args()

    failures: list[str] = []
    stage14 = read_json(STAGE14_AUDIT)
    if not bool(stage14.get("ready")):
        failures.append("Stage 14 representation audit is not ready")
    for path in (EMBEDDINGS, EMBEDDING_INDEX, FULL_POLICY_TABLE):
        if not path.exists():
            failures.append(f"missing input: {rel(path)}")

    retrieval_rows: list[dict[str, Any]] = []
    topk_rows: list[dict[str, Any]] = []
    topk_summary: dict[str, Any] = {}
    retrieval_summary: dict[str, Any] = {}
    label_coverage: dict[str, Any] = {}
    embedding_coverage: dict[str, Any] = {}
    verdict = "blocked"

    if not failures:
        emb, index_rows = load_embeddings()
        emb_norm = normalize(emb)
        policy_by_id = load_policy_rows()
        policy_rows = list(policy_by_id.values())
        recovery_ids = {
            row["candidate_id"]
            for row in read_csv(RECOVERY_CANDIDATES)
            if "combined_recovery_pool" in str(row.get("recovery_pools") or "")
        }
        annotated: list[dict[str, Any]] = []
        missing_labels = 0
        for idx, index_row in enumerate(index_rows):
            policy = policy_by_id.get(index_row["candidate_id"])
            if not policy:
                missing_labels += 1
                continue
            annotated.append({"embedding_idx": idx, **index_row, **policy})
        labels = [str(row.get("R0_label_for_audit") or "missing") for row in annotated]
        embedded_indices = [int(row["embedding_idx"]) for row in annotated]
        if len(annotated) != emb.shape[0]:
            emb_norm_eval = emb_norm[embedded_indices]
        else:
            emb_norm_eval = emb_norm

        label_coverage = {
            "embedding_rows": int(emb.shape[0]),
            "rows_with_policy_labels": len(annotated),
            "missing_policy_labels": missing_labels,
            "embedded_label_counts": label_counts(annotated),
        }
        embedding_coverage = coverage_audit(
            policy_rows,
            {str(row.get("candidate_id") or "") for row in annotated},
            recovery_ids,
        )
        if len(annotated) == 0:
            failures.append("no embedded rows could be matched to the frozen policy table")
        else:
            group_indices = {
                "rule_accept": [
                    i
                    for i, row in enumerate(annotated)
                    if str(row.get("stage10_9_policy_bucket") or "") == "R0_safe_accept"
                ],
                "harmful": [
                    i for i, row in enumerate(annotated) if row.get("R0_label_for_audit") == "harmful"
                ],
                "secondary_risk_no_risk": [
                    i for i, row in enumerate(annotated) if is_secondary_risk_no_risk(row)
                ],
                "recovery_pool": [
                    i for i, row in enumerate(annotated) if row.get("candidate_id") in recovery_ids
                ],
            }
            for group_name, indices in group_indices.items():
                summary = nearest_summary(
                    emb_norm_eval,
                    labels,
                    indices,
                    args.max_query_per_group,
                    args.neighbor_k,
                )
                retrieval_rows.append({"group": group_name, **summary})
                retrieval_summary[group_name] = summary

            accept_indices = group_indices["rule_accept"]
            extension_pool = [
                (idx, row) for idx, row in enumerate(annotated) if extension_allowed(row)
            ]
            if accept_indices and extension_pool:
                accept_centroid = emb_norm_eval[accept_indices].mean(axis=0, keepdims=True)
                accept_centroid = normalize(accept_centroid)
                scored: list[dict[str, Any]] = []
                for local_idx, row in extension_pool:
                    score = float((emb_norm_eval[local_idx : local_idx + 1] @ accept_centroid.T).item())
                    scored.append({**row, "ssl_rule_accept_similarity": round(score, 8)})
                ranked = sorted(scored, key=lambda row: row["ssl_rule_accept_similarity"], reverse=True)
                topk_rows, topk_summary = topk_audit(ranked, [5, 10, 20, 50, 100])
                zero_zero = topk_summary.get("max_zero_harm_zero_no_risk_beneficial", 0)
                zero_le5 = topk_summary.get("max_zero_harm_no_risk_le5_beneficial", 0)
                if zero_zero >= 20:
                    verdict = "learning_improves_safe_coverage_candidate"
                elif zero_zero >= 5:
                    verdict = "conservative_extension_candidate"
                elif zero_le5 > 0:
                    verdict = "quality_audit_only_candidate"
                else:
                    verdict = "no_clean_extension_from_current_ssl_embedding"
            else:
                topk_summary = {
                    "candidate_rows_ranked": len(extension_pool),
                    "first_harmful_rank": None,
                    "max_zero_harm_zero_no_risk_beneficial": 0,
                    "max_zero_harm_no_risk_le5_beneficial": 0,
                    "reason": "missing embedded rule accept rows or extension candidates",
                }
                verdict = "blocked_due_smoke_scope_or_missing_accept_anchor"

    write_csv(RETRIEVAL_TABLE, retrieval_rows)
    write_csv(TOPK_TABLE, topk_rows)

    report = {
        "schema_version": "calibguard.stage15_ssl_offline_extension_audit.v1",
        "stage": "stage15_ssl_baseline_preserving_extension_audit",
        "ready": not failures,
        "inputs": {
            "stage14_audit": rel(STAGE14_AUDIT),
            "embeddings": rel(EMBEDDINGS),
            "embedding_index": rel(EMBEDDING_INDEX),
            "frozen_policy_table": rel(FULL_POLICY_TABLE),
            "recovery_candidates": rel(RECOVERY_CANDIDATES),
        },
        "outputs": {
            "retrieval_table": rel(RETRIEVAL_TABLE),
            "topk_table": rel(TOPK_TABLE),
        },
        "label_coverage": label_coverage,
        "embedding_coverage": embedding_coverage,
        "retrieval_audit": retrieval_summary,
        "zero_harmful_topk_audit": topk_summary,
        "extension_verdict": verdict,
        "claim_boundary": {
            "labels_used_only_for_offline_audit": True,
            "policy_action_used_only_for_offline_audit": True,
            "baseline_preserving_only": True,
            "original_332_accept_removed": False,
            "risk_conflict_relaxed": False,
            "secondary_risk_relaxed": False,
            "missing_evidence_relaxed": False,
            "new_accepts_merged_to_main_table": False,
            "calibguard_rule_changed": False,
        },
        "research_judgment": (
            "Stage 15 audits whether the SSL embedding can extend CalibGuard-Rule. "
            "No accept row is merged unless a later full audit passes the zero-contamination bar."
        ),
        "status_note": (
            "freeze_stage15_1_full_ssl_audit_result_or_keep_ssl_as_representation_boundary"
        ),
        "failures": failures,
    }
    write_json(REPORT, report)


if __name__ == "__main__":
    main()
