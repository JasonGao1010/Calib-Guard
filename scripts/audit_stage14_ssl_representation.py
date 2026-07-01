#!/usr/bin/env python3
"""Audit Stage 14 SSL embeddings before any label-based offline evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

MANIFEST_REPORT = OUTPUTS / "stage14_ssl_manifest_report.json"
LEAKAGE_AUDIT = OUTPUTS / "stage14_ssl_leakage_audit.json"
TRAINING_REPORT = OUTPUTS / "stage14_ssl_training_report.json"
EMBEDDINGS = OUTPUTS / "stage14_ssl_candidate_embeddings.npz"
EMBEDDING_INDEX = OUTPUTS / "stage14_ssl_candidate_embedding_index.csv"
REPORT = OUTPUTS / "stage14_ssl_representation_audit.json"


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


def read_index(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    failures: list[str] = []
    manifest = read_json(MANIFEST_REPORT)
    leakage = read_json(LEAKAGE_AUDIT)
    training = read_json(TRAINING_REPORT)
    index_rows = read_index(EMBEDDING_INDEX)

    if not bool(manifest.get("ready")):
        failures.append("Stage 14 manifest is not ready")
    if not bool(leakage.get("ready")):
        failures.append("Stage 14 leakage audit is not ready")
    if not bool(training.get("ready")):
        failures.append("Stage 14 training report is not ready")
    if not EMBEDDINGS.exists():
        failures.append(f"missing embeddings: {rel(EMBEDDINGS)}")

    embedding_stats: dict[str, Any] = {}
    if EMBEDDINGS.exists():
        with np.load(EMBEDDINGS, allow_pickle=False) as data:
            emb = data["embeddings"].astype(np.float32)
        finite = bool(np.isfinite(emb).all()) if emb.size else False
        norms = np.linalg.norm(emb, axis=1) if emb.size else np.asarray([])
        dim_var = emb.var(axis=0) if emb.size else np.asarray([])
        noncollapsed_dims = int((dim_var > 1e-8).sum()) if emb.size else 0
        embedding_stats = {
            "rows": int(emb.shape[0]) if emb.ndim == 2 else 0,
            "embedding_dim": int(emb.shape[1]) if emb.ndim == 2 else 0,
            "all_finite": finite,
            "norm_min": round(float(norms.min()), 6) if norms.size else None,
            "norm_median": round(float(np.median(norms)), 6) if norms.size else None,
            "norm_max": round(float(norms.max()), 6) if norms.size else None,
            "mean_dimension_variance": round(float(dim_var.mean()), 8) if dim_var.size else None,
            "noncollapsed_dims": noncollapsed_dims,
        }
        if not finite:
            failures.append("embedding matrix contains non-finite values")
        if emb.ndim != 2 or emb.shape[0] == 0:
            failures.append("embedding matrix is empty or not 2D")
        if emb.ndim == 2 and len(index_rows) != emb.shape[0]:
            failures.append("embedding index row count does not match embedding matrix")
        if emb.ndim == 2 and noncollapsed_dims < max(2, emb.shape[1] // 4):
            failures.append("embedding variance is too low; representation may be collapsed")

    report = {
        "schema_version": "calibguard.stage14_ssl_representation_audit.v1",
        "stage": "stage14_ssl_representation_audit",
        "ready": not failures,
        "inputs": {
            "manifest_report": rel(MANIFEST_REPORT),
            "leakage_audit": rel(LEAKAGE_AUDIT),
            "training_report": rel(TRAINING_REPORT),
            "embeddings": rel(EMBEDDINGS),
            "embedding_index": rel(EMBEDDING_INDEX),
        },
        "embedding_stats": embedding_stats,
        "claim_boundary": {
            "representation_only": True,
            "labels_used_for_this_audit": False,
            "policy_action_used_for_this_audit": False,
            "accept_rows_added": False,
            "calibguard_rule_changed": False,
        },
        "research_judgment": (
            "The SSL encoder produced a finite, auditable candidate embedding. "
            "This audit does not say whether the embedding can safely extend accept."
        ),
        "status_note": "run_stage15_label_based_offline_audit_without_policy_merge",
        "failures": failures,
    }
    write_json(REPORT, report)


if __name__ == "__main__":
    main()
