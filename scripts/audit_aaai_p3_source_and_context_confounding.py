#!/usr/bin/env python3
"""Audit source shortcuts and paired-candidate context in the clean P3 pool."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "outputs/stage23b_prewriteback_evidence_table.csv"
STRATA = ROOT / "outputs/aaai_p3_stratified_metrics.csv"
OUTPUT = ROOT / "outputs/aaai_p3_source_and_context_confounding_audit.json"

LEARNED_MODELS = (
    "logistic",
    "linear_margin",
    "gradient_boosted",
    "small_mlp",
)
PAIRED_CONTEXT_FEATURES = (
    "counterpart_source_available",
    "counterpart_rank0_pose_delta_rot_deg",
    "counterpart_rank0_pose_delta_trans_m",
    "rank0_pose_delta_rot_absdiff",
    "rank0_pose_delta_trans_absdiff",
    "rank0_both_dense_token_available",
    "rank0_both_semantic_cache_available",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve()))


def quantiles(values: pd.Series) -> dict[str, float]:
    numeric = pd.to_numeric(values, errors="raise")
    return {
        "median": float(numeric.median()),
        "p99": float(numeric.quantile(0.99)),
        "max": float(numeric.max()),
    }


def main() -> None:
    for path in (EVIDENCE, STRATA):
        if not path.exists():
            raise RuntimeError(f"missing audit input: {rel(path)}")

    usecols = [
        "rank",
        "source",
        "protocol",
        "pose_delta_rot_deg",
        "pose_delta_trans_m",
        "audit_label_for_training_only",
        *PAIRED_CONTEXT_FEATURES,
    ]
    frame = pd.read_csv(EVIDENCE, usecols=usecols, low_memory=False)
    frame = frame[frame["rank"].eq(0)].reset_index(drop=True)
    if len(frame) != 68_298:
        raise RuntimeError(f"rank0 scope changed: {len(frame)}")
    labels = frame["audit_label_for_training_only"].astype(str)
    protocol_duplicate_rows = int(frame["source"].eq(frame["protocol"]).sum())
    source_binary = frame["source"].eq("I2PNet-natural").astype(int)
    harm_target = labels.eq("harmful").astype(int)
    risk_source_auc = float(roc_auc_score(harm_target, source_binary))

    utility_mask = labels.isin({"beneficial", "no_risk_change"})
    utility_target = labels.loc[utility_mask].eq("beneficial").astype(int)
    utility_source_auc_i2pnet_high = float(
        roc_auc_score(utility_target, source_binary.loc[utility_mask])
    )

    source_rows: dict[str, Any] = {}
    for source, subset in frame.groupby("source", sort=True):
        counts = subset["audit_label_for_training_only"].value_counts()
        source_rows[str(source)] = {
            "rows": int(len(subset)),
            "label_counts": {
                label: int(counts.get(label, 0))
                for label in ("beneficial", "harmful", "no_risk_change")
            },
            "beneficial_prevalence": float(
                counts.get("beneficial", 0) / len(subset)
            ),
            "harmful_prevalence": float(counts.get("harmful", 0) / len(subset)),
            "pose_delta_rot_deg": quantiles(subset["pose_delta_rot_deg"]),
            "pose_delta_trans_m": quantiles(subset["pose_delta_trans_m"]),
        }

    strata = pd.read_csv(STRATA)
    strata = strata[
        strata["stratum"].eq("source")
        & strata["model"].isin(LEARNED_MODELS)
        & strata["task"].isin({"harmful_vs_safe", "beneficial_vs_no_risk"})
    ]
    pivot = strata.pivot_table(
        index=["level", "model"],
        columns="task",
        values="roc_auc",
        aggfunc="first",
    ).reset_index()
    pivot["risk_minus_utility_auc"] = (
        pivot["harmful_vs_safe"] - pivot["beneficial_vs_no_risk"]
    )
    within_source = []
    for row in pivot.to_dict(orient="records"):
        within_source.append(
            {
                "source": row["level"],
                "model": row["model"],
                "harmful_vs_safe_auc": float(row["harmful_vs_safe"]),
                "beneficial_vs_no_risk_auc": float(
                    row["beneficial_vs_no_risk"]
                ),
                "risk_minus_utility_auc": float(row["risk_minus_utility_auc"]),
            }
        )
    bev_gaps = [
        row["risk_minus_utility_auc"]
        for row in within_source
        if row["source"] == "BEVCalib-natural"
    ]
    i2p_gaps = [
        row["risk_minus_utility_auc"]
        for row in within_source
        if row["source"] == "I2PNet-natural"
    ]

    payload = {
        "schema_version": "calibguard.aaai27.p3_source_context_audit.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ready": True,
        "scope": {
            "rows": len(frame),
            "sources": source_rows,
        },
        "direct_source_shortcut": {
            "source_equals_protocol_rows": protocol_duplicate_rows,
            "source_equals_protocol_fraction": protocol_duplicate_rows / len(frame),
            "harmful_vs_safe_source_only_auc_i2pnet_high": risk_source_auc,
            "beneficial_vs_no_risk_source_only_auc_i2pnet_high": (
                utility_source_auc_i2pnet_high
            ),
            "beneficial_vs_no_risk_source_only_best_orientation_auc": max(
                utility_source_auc_i2pnet_high,
                1 - utility_source_auc_i2pnet_high,
            ),
            "interpretation": (
                "source/protocol alone carries harmful base-rate signal; removing "
                "their names does not remove distribution proxies"
            ),
        },
        "paired_candidate_context": {
            "feature_count": len(PAIRED_CONTEXT_FEATURES),
            "features": list(PAIRED_CONTEXT_FEATURES),
            "all_features_present": all(
                feature in frame.columns for feature in PAIRED_CONTEXT_FEATURES
            ),
            "research_object": (
                "the 43-feature primary model observes a two-generator paired "
                "candidate context, not an arbitrary standalone proposal"
            ),
        },
        "within_source_direction": {
            "rows": within_source,
            "bevcalib_all_four_risk_minus_utility_negative": all(
                gap < 0 for gap in bev_gaps
            ),
            "i2pnet_all_four_risk_minus_utility_positive": all(
                gap > 0 for gap in i2p_gaps
            ),
            "direction_source_invariant": False,
        },
        "decision": {
            "pooled_gap_has_unresolved_source_mixture_confounding": True,
            "source_blind_refit_required": True,
            "cross_source_audit_required": True,
            "single_candidate_feature_audit_required_for_broad_writeback_claim": True,
            "magnitude_matching_or_compatible_subset_recommended": True,
        },
        "boundary": (
            "retrospective diagnostic on the observed two-source rank0 pool; "
            "not proof that any individual feature is causally responsible"
        ),
        "provenance": {
            "input_sha256": {
                rel(EVIDENCE): sha256(EVIDENCE),
                rel(STRATA): sha256(STRATA),
            },
            "output": rel(OUTPUT),
        },
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
