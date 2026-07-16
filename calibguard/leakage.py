"""Leakage checks for pre-writeback evidence code."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


FORBIDDEN_EFFECT_KEYS = {
    "effect_label",
    "semantic_effect_label",
    "semantic_label",
    "metric_label",
    "old_metric_label",
    "label_counts",
    "semantic_label_counts",
    "old_metric_to_semantic_counts",
}

FORBIDDEN_DETECTION_KEYS = {
    "detection_score",
    "detection_confidence",
    "nms_score",
    "bevfusion_feature",
    "fusion_feature",
    "view_transformer_feature",
    "detector_head_output",
}

FORBIDDEN_GT_FEATURE_KEYS = {
    "gt_object_count",
    "gt_density",
    "gt_occlusion",
    "gt_boxes",
    "gt_names",
}

FORBIDDEN_EVALUATION_KEYS = {
    "candidate_metric",
    "current_metric",
    "effect_label_protocol",
    "effect_metrics_by_match_distance_m",
    "label_rule",
    "metric_delta",
    "metric_route",
    "primary_effect_label_counts",
    "risk_consensus_label",
    "risk_optimal_labels",
    "stage5_primary_effect_label",
    "stage5_primary_optimal_action",
    "stage5_primary_risk",
}

FORBIDDEN_UPSTREAM_SCORE_KEYS = {
    "upstream_confidence",
    "upstream_score",
    "upstream_score_bin",
}

# These neutral-looking fields are known to read offline effect labels in
# their historical definitions. They are audit metadata, never legal
# pre-writeback evidence.
FORBIDDEN_LABEL_DERIVED_KEYS = {
    "coverage_category",
    "coverage_category_for_audit_only",
    "stage10_9_policy_bucket",
}

FORBIDDEN_PREWRITEBACK_KEYS = (
    FORBIDDEN_EFFECT_KEYS
    | FORBIDDEN_DETECTION_KEYS
    | FORBIDDEN_GT_FEATURE_KEYS
    | FORBIDDEN_EVALUATION_KEYS
    | FORBIDDEN_UPSTREAM_SCORE_KEYS
    | FORBIDDEN_LABEL_DERIVED_KEYS
)


def _walk_keys(payload: Any, prefix: str = "") -> list[str]:
    keys: list[str] = []
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            key_str = str(key)
            path = f"{prefix}.{key_str}" if prefix else key_str
            keys.append(path)
            keys.extend(_walk_keys(value, path))
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes, bytearray)):
        for index, value in enumerate(payload):
            keys.extend(_walk_keys(value, f"{prefix}[{index}]"))
    return keys


def find_forbidden_prewriteback_keys(payload: Any) -> list[str]:
    matches: list[str] = []
    for path in _walk_keys(payload):
        key = path.split(".")[-1]
        key = key.split("[")[0]
        if key in FORBIDDEN_PREWRITEBACK_KEYS:
            matches.append(path)
        elif key.endswith("_label"):
            matches.append(path)
    return sorted(set(matches))


def assert_no_prewriteback_leakage(payload: Any, *, context: str) -> None:
    matches = find_forbidden_prewriteback_keys(payload)
    if matches:
        joined = ", ".join(matches[:12])
        extra = "" if len(matches) <= 12 else f", ... +{len(matches) - 12} more"
        raise ValueError(f"{context} contains forbidden pre-writeback fields: {joined}{extra}")
