#!/usr/bin/env python3
"""Fit, apply, and confirm a pre-writeback decision policy."""

from __future__ import annotations

import argparse
import json
import numbers
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import (
    atomic_write_json,
    atomic_write_jsonl,
    file_sha256,
    read_jsonl,
    validate_sha256,
)
from effect import QUALITY_DEFINITION, SUPPORTED_BOX_FRAME
from evidence import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, POINT_FRAME
from geometry import TRANSFORM_SEMANTICS


FORMAT_VERSION = "calib_v2_policy_v1"
ACTIONS = {"keep_current", "write_candidate"}
EFFECT_LABELS = {"beneficial", "harmful", "no_reliable_effect"}
IDENTITY_FIELDS = (
    "sample_token",
    "scene_id",
    "camera",
    "backend",
    "split",
    "split_manifest_sha256",
    "sample_manifest_sha256",
    "lidar_sample_data_token",
    "camera_sample_data_token",
    "point_timestamp_us",
    "image_timestamp_us",
    "transform_semantics",
    "current_transform_sha256",
    "candidate_transform_sha256",
)
TEXT_IDENTITY_FIELDS = tuple(
    field
    for field in IDENTITY_FIELDS
    if field not in {"point_timestamp_us", "image_timestamp_us"}
)
PROTOCOL_FIELDS = {
    "quality_definition",
    "max_distance_m",
    "score_threshold",
    "false_positive_weight",
    "detector_id",
    "detector_config_sha256",
    "detector_checkpoint_sha256",
    "class_map_id",
    "prediction_box_frame",
    "ground_truth_box_frame",
}


def _required_text(row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value.strip()


def _finite_number(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _paths_alias(left: Path, right: Path) -> bool:
    if left.resolve() == right.resolve():
        return True
    try:
        return left.samefile(right)
    except OSError:
        return False


def _assert_distinct_paths(outputs: Iterable[Path], inputs: Iterable[Path]) -> None:
    output_paths = list(outputs)
    input_paths = list(inputs)
    for index, output in enumerate(output_paths):
        if any(_paths_alias(output, other) for other in output_paths[index + 1 :]):
            raise ValueError("output paths must be distinct")
        if any(_paths_alias(output, input_path) for input_path in input_paths):
            raise ValueError("an output path aliases an input path")


def _unique_rows(
    rows: Iterable[dict[str, Any]], *, source: str
) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        candidate_id = _required_text(row, "candidate_id")
        if candidate_id in index:
            raise ValueError(f"duplicate candidate_id in {source}: {candidate_id}")
        index[candidate_id] = row
    if not index:
        raise ValueError(f"{source} is empty")
    return index


def _stable_object(value: Any, *, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    try:
        json.dumps(value, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite JSON") from exc
    return value


def evidence_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    indexed = _unique_rows(rows, source="evidence")
    canonical: list[dict[str, Any]] = []
    scene_splits: dict[str, str] = {}
    feature_configs: set[str] = set()
    split_digests: set[str] = set()
    sample_digests: set[str] = set()
    sample_tokens: set[str] = set()
    for candidate_id, row in indexed.items():
        identity: dict[str, Any] = {
            field: _required_text(row, field) for field in TEXT_IDENTITY_FIELDS
        }
        for field in ("point_timestamp_us", "image_timestamp_us"):
            value = row.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field} must be a positive integer")
            identity[field] = value
        validate_sha256(identity["split_manifest_sha256"], name="split_manifest_sha256")
        split_digests.add(identity["split_manifest_sha256"])
        validate_sha256(
            identity["sample_manifest_sha256"], name="sample_manifest_sha256"
        )
        sample_digests.add(identity["sample_manifest_sha256"])
        validate_sha256(
            identity["current_transform_sha256"],
            name="current_transform_sha256",
        )
        validate_sha256(
            identity["candidate_transform_sha256"],
            name="candidate_transform_sha256",
        )
        if identity["transform_semantics"] != TRANSFORM_SEMANTICS:
            raise ValueError(f"unsupported transform semantics for {candidate_id}")
        split = identity["split"]
        if split not in {"train", "development", "confirmation"}:
            raise ValueError(f"invalid split for {candidate_id}: {split}")
        previous = scene_splits.setdefault(identity["scene_id"], split)
        if previous != split:
            raise ValueError(f"scene {identity['scene_id']} appears in multiple splits")
        if identity["sample_token"] in sample_tokens:
            raise ValueError(
                f"multiple evidence rows use sample {identity['sample_token']}"
            )
        sample_tokens.add(identity["sample_token"])

        features = row.get("features")
        if not isinstance(features, dict) or set(features) != set(FEATURE_NAMES):
            raise ValueError(f"feature schema mismatch for {candidate_id}")
        vector = np.asarray(
            [
                _finite_number(
                    features[name], name=f"feature {name} for {candidate_id}"
                )
                for name in FEATURE_NAMES
            ],
            dtype=np.float64,
        )
        feature_config = _stable_object(
            row.get("feature_config"), name="feature_config"
        )
        expected_config_keys = {
            "schema_version",
            "cell_size_px",
            "point_frame",
            "transform_semantics",
        }
        if set(feature_config) != expected_config_keys:
            raise ValueError(f"unsupported feature configuration for {candidate_id}")
        cell_size = feature_config["cell_size_px"]
        if (
            isinstance(cell_size, bool)
            or not isinstance(cell_size, int)
            or cell_size <= 0
        ):
            raise ValueError(f"invalid feature cell size for {candidate_id}")
        if (
            feature_config["schema_version"] != FEATURE_SCHEMA_VERSION
            or feature_config["point_frame"] != POINT_FRAME
            or feature_config["transform_semantics"] != TRANSFORM_SEMANTICS
        ):
            raise ValueError(f"unsupported feature configuration for {candidate_id}")
        feature_configs.add(json.dumps(feature_config, sort_keys=True))
        baselines = row.get("baselines", {})
        if not isinstance(baselines, dict):
            raise ValueError(f"baselines must be an object for {candidate_id}")
        confidence = baselines.get("backend_confidence")
        if confidence is not None:
            confidence = _finite_number(
                confidence, name=f"backend confidence for {candidate_id}"
            )
        canonical.append(
            {
                "candidate_id": candidate_id,
                **identity,
                "features": vector,
                "feature_config": feature_config,
                "backend_confidence": confidence,
            }
        )
    if len(feature_configs) != 1:
        raise ValueError("evidence rows use different feature configurations")
    if len(split_digests) != 1:
        raise ValueError("evidence rows use different split manifests")
    if len(sample_digests) != 1:
        raise ValueError("evidence rows use different sample manifests")
    return sorted(canonical, key=lambda row: row["candidate_id"])


def _effect_protocol(value: Any) -> dict[str, Any]:
    protocol = _stable_object(value, name="effect_protocol")
    if set(protocol) != PROTOCOL_FIELDS:
        raise ValueError("effect protocol fields differ from the supported schema")
    numeric = np.asarray(
        [
            _finite_number(protocol["max_distance_m"], name="max_distance_m"),
            _finite_number(protocol["score_threshold"], name="score_threshold"),
            _finite_number(
                protocol["false_positive_weight"], name="false_positive_weight"
            ),
        ],
        dtype=np.float64,
    )
    if (
        numeric[0] <= 0.0
        or numeric[1] < 0.0
        or numeric[2] < 0.0
        or protocol["quality_definition"] != QUALITY_DEFINITION
        or protocol["prediction_box_frame"] != SUPPORTED_BOX_FRAME
        or protocol["ground_truth_box_frame"] != SUPPORTED_BOX_FRAME
    ):
        raise ValueError("effect protocol contains unsupported semantics")
    for field in ("detector_id", "class_map_id"):
        if not isinstance(protocol[field], str) or not protocol[field].strip():
            raise ValueError(f"effect protocol {field} must be non-empty")
    validate_sha256(protocol["detector_config_sha256"], name="detector_config_sha256")
    validate_sha256(
        protocol["detector_checkpoint_sha256"],
        name="detector_checkpoint_sha256",
    )
    return protocol


def joined_rows(
    evidence_input: Iterable[dict[str, Any]],
    effect_input: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    evidence = {row["candidate_id"]: row for row in evidence_rows(evidence_input)}
    effects = _unique_rows(effect_input, source="effects")
    if set(evidence) != set(effects):
        raise ValueError("evidence and effect candidate identities differ")

    joined: list[dict[str, Any]] = []
    protocols: set[str] = set()
    margins: set[float] = set()
    for candidate_id in sorted(evidence):
        evidence_row = evidence[candidate_id]
        effect_row = effects[candidate_id]
        for field in IDENTITY_FIELDS:
            if evidence_row[field] != effect_row.get(field):
                raise ValueError(f"{field} mismatch for {candidate_id}")
        if effect_row.get("action") != "write_candidate":
            raise ValueError(f"effect action is invalid for {candidate_id}")
        if (
            effect_row.get("transform_sha256")
            != evidence_row["candidate_transform_sha256"]
        ):
            raise ValueError(f"effect transform identity mismatch for {candidate_id}")

        raw_effect = _finite_number(
            effect_row.get("raw_effect"), name=f"raw effect for {candidate_id}"
        )
        practical = _finite_number(
            effect_row.get("practical_effect"),
            name=f"practical effect for {candidate_id}",
        )
        margin = _finite_number(
            effect_row.get("effect_margin"), name=f"effect margin for {candidate_id}"
        )
        if margin < 0.0:
            raise ValueError(f"invalid effect values for {candidate_id}")
        expected_practical = 0.0 if abs(raw_effect) <= margin else raw_effect
        if not np.isclose(practical, expected_practical, atol=1e-12):
            raise ValueError(
                f"practical effect disagrees with margin for {candidate_id}"
            )
        expected_label = (
            "beneficial"
            if raw_effect > margin
            else "harmful"
            if raw_effect < -margin
            else "no_reliable_effect"
        )
        label = str(effect_row.get("effect_label", ""))
        if label not in EFFECT_LABELS or label != expected_label:
            raise ValueError(f"effect label disagrees with margin for {candidate_id}")
        protocol = _effect_protocol(effect_row.get("effect_protocol"))
        protocols.add(json.dumps(protocol, sort_keys=True))
        margins.add(margin)
        joined.append(
            {
                **evidence_row,
                "raw_effect": raw_effect,
                "practical_effect": practical,
                "effect_label": label,
                "effect_margin": margin,
                "effect_protocol": protocol,
            }
        )
    if len(protocols) != 1:
        raise ValueError("effect rows use different protocols")
    if len(margins) != 1:
        raise ValueError("effect rows use different practical margins")
    return joined


def choose_threshold(
    scores: np.ndarray,
    practical_effects: np.ndarray,
    *,
    harmful_cost: float = 1.0,
) -> dict[str, float]:
    """Choose one complete score block using development effects only."""
    scores = np.asarray(scores, dtype=np.float64)
    effects = np.asarray(practical_effects, dtype=np.float64)
    if scores.shape != effects.shape or scores.ndim != 1 or not len(scores):
        raise ValueError("threshold inputs must be non-empty one-dimensional pairs")
    if not np.isfinite(scores).all() or not np.isfinite(effects).all():
        raise ValueError("threshold inputs contain a non-finite value")
    if not np.isfinite(harmful_cost) or harmful_cost <= 0.0:
        raise ValueError("harmful_cost must be finite and positive")

    weighted = np.where(effects < 0.0, effects * harmful_cost, effects)
    keep_all_threshold = float(np.nextafter(scores.max(), np.inf))
    if not np.isfinite(keep_all_threshold):
        raise ValueError("scores are too large to form a finite threshold")
    best = {"threshold": keep_all_threshold, "objective": 0.0, "write_rate": 0.0}
    for threshold in sorted(set(scores.tolist()), reverse=True):
        write = scores >= threshold
        objective = float(np.mean(weighted * write))
        write_rate = float(np.mean(write))
        if objective > best["objective"] + 1e-12 or (
            abs(objective - best["objective"]) <= 1e-12
            and write_rate < best["write_rate"]
        ):
            best = {
                "threshold": float(threshold),
                "objective": objective,
                "write_rate": write_rate,
            }
    return best


def action_metrics(
    actions: Iterable[str],
    practical_effects: np.ndarray,
    labels: list[str],
) -> dict[str, float | int | None]:
    action_list = list(actions)
    effects = np.asarray(practical_effects, dtype=np.float64)
    if (
        len(action_list) != len(effects)
        or len(action_list) != len(labels)
        or not len(effects)
    ):
        raise ValueError("metric inputs have inconsistent lengths")
    if not np.isfinite(effects).all() or not set(action_list) <= ACTIONS:
        raise ValueError("metric inputs contain invalid values")
    write = np.asarray([action == "write_candidate" for action in action_list])
    selected = effects[write]
    selected_labels = [label for label, flag in zip(labels, write, strict=True) if flag]
    regret = np.maximum(effects, 0.0) - effects * write
    write_count = int(write.sum())
    return {
        "rows": len(effects),
        "writes": write_count,
        "write_rate": float(np.mean(write)),
        "cumulative_practical_effect": float(selected.sum()),
        "mean_practical_effect_per_candidate": float(selected.sum() / len(effects)),
        "mean_practical_effect_per_write": (
            float(selected.mean()) if write_count else None
        ),
        "harmful_write_rate": (
            selected_labels.count("harmful") / write_count if write_count else None
        ),
        "no_reliable_effect_write_rate": (
            selected_labels.count("no_reliable_effect") / write_count
            if write_count
            else None
        ),
        "mean_practical_oracle_regret": float(np.mean(regret)),
    }


def policy_metrics(
    scores: np.ndarray,
    practical_effects: np.ndarray,
    labels: list[str],
    *,
    threshold: float,
) -> dict[str, float | int | None]:
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all() or not np.isfinite(threshold):
        raise ValueError("policy score or threshold is non-finite")
    actions = np.where(scores >= threshold, "write_candidate", "keep_current")
    return action_metrics(actions.tolist(), practical_effects, labels)


def candidate_models(seed: int) -> dict[str, Any]:
    return {
        "linear_pair": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "tree_pair": HistGradientBoostingRegressor(
            max_depth=3,
            max_iter=100,
            learning_rate=0.05,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=seed,
        ),
    }


def _split(rows: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    selected = [row for row in rows if row["split"] == name]
    if not selected:
        raise ValueError(f"split has no rows: {name}")
    return selected


def _xy(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray([row["features"] for row in rows], dtype=np.float64),
        np.asarray([row["practical_effect"] for row in rows], dtype=np.float64),
    )


def _fit_baselines(
    train: list[dict[str, Any]],
    development: list[dict[str, Any]],
    *,
    harmful_cost: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    train_x, train_y = _xy(train)
    development_x, development_y = _xy(development)
    feature_index = {name: index for index, name in enumerate(FEATURE_NAMES)}
    specifications = {
        "update_magnitude": [
            feature_index["update_rotation_deg"],
            feature_index["update_translation_m"],
        ],
        "projection_delta": [
            feature_index["visible_ratio_delta"],
            feature_index["edge_score_delta"],
            feature_index["depth_coherence_delta"],
        ],
    }
    artifacts: dict[str, Any] = {
        "always_keep": {"kind": "fixed", "action": "keep_current"},
        "always_write": {"kind": "fixed", "action": "write_candidate"},
    }
    reports: dict[str, Any] = {
        "always_keep": action_metrics(
            ["keep_current"] * len(development),
            development_y,
            [row["effect_label"] for row in development],
        ),
        "always_write": action_metrics(
            ["write_candidate"] * len(development),
            development_y,
            [row["effect_label"] for row in development],
        ),
    }
    for name, columns in specifications.items():
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(train_x[:, columns], train_y)
        scores = np.asarray(model.predict(development_x[:, columns]), dtype=np.float64)
        selection = choose_threshold(scores, development_y, harmful_cost=harmful_cost)
        artifacts[name] = {
            "kind": "model",
            "model": model,
            "columns": columns,
            "threshold": selection["threshold"],
        }
        reports[name] = {
            "selection": selection,
            "metrics": policy_metrics(
                scores,
                development_y,
                [row["effect_label"] for row in development],
                threshold=selection["threshold"],
            ),
        }

    train_confidence = [row["backend_confidence"] for row in train]
    development_confidence = [row["backend_confidence"] for row in development]
    if all(value is not None for value in train_confidence + development_confidence):
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(np.asarray(train_confidence).reshape(-1, 1), train_y)
        scores = np.asarray(
            model.predict(np.asarray(development_confidence).reshape(-1, 1)),
            dtype=np.float64,
        )
        selection = choose_threshold(scores, development_y, harmful_cost=harmful_cost)
        artifacts["backend_confidence"] = {
            "kind": "confidence",
            "model": model,
            "threshold": selection["threshold"],
        }
        reports["backend_confidence"] = {
            "selection": selection,
            "metrics": policy_metrics(
                scores,
                development_y,
                [row["effect_label"] for row in development],
                threshold=selection["threshold"],
            ),
        }
    return artifacts, reports


def fit_policy(
    rows: list[dict[str, Any]],
    *,
    seed: int,
    harmful_cost: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    splits = {row["split"] for row in rows}
    if "confirmation" in splits:
        raise ValueError("fit refuses confirmation rows")
    if splits != {"train", "development"}:
        raise ValueError("fit requires exactly train and development rows")
    train = _split(rows, "train")
    development = _split(rows, "development")
    train_x, train_y = _xy(train)
    development_x, development_y = _xy(development)
    development_labels = [row["effect_label"] for row in development]

    fitted: dict[str, Any] = {}
    selections: dict[str, Any] = {}
    for name, model in candidate_models(seed).items():
        model.fit(train_x, train_y)
        scores = np.asarray(model.predict(development_x), dtype=np.float64)
        selection = choose_threshold(scores, development_y, harmful_cost=harmful_cost)
        selections[name] = {
            **selection,
            "development_metrics": policy_metrics(
                scores,
                development_y,
                development_labels,
                threshold=selection["threshold"],
            ),
        }
        fitted[name] = model
    selected_name = sorted(
        selections,
        key=lambda name: (
            -selections[name]["objective"],
            selections[name]["write_rate"],
            name,
        ),
    )[0]
    baselines, baseline_report = _fit_baselines(
        train, development, harmful_cost=harmful_cost
    )
    artifact = {
        "format_version": FORMAT_VERSION,
        "model_name": selected_name,
        "model": fitted[selected_name],
        "threshold": float(selections[selected_name]["threshold"]),
        "feature_names": list(FEATURE_NAMES),
        "feature_config": train[0]["feature_config"],
        "split_manifest_sha256": train[0]["split_manifest_sha256"],
        "sample_manifest_sha256": train[0]["sample_manifest_sha256"],
        "fit_scene_ids": sorted({row["scene_id"] for row in rows}),
        "effect_protocol": train[0]["effect_protocol"],
        "effect_margin": float(train[0]["effect_margin"]),
        "harmful_cost": float(harmful_cost),
        "seed": int(seed),
        "actions": sorted(ACTIONS),
        "baselines": baselines,
    }
    report = {
        "status": "fitted_on_train_selected_on_development",
        "train_rows": len(train),
        "development_rows": len(development),
        "feature_names": list(FEATURE_NAMES),
        "feature_config": train[0]["feature_config"],
        "split_manifest_sha256": train[0]["split_manifest_sha256"],
        "sample_manifest_sha256": train[0]["sample_manifest_sha256"],
        "fit_scene_count": len({row["scene_id"] for row in rows}),
        "effect_protocol": train[0]["effect_protocol"],
        "effect_margin": float(train[0]["effect_margin"]),
        "model_selection": selections,
        "selected_model": selected_name,
        "selected_threshold": float(selections[selected_name]["threshold"]),
        "baseline_development_results": baseline_report,
        "confirmation_rows_seen": 0,
    }
    return report, artifact


def atomic_joblib(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        joblib.dump(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_policy(path: Path) -> dict[str, Any]:
    artifact = joblib.load(path)
    if (
        not isinstance(artifact, dict)
        or artifact.get("format_version") != FORMAT_VERSION
    ):
        raise ValueError("unsupported policy artifact")
    if artifact.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("policy feature schema is unsupported")
    if set(artifact.get("actions", [])) != ACTIONS:
        raise ValueError("policy action schema is unsupported")
    _finite_number(artifact.get("threshold"), name="policy threshold")
    _stable_object(artifact.get("feature_config"), name="policy feature_config")
    _effect_protocol(artifact.get("effect_protocol"))
    validate_sha256(artifact.get("split_manifest_sha256"), name="split_manifest_sha256")
    validate_sha256(
        artifact.get("sample_manifest_sha256"), name="sample_manifest_sha256"
    )
    fit_scenes = artifact.get("fit_scene_ids")
    if (
        not isinstance(fit_scenes, list)
        or not fit_scenes
        or not all(isinstance(scene, str) and scene for scene in fit_scenes)
    ):
        raise ValueError("policy fit scene identities are invalid")
    return artifact


def _baseline_decision(baseline: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    kind = baseline.get("kind")
    if kind == "fixed":
        action = baseline.get("action")
        if action not in ACTIONS:
            raise ValueError("policy contains an invalid fixed baseline")
        return {"action": action, "score": None, "threshold": None}
    if kind == "model":
        columns = baseline.get("columns")
        if not isinstance(columns, list) or not columns:
            raise ValueError("policy contains invalid baseline columns")
        score = float(
            baseline["model"].predict(row["features"][columns].reshape(1, -1))[0]
        )
    elif kind == "confidence":
        if row["backend_confidence"] is None:
            return {
                "action": None,
                "score": None,
                "threshold": _finite_number(
                    baseline.get("threshold"), name="confidence baseline threshold"
                ),
                "available": False,
            }
        score = float(baseline["model"].predict([[row["backend_confidence"]]])[0])
    else:
        raise ValueError(f"policy contains an unsupported baseline kind: {kind}")
    threshold = _finite_number(baseline.get("threshold"), name="baseline threshold")
    if not np.isfinite(score):
        raise ValueError("baseline produced a non-finite value")
    return {
        "action": "write_candidate" if score >= threshold else "keep_current",
        "score": score,
        "threshold": threshold,
        "available": True,
    }


def apply_policy(
    artifact: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    policy_sha256: str,
) -> list[dict[str, Any]]:
    if any(row["feature_config"] != artifact["feature_config"] for row in rows):
        raise ValueError("evidence feature configuration differs from the policy")
    if any(
        row["split_manifest_sha256"] != artifact["split_manifest_sha256"]
        for row in rows
    ):
        raise ValueError("evidence split manifest differs from the policy")
    if any(
        row["sample_manifest_sha256"] != artifact["sample_manifest_sha256"]
        for row in rows
    ):
        raise ValueError("evidence sample manifest differs from the policy")
    fit_scenes = set(artifact["fit_scene_ids"])
    if any(
        row["split"] == "confirmation" and row["scene_id"] in fit_scenes for row in rows
    ):
        raise ValueError("confirmation evidence overlaps a fitted scene")
    model = artifact["model"]
    threshold = _finite_number(artifact.get("threshold"), name="policy threshold")
    matrix = np.asarray([row["features"] for row in rows], dtype=np.float64)
    scores = np.asarray(model.predict(matrix), dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("policy produced a non-finite score")
    decisions: list[dict[str, Any]] = []
    for row, score in zip(rows, scores, strict=True):
        action = "write_candidate" if score >= threshold else "keep_current"
        baselines = {
            name: _baseline_decision(baseline, row)
            for name, baseline in artifact["baselines"].items()
        }
        decisions.append(
            {
                "candidate_id": row["candidate_id"],
                **{field: row[field] for field in IDENTITY_FIELDS},
                "policy_sha256": policy_sha256,
                "model_name": artifact["model_name"],
                "score": float(score),
                "threshold": threshold,
                "action": action,
                "baselines": baselines,
            }
        )
    return decisions


def _raw_effect_summary(
    actions: list[str], raw_effects: np.ndarray
) -> dict[str, float]:
    write = np.asarray([action == "write_candidate" for action in actions])
    selected = raw_effects[write]
    return {
        "cumulative_raw_effect": float(selected.sum()),
        "mean_raw_effect_per_candidate": float(selected.sum() / len(raw_effects)),
    }


def bootstrap_scenes(
    rows: list[dict[str, Any]],
    actions: list[str],
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    if replicates <= 0:
        raise ValueError("bootstrap_replicates must be positive")
    scenes = sorted({row["scene_id"] for row in rows})
    scene_indices = {
        scene: np.asarray(
            [index for index, row in enumerate(rows) if row["scene_id"] == scene]
        )
        for scene in scenes
    }
    effects = np.asarray([row["practical_effect"] for row in rows], dtype=np.float64)
    labels = [row["effect_label"] for row in rows]
    rng = np.random.default_rng(seed)
    collected: dict[str, list[float]] = {}
    for _ in range(replicates):
        sampled = rng.choice(scenes, size=len(scenes), replace=True)
        indices = np.concatenate([scene_indices[str(scene)] for scene in sampled])
        metrics = action_metrics(
            [actions[index] for index in indices],
            effects[indices],
            [labels[index] for index in indices],
        )
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and value is not None:
                collected.setdefault(key, []).append(float(value))
    metric_names = action_metrics(actions, effects, labels)
    intervals: dict[str, dict[str, float | int | None]] = {}
    for key in metric_names:
        values = collected.get(key, [])
        intervals[key] = {
            "low": float(np.quantile(values, 0.025)) if values else None,
            "high": float(np.quantile(values, 0.975)) if values else None,
            "valid_replicates": len(values),
        }
    return {
        "scene_count": len(scenes),
        "requested_replicates": replicates,
        "intervals": intervals,
    }


def confirm_policy(
    artifact: dict[str, Any],
    evidence_input: Iterable[dict[str, Any]],
    decisions_input: Iterable[dict[str, Any]],
    effects_input: Iterable[dict[str, Any]],
    *,
    policy_sha256: str,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, Any]:
    if (
        isinstance(bootstrap_replicates, bool)
        or not isinstance(bootstrap_replicates, int)
        or bootstrap_replicates <= 0
    ):
        raise ValueError("bootstrap_replicates must be a positive integer")
    confirmation_evidence = evidence_rows(evidence_input)
    recomputed = {
        row["candidate_id"]: row
        for row in apply_policy(
            artifact,
            confirmation_evidence,
            policy_sha256=policy_sha256,
        )
    }
    decisions = _unique_rows(decisions_input, source="decisions")
    effects = _unique_rows(effects_input, source="confirmation effects")
    if set(decisions) != set(effects) or set(decisions) != set(recomputed):
        raise ValueError(
            "confirmation evidence, decisions, and effects differ in identity"
        )
    rows: list[dict[str, Any]] = []
    main_actions: list[str] = []
    baseline_actions: dict[str, list[str | None]] = {}
    for candidate_id in sorted(decisions):
        decision = decisions[candidate_id]
        effect = effects[candidate_id]
        if decision != recomputed[candidate_id]:
            raise ValueError(
                f"decision differs from frozen-policy recomputation: {candidate_id}"
            )
        for field in IDENTITY_FIELDS:
            if decision.get(field) != effect.get(field):
                raise ValueError(f"confirmation {field} mismatch for {candidate_id}")
        if decision.get("split") != "confirmation":
            raise ValueError("confirm accepts only confirmation decisions")
        if decision.get("policy_sha256") != policy_sha256:
            raise ValueError("decision policy hash differs from the supplied artifact")
        if decision.get("model_name") != artifact["model_name"]:
            raise ValueError("decision model name differs from the supplied artifact")
        score = _finite_number(decision.get("score"), name="decision score")
        threshold = _finite_number(decision.get("threshold"), name="decision threshold")
        if threshold != float(artifact["threshold"]):
            raise ValueError("decision threshold differs from the frozen policy")
        expected_action = "write_candidate" if score >= threshold else "keep_current"
        if decision.get("action") != expected_action:
            raise ValueError(f"decision action disagrees with score for {candidate_id}")
        if (
            _effect_protocol(effect.get("effect_protocol"))
            != artifact["effect_protocol"]
        ):
            raise ValueError("confirmation effect protocol differs from the policy")
        if effect.get("action") != "write_candidate":
            raise ValueError("confirmation effect has the wrong replay action")
        if effect.get("transform_sha256") != effect.get("candidate_transform_sha256"):
            raise ValueError("confirmation effect has the wrong transform identity")
        margin = _finite_number(effect.get("effect_margin"), name="effect margin")
        raw_effect = _finite_number(effect.get("raw_effect"), name="raw effect")
        practical = _finite_number(
            effect.get("practical_effect"), name="practical effect"
        )
        if margin != float(artifact["effect_margin"]):
            raise ValueError("confirmation practical margin differs from the policy")
        expected_practical = 0.0 if abs(raw_effect) <= margin else raw_effect
        if not np.isclose(practical, expected_practical, atol=1e-12):
            raise ValueError("confirmation practical effect is inconsistent")
        label = str(effect.get("effect_label"))
        expected_label = (
            "beneficial"
            if raw_effect > margin
            else "harmful"
            if raw_effect < -margin
            else "no_reliable_effect"
        )
        if label not in EFFECT_LABELS or label != expected_label:
            raise ValueError("confirmation effect label is inconsistent")
        row = {
            "candidate_id": candidate_id,
            **{field: effect[field] for field in IDENTITY_FIELDS},
            "raw_effect": raw_effect,
            "practical_effect": practical,
            "effect_label": label,
        }
        rows.append(row)
        main_actions.append(expected_action)

        decision_baselines = decision.get("baselines")
        if not isinstance(decision_baselines, dict) or set(decision_baselines) != set(
            artifact["baselines"]
        ):
            raise ValueError("decision baseline set differs from the frozen policy")
        for name, baseline in decision_baselines.items():
            action = baseline.get("action") if isinstance(baseline, dict) else None
            available = (
                baseline.get("available", True) if isinstance(baseline, dict) else None
            )
            if action is None and available is False:
                baseline_actions.setdefault(name, []).append(None)
                continue
            if action not in ACTIONS:
                raise ValueError(f"invalid baseline action for {candidate_id}")
            baseline_actions.setdefault(name, []).append(action)

    practical = np.asarray([row["practical_effect"] for row in rows], dtype=np.float64)
    raw = np.asarray([row["raw_effect"] for row in rows], dtype=np.float64)
    labels = [row["effect_label"] for row in rows]
    return {
        "status": "frozen_policy_evaluated_on_confirmation",
        "policy_sha256": policy_sha256,
        "rows": len(rows),
        "effect_protocol": artifact["effect_protocol"],
        "effect_margin": artifact["effect_margin"],
        "primary_practical_metrics": action_metrics(main_actions, practical, labels),
        "secondary_raw_effect": _raw_effect_summary(main_actions, raw),
        "scene_bootstrap_95_percent": bootstrap_scenes(
            rows,
            main_actions,
            replicates=bootstrap_replicates,
            seed=seed,
        ),
        "baseline_practical_metrics": {
            name: (
                {
                    "status": "available",
                    "metrics": action_metrics(
                        [action for action in actions if action is not None],
                        practical,
                        labels,
                    ),
                }
                if all(action is not None for action in actions)
                else {
                    "status": "unavailable",
                    "available_rows": sum(action is not None for action in actions),
                    "required_rows": len(actions),
                }
            )
            for name, actions in baseline_actions.items()
        },
        "boundary": (
            "detector-specific sample proxy; formal dataset metrics and external "
            "transfer remain separate evaluations"
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    fit = subparsers.add_parser("fit", help="fit on train and select on development")
    fit.add_argument("--evidence", type=Path, required=True)
    fit.add_argument("--effects", type=Path, required=True)
    fit.add_argument("--model", type=Path, required=True)
    fit.add_argument("--report", type=Path, required=True)
    fit.add_argument("--seed", type=int, default=20260824)
    fit.add_argument("--harmful-cost", type=float, default=1.0)

    apply = subparsers.add_parser("apply", help="score evidence without effect labels")
    apply.add_argument("--model", type=Path, required=True)
    apply.add_argument("--evidence", type=Path, required=True)
    apply.add_argument("--decisions", type=Path, required=True)

    confirm = subparsers.add_parser(
        "confirm", help="evaluate frozen decisions on confirmation effects"
    )
    confirm.add_argument("--model", type=Path, required=True)
    confirm.add_argument("--evidence", type=Path, required=True)
    confirm.add_argument("--decisions", type=Path, required=True)
    confirm.add_argument("--effects", type=Path, required=True)
    confirm.add_argument("--report", type=Path, required=True)
    confirm.add_argument("--bootstrap-replicates", type=int, default=1000)
    confirm.add_argument("--seed", type=int, default=20260824)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "fit":
        _assert_distinct_paths([args.model, args.report], [args.evidence, args.effects])
        rows = joined_rows(read_jsonl(args.evidence), read_jsonl(args.effects))
        report, artifact = fit_policy(
            rows, seed=args.seed, harmful_cost=args.harmful_cost
        )
        atomic_joblib(args.model, artifact)
        report["policy_sha256"] = file_sha256(args.model)
        atomic_write_json(args.report, report)
        print(
            f"selected {report['selected_model']} on development and wrote "
            f"the frozen policy to {args.model}"
        )
        return

    artifact = load_policy(args.model)
    policy_hash = file_sha256(args.model)
    if args.command == "apply":
        _assert_distinct_paths([args.decisions], [args.model, args.evidence])
        rows = evidence_rows(read_jsonl(args.evidence))
        decisions = apply_policy(artifact, rows, policy_sha256=policy_hash)
        atomic_write_jsonl(args.decisions, decisions)
        print(f"wrote {len(decisions)} label-free decisions to {args.decisions}")
        return

    _assert_distinct_paths(
        [args.report],
        [args.model, args.evidence, args.decisions, args.effects],
    )
    report = confirm_policy(
        artifact,
        read_jsonl(args.evidence),
        read_jsonl(args.decisions),
        read_jsonl(args.effects),
        policy_sha256=policy_hash,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    atomic_write_json(args.report, report)
    print(f"wrote confirmation report to {args.report}")


if __name__ == "__main__":
    main()
