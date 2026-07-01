#!/usr/bin/env python3
"""Compile and audit Stage21-A safety certificates.

Stage21-A is a methodization audit.  It compiles a certificate from
pre-writeback evidence primitives on scene-level calibration splits, then
audits the frozen certificate on validation, held-out, full BEVCalib, and
I2PNet-natural supplement pools.  It does not change the Stage10 frozen policy,
retune the original rule, or merge any accept into the Stage10 main table.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
PAPER_DIR = ROOT / "paper" / "cvpr2027"
PAPER_TABLES = PAPER_DIR / "tables"
PAPER_FIGURES = PAPER_DIR / "figures"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_META = DATA_ROOT / "nuscenes" / "v1.0-trainval"

STAGE10_POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
STAGE10_LOCKED_AUDIT = OUTPUTS / "stage10_19_final_locked_candidate_audit.jsonl"
STAGE10_LOCKED_REPORT = OUTPUTS / "stage10_19_final_locked_full_audit_report.json"
STAGE18I_POLICY_TABLE = OUTPUTS / "stage18i_i2pnet_natural_frozen_policy_table.json"
STAGE18I_REPORT = OUTPUTS / "stage18i_i2pnet_natural_transfer_report.json"
NUSCENES_SAMPLE = NUSCENES_META / "sample.json"
NUSCENES_SCENE = NUSCENES_META / "scene.json"

REPORT = OUTPUTS / "stage21a_certificate_compiler_report.json"
PRIMITIVE_LIBRARY = OUTPUTS / "stage21a_primitive_library.csv"
COMPILED_CERTIFICATES = OUTPUTS / "stage21a_compiled_certificates.csv"
SCENE_SPLIT_AUDIT = OUTPUTS / "stage21a_scene_split_audit.csv"
FULL_AUDIT_COMPARISON = OUTPUTS / "stage21a_full_audit_comparison.csv"
I2PNET_TRANSFER_AUDIT = OUTPUTS / "stage21a_i2pnet_transfer_audit.csv"
SEARCH_FRONTIER = OUTPUTS / "stage21a_certificate_search_frontier.csv"
AUDIT_MD = OUTPUTS / "stage21a_certificate_compiler_audit.md"
TEX_TABLE = PAPER_TABLES / "stage21a_compiled_certificate_table.tex"
FRONTIER_FIGURE = PAPER_FIGURES / "stage21a_certificate_search_frontier.pdf"

STAGE = "stage21a_safety_certificate_compiler"
SEED = 20260701
EXPECTED_STAGE10_ROWS = 68_298
EXPECTED_STAGE18I_ROWS = 34_149
EXPECTED_STAGE10_ACCEPT = {"beneficial": 332, "harmful": 0, "no_risk_change": 0}
LABELS = ("beneficial", "harmful", "no_risk_change")
LABEL_CODE = {"missing": 0, "beneficial": 1, "harmful": 2, "no_risk_change": 3}
BEAM_SIZE = 200
MAX_CERTIFICATE_SIZE = 8
MIN_CALIBRATION_ACCEPT = 20

FORBIDDEN_COMPILER_FIELDS = {
    "R0_label_for_audit",
    "R1_R5_labels_for_audit",
    "offline_label",
    "DeltaH",
    "cohort",
    "decision",
    "decision_reason",
    "stage10_4_decision",
    "stage10_4_reason",
    "stage10_9_policy_bucket",
    "stage10_9_policy_reason",
    "stage10_9_slice_memberships",
    "gate_e_pass",
    "gate_f_pass",
    "threshold_sensitivity_status",
    "labels_used_only_for_audit",
    "labels_used_for_stage10_4_decision",
    "labels_used_for_stage10_9_rule_execution",
    "labels_used_only_for_stage10_9_sampling_and_audit",
}

POSITIVE_FEATURES = (
    ("p_projection_safe_score", "v6_safe_score", "projection"),
    ("p_projection_safe_transition_support", "safe_transition_support", "projection"),
    ("p_projection_projected_points_log1p", "best_projected_points_log1p", "projection"),
    ("p_semantic_target_structure_support", "target_structure_support", "semantic"),
    ("p_semantic_low_confidence_inverse", "low_confidence_inverse", "semantic"),
    ("p_multicam_positive_support", "multicam_positive_v6_1", "multicam"),
    ("p_multicam_support_camera_count", "support_camera_count_ge_0_20", "multicam"),
    ("p_multicam_positive_entropy", "positive_camera_entropy", "multicam"),
    ("p_nonfront_support_gain", "max_support_gain", "nonfront"),
    ("p_target_gain", "max_target_gain", "semantic"),
)

RISK_FEATURES = (
    ("r_low_confidence_semantic_ratio", "low_confidence_semantic_ratio", "missing_or_quality"),
    ("r_front_risk_token_fraction", "front_risk_token_fraction", "front_risk"),
    ("r_front_boundary_damage_tail", "front_boundary_damage_tail", "front_risk"),
    ("r_front_semantic_damage_tail", "front_semantic_damage_tail", "front_risk"),
    ("r_front_free_space_crossing_tail", "front_free_space_crossing_tail", "front_risk"),
    ("r_max_nonfront_risk", "max_nonfront_risk", "camera_conflict"),
    ("r_max_free_space_gain", "max_free_space_gain", "free_space"),
    ("r_positive_risk_conflict_score", "positive_risk_conflict_score", "secondary_risk"),
    ("r_secondary_risk_score", "secondary_risk_score", "secondary_risk"),
)

BOOLEAN_VETO_FEATURES = (
    ("v_missing_evidence_absent", "missing_evidence_absent", "missing_evidence"),
    ("v_temporal_evidence_complete", "temporal_evidence_complete", "temporal"),
)


@dataclass(frozen=True)
class Clause:
    clause_id: str
    family: str
    feature: str
    direction: str
    threshold: float | None
    source: str
    mask_by_split: dict[str, np.ndarray]


@dataclass
class State:
    positive_ids: tuple[str, ...]
    veto_ids: tuple[str, ...]
    k_positive: int
    pos_counts_by_split: dict[str, np.ndarray]
    veto_mask_by_split: dict[str, np.ndarray]
    metrics_by_split: dict[str, dict[str, int]]
    last_added: str

    @property
    def size(self) -> int:
        return len(self.positive_ids) + len(self.veto_ids)


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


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
        writer.writerows(rows)


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def normalize_label(value: Any) -> str:
    text = str(value or "")
    if text in {"no-risk", "no_risk", "neutral"}:
        return "no_risk_change"
    return text if text in LABELS else "missing"


def field_value(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    for source in (
        row.get("primary_evidence") or {},
        row.get("stage10_4_feature_snapshot") or {},
        row,
    ):
        if isinstance(source, dict) and key in source and source.get(key) is not None:
            return to_float(source.get(key), default)
    return default


def missing_reasons(row: dict[str, Any]) -> set[str]:
    value = row.get("stage10_12_missing_evidence_reasons") or row.get("missing_evidence_reasons")
    if isinstance(value, list):
        return {str(item) for item in value}
    if isinstance(value, str) and value:
        return {part.strip() for part in value.replace(",", "|").split("|") if part.strip()}
    return set()


def load_scene_maps() -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    samples = json.loads(NUSCENES_SAMPLE.read_text(encoding="utf-8"))
    scenes = json.loads(NUSCENES_SCENE.read_text(encoding="utf-8"))
    scene_by_token = {
        str(scene["token"]): {
            "scene_token": str(scene["token"]),
            "scene_name": str(scene.get("name") or scene["token"]),
            "scene_description": str(scene.get("description") or ""),
        }
        for scene in scenes
    }
    sample_to_scene = {str(row["token"]): str(row["scene_token"]) for row in samples}
    return sample_to_scene, scene_by_token


def split_scenes(scene_names: list[str], seed: int = SEED) -> dict[str, str]:
    names = sorted(scene_names)
    rng = random.Random(seed)
    rng.shuffle(names)
    n_total = len(names)
    n_cal = int(round(n_total * 0.60))
    n_val = int(round(n_total * 0.20))
    cal = set(names[:n_cal])
    val = set(names[n_cal : n_cal + n_val])
    heldout = set(names[n_cal + n_val :])
    return {
        name: "calibration" if name in cal else "validation" if name in val else "heldout"
        for name in names
    }


def split_scenes_fold(scene_names: list[str], fold: int, seed: int = SEED) -> dict[str, str]:
    names = sorted(scene_names)
    rng = random.Random(seed)
    rng.shuffle(names)
    return {name: ("heldout" if idx % 3 == fold else "calibration") for idx, name in enumerate(names)}


def primitive_record(row: dict[str, Any], source: str, sample_to_scene: dict[str, str], scene_by_token: dict[str, dict[str, str]]) -> dict[str, Any]:
    sample_token = str(row.get("sample_token") or "")
    scene_token = sample_to_scene.get(sample_token, "missing_scene")
    scene_meta = scene_by_token.get(scene_token, {"scene_name": "missing_scene", "scene_description": ""})
    safe_score = field_value(row, "v6_safe_score")
    multicam = field_value(row, "multicam_positive_v6_1")
    safe_transition = field_value(row, "safe_transition_support")
    target_support = field_value(row, "target_structure_support")
    projected_points = field_value(row, "best_projected_points")
    support_count = field_value(row, "support_camera_count_ge_0_20")
    entropy = field_value(row, "positive_camera_entropy")
    low_conf = field_value(row, "low_confidence_semantic_ratio")
    front_token = field_value(row, "front_risk_token_fraction")
    front_boundary = field_value(row, "front_boundary_damage_tail")
    front_semantic = field_value(row, "front_semantic_damage_tail")
    front_free = field_value(row, "front_free_space_crossing_tail")
    max_nonfront = field_value(row, "max_nonfront_risk")
    support_gain = field_value(row, "max_support_gain")
    target_gain = field_value(row, "max_target_gain")
    free_space_gain = field_value(row, "max_free_space_gain")
    reasons = missing_reasons(row)
    positive_score = max(safe_score, multicam, safe_transition, target_support)
    risk_score = max(front_token, max_nonfront, max(0.0, free_space_gain), min(1.0, front_boundary / 2.0), front_semantic)
    return {
        "candidate_id": str(row.get("candidate_id") or ""),
        "sample_token": sample_token,
        "scene_token": scene_token,
        "scene_name": scene_meta["scene_name"],
        "source": source,
        "audit_label": normalize_label(row.get("R0_label_for_audit")),
        "p_projection_safe_score": safe_score,
        "p_projection_safe_transition_support": safe_transition,
        "p_projection_projected_points_log1p": math.log1p(max(0.0, projected_points)),
        "p_semantic_target_structure_support": target_support,
        "p_semantic_low_confidence_inverse": max(0.0, 1.0 - low_conf),
        "p_multicam_positive_support": multicam,
        "p_multicam_support_camera_count": support_count,
        "p_multicam_positive_entropy": entropy,
        "p_nonfront_support_gain": support_gain,
        "p_target_gain": target_gain,
        "r_low_confidence_semantic_ratio": low_conf,
        "r_front_risk_token_fraction": front_token,
        "r_front_boundary_damage_tail": front_boundary,
        "r_front_semantic_damage_tail": front_semantic,
        "r_front_free_space_crossing_tail": front_free,
        "r_max_nonfront_risk": max_nonfront,
        "r_max_free_space_gain": free_space_gain,
        "r_positive_risk_conflict_score": positive_score * risk_score,
        "r_secondary_risk_score": max(0.0, free_space_gain) * max(safe_transition, multicam),
        "v_missing_evidence_absent": not reasons,
        "v_temporal_evidence_complete": "temporal_incomplete" not in reasons,
    }


def load_policy_rows(path: Path) -> list[dict[str, Any]]:
    payload = read_json(path)
    rows = payload.get("rows") if isinstance(payload, dict) else None
    return rows if isinstance(rows, list) else []


def metrics(labels: np.ndarray, mask: np.ndarray) -> dict[str, int]:
    selected = labels[mask]
    return {
        "accepted": int(mask.sum()),
        "beneficial": int(np.count_nonzero(selected == LABEL_CODE["beneficial"])),
        "harmful": int(np.count_nonzero(selected == LABEL_CODE["harmful"])),
        "no_risk_change": int(np.count_nonzero(selected == LABEL_CODE["no_risk_change"])),
        "missing": int(np.count_nonzero(selected == LABEL_CODE["missing"])),
    }


def contamination(metric: dict[str, int]) -> int:
    return int(metric.get("harmful", 0)) + int(metric.get("no_risk_change", 0)) + int(metric.get("missing", 0))


def clean(metric: dict[str, int]) -> bool:
    return contamination(metric) == 0


def selected_mask(state: State, split: str) -> np.ndarray:
    return (state.pos_counts_by_split[split] >= state.k_positive) & state.veto_mask_by_split[split]


def evaluate_state(state: State, labels_by_split: dict[str, np.ndarray], splits: tuple[str, ...]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for split in splits:
        out[split] = metrics(labels_by_split[split], selected_mask(state, split))
    return out


def rank_state(state: State) -> tuple[Any, ...]:
    cal = state.metrics_by_split["calibration"]
    val = state.metrics_by_split.get("validation", {"accepted": 0, "beneficial": 0, "harmful": 9999, "no_risk_change": 9999})
    cal_contam = contamination(cal)
    val_contam = contamination(val)
    cal_rate = cal_contam / max(1, cal["accepted"])
    val_rate = val_contam / max(1, val["accepted"])
    zero_cal_usable = clean(cal) and cal["accepted"] >= MIN_CALIBRATION_ACCEPT
    zero_val = clean(val)
    return (
        0 if zero_cal_usable else 1,
        0 if zero_val else 1,
        val_contam if zero_cal_usable else cal_contam,
        val_rate if zero_cal_usable else cal_rate,
        -val["beneficial"] if zero_cal_usable else -cal["beneficial"],
        state.size,
        -cal["accepted"],
    )


def certificate_key(state: State) -> tuple[tuple[str, ...], tuple[str, ...], int]:
    return (tuple(sorted(state.positive_ids)), tuple(sorted(state.veto_ids)), state.k_positive)


def thresholds(values: np.ndarray, quantiles: tuple[float, ...]) -> list[float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return []
    observed = []
    for quantile in quantiles:
        observed.append(float(np.quantile(finite, quantile)))
    unique = []
    for value in sorted(set(round(item, 6) for item in observed)):
        if math.isfinite(value):
            unique.append(float(value))
    return unique


def build_clause_pool(
    records: list[dict[str, Any]],
    split_names: np.ndarray,
    source_name: str,
    labels: np.ndarray,
    split_order: tuple[str, ...],
) -> tuple[list[Clause], list[Clause]]:
    arrays = {
        key: np.array([to_float(record.get(key), 0.0) for record in records], dtype=float)
        for key, _, _ in POSITIVE_FEATURES + RISK_FEATURES
    }
    bool_arrays = {
        key: np.array([bool(record.get(key)) for record in records], dtype=bool)
        for key, _, _ in BOOLEAN_VETO_FEATURES
    }
    split_masks = {split: split_names == split for split in split_order}
    cal_mask = split_masks["calibration"]
    positive_clauses: list[Clause] = []
    veto_clauses: list[Clause] = []
    for feature_name, _, family in POSITIVE_FEATURES:
        for value in thresholds(arrays[feature_name][cal_mask], (0.20, 0.35, 0.50, 0.65, 0.75, 0.85, 0.90, 0.95)):
            masks = {split: arrays[feature_name][mask] >= value for split, mask in split_masks.items()}
            cal_metrics = metrics(labels[cal_mask], masks["calibration"])
            if cal_metrics["accepted"] >= MIN_CALIBRATION_ACCEPT:
                positive_clauses.append(
                    Clause(
                        clause_id=f"{feature_name}>= {value:.6g}",
                        family=family,
                        feature=feature_name,
                        direction=">=",
                        threshold=value,
                        source=source_name,
                        mask_by_split=masks,
                    )
                )
    for feature_name, _, family in RISK_FEATURES:
        for value in thresholds(arrays[feature_name][cal_mask], (0.35, 0.50, 0.65, 0.75, 0.85, 0.90, 0.95, 0.99)):
            masks = {split: arrays[feature_name][mask] <= value for split, mask in split_masks.items()}
            cal_metrics = metrics(labels[cal_mask], masks["calibration"])
            if cal_metrics["accepted"] >= MIN_CALIBRATION_ACCEPT:
                veto_clauses.append(
                    Clause(
                        clause_id=f"{feature_name}<= {value:.6g}",
                        family=family,
                        feature=feature_name,
                        direction="<=",
                        threshold=value,
                        source=source_name,
                        mask_by_split=masks,
                    )
                )
    for feature_name, _, family in BOOLEAN_VETO_FEATURES:
        masks = {split: bool_arrays[feature_name][mask] for split, mask in split_masks.items()}
        veto_clauses.append(
            Clause(
                clause_id=f"{feature_name}=true",
                family=family,
                feature=feature_name,
                direction="is_true",
                threshold=None,
                source=source_name,
                mask_by_split=masks,
            )
        )
    positive_clauses = dedupe_clauses(positive_clauses, labels[cal_mask])
    veto_clauses = dedupe_clauses(veto_clauses, labels[cal_mask])
    return (
        select_diverse_clauses(positive_clauses, labels[cal_mask], limit=32),
        select_diverse_clauses(veto_clauses, labels[cal_mask], limit=32),
    )


def dedupe_clauses(clauses: list[Clause], cal_labels: np.ndarray) -> list[Clause]:
    seen: set[bytes] = set()
    out: list[Clause] = []
    for clause in clauses:
        key = np.packbits(clause.mask_by_split["calibration"]).tobytes()
        if key in seen:
            continue
        seen.add(key)
        out.append(clause)
    return out


def clause_score(clause: Clause, labels: np.ndarray, split: str) -> tuple[Any, ...]:
    m = metrics(labels, clause.mask_by_split[split])
    contam_count = contamination(m)
    rate = contam_count / max(1, m["accepted"])
    return (rate, contam_count, -m["beneficial"], -m["accepted"])


def select_diverse_clauses(clauses: list[Clause], labels: np.ndarray, limit: int) -> list[Clause]:
    def by_clean(clause: Clause) -> tuple[Any, ...]:
        return clause_score(clause, labels, "calibration")

    def by_beneficial(clause: Clause) -> tuple[Any, ...]:
        m = metrics(labels, clause.mask_by_split["calibration"])
        return (-m["beneficial"], contamination(m) / max(1, m["accepted"]), contamination(m), -m["accepted"])

    def by_coverage(clause: Clause) -> tuple[Any, ...]:
        m = metrics(labels, clause.mask_by_split["calibration"])
        return (-m["accepted"], contamination(m) / max(1, m["accepted"]), -m["beneficial"])

    ordered_groups = [
        sorted(clauses, key=by_clean),
        sorted(clauses, key=by_beneficial),
        sorted(clauses, key=by_coverage),
    ]
    selected: list[Clause] = []
    seen: set[str] = set()
    cursor = 0
    while len(selected) < limit:
        added = False
        for group in ordered_groups:
            if cursor >= len(group):
                continue
            clause = group[cursor]
            if clause.clause_id in seen:
                continue
            selected.append(clause)
            seen.add(clause.clause_id)
            added = True
            if len(selected) >= limit:
                break
        cursor += 1
        if not added and all(cursor >= len(group) for group in ordered_groups):
            break
    return selected


def empty_state(split_arrays: dict[str, np.ndarray], labels_by_split: dict[str, np.ndarray]) -> State:
    pos_counts = {split: np.zeros(size, dtype=np.uint8) for split, size in split_arrays.items()}
    veto_masks = {split: np.ones(size, dtype=bool) for split, size in split_arrays.items()}
    state = State((), (), 1, pos_counts, veto_masks, {}, "init")
    state.metrics_by_split = evaluate_state(state, labels_by_split, tuple(split_arrays))
    return state


def compile_certificate(
    records: list[dict[str, Any]],
    split_assignment: dict[str, str],
    source_name: str,
    beam_size: int = BEAM_SIZE,
    max_size: int = MAX_CERTIFICATE_SIZE,
) -> tuple[State | None, list[dict[str, Any]], dict[str, Clause]]:
    split_order = tuple(sorted(set(split_assignment.values()), key=("calibration", "validation", "heldout").index))
    split_names = np.array([split_assignment[record["scene_name"]] for record in records])
    labels = np.array([LABEL_CODE.get(record["audit_label"], 0) for record in records], dtype=np.int8)
    split_masks = {split: split_names == split for split in split_order}
    split_sizes = {split: int(mask.sum()) for split, mask in split_masks.items()}
    labels_by_split = {split: labels[mask] for split, mask in split_masks.items()}
    positive_clauses, veto_clauses = build_clause_pool(records, split_names, source_name, labels, split_order)
    clause_by_id = {clause.clause_id: clause for clause in positive_clauses + veto_clauses}
    all_frontier: list[dict[str, Any]] = []
    beam: list[State] = []
    seen: set[tuple[tuple[str, ...], tuple[str, ...], int]] = set()
    for clause in positive_clauses:
        pos_counts = {
            split: clause.mask_by_split[split].astype(np.uint8)
            for split in split_order
        }
        veto_masks = {split: np.ones(split_sizes[split], dtype=bool) for split in split_order}
        state = State((clause.clause_id,), (), 1, pos_counts, veto_masks, {}, clause.clause_id)
        state.metrics_by_split = evaluate_state(state, labels_by_split, split_order)
        beam.append(state)
        seen.add(certificate_key(state))
    beam = select_diverse_states(beam, beam_size)
    all_states: list[State] = list(beam)

    for depth in range(2, max_size + 1):
        candidates: list[State] = []
        for state in beam:
            used = set(state.positive_ids) | set(state.veto_ids)
            if len(state.positive_ids) < 1:
                for clause in positive_clauses:
                    if clause.clause_id in used:
                        continue
                    new_positive = tuple(sorted((*state.positive_ids, clause.clause_id)))
                    new_counts = {
                        split: state.pos_counts_by_split[split] + clause.mask_by_split[split].astype(np.uint8)
                        for split in split_order
                    }
                    for new_k in sorted({state.k_positive, min(len(new_positive), state.k_positive + 1), len(new_positive)}):
                        next_state = State(
                            new_positive,
                            state.veto_ids,
                            new_k,
                            new_counts,
                            {split: state.veto_mask_by_split[split].copy() for split in split_order},
                            {},
                            clause.clause_id,
                        )
                        key = certificate_key(next_state)
                        if key in seen:
                            continue
                        seen.add(key)
                        next_state.metrics_by_split = evaluate_state(next_state, labels_by_split, split_order)
                        candidates.append(next_state)
            for clause in veto_clauses:
                if clause.clause_id in used:
                    continue
                next_state = State(
                    state.positive_ids,
                    tuple(sorted((*state.veto_ids, clause.clause_id))),
                    state.k_positive,
                    {split: state.pos_counts_by_split[split].copy() for split in split_order},
                    {split: state.veto_mask_by_split[split] & clause.mask_by_split[split] for split in split_order},
                    {},
                    clause.clause_id,
                )
                key = certificate_key(next_state)
                if key in seen:
                    continue
                seen.add(key)
                next_state.metrics_by_split = evaluate_state(next_state, labels_by_split, split_order)
                candidates.append(next_state)
        if not candidates:
            break
        beam = select_diverse_states(candidates, beam_size)
        all_states.extend(beam)
        all_frontier.extend(frontier_rows(beam, depth))
        early_usable = [
            state
            for state in all_states
            if clean(state.metrics_by_split["calibration"])
            and state.metrics_by_split["calibration"]["accepted"] >= MIN_CALIBRATION_ACCEPT
            and clean(state.metrics_by_split.get("validation", {"harmful": 1}))
            and state.metrics_by_split.get("validation", {}).get("beneficial", 0) >= 50
        ]
        if early_usable and depth >= 4:
            break

    usable = [
        state
        for state in all_states
        if clean(state.metrics_by_split["calibration"])
        and state.metrics_by_split["calibration"]["accepted"] >= MIN_CALIBRATION_ACCEPT
    ]
    selected = sorted(usable, key=rank_state)[0] if usable else None
    if not all_frontier:
        all_frontier = frontier_rows(sorted(all_states, key=rank_state)[:beam_size], 1)
    return selected, all_frontier, clause_by_id


def select_diverse_states(states: list[State], limit: int) -> list[State]:
    def by_beneficial(state: State) -> tuple[Any, ...]:
        cal = state.metrics_by_split["calibration"]
        return (
            -cal["beneficial"],
            contamination(cal) / max(1, cal["accepted"]),
            contamination(cal),
            state.size,
        )

    def by_coverage(state: State) -> tuple[Any, ...]:
        cal = state.metrics_by_split["calibration"]
        return (
            -cal["accepted"],
            contamination(cal) / max(1, cal["accepted"]),
            -cal["beneficial"],
            state.size,
        )

    def by_clean_validation(state: State) -> tuple[Any, ...]:
        val = state.metrics_by_split.get("validation", {"accepted": 0, "beneficial": 0})
        return (*rank_state(state), -val.get("beneficial", 0))

    groups = [
        sorted(states, key=rank_state),
        sorted(states, key=by_beneficial),
        sorted(states, key=by_coverage),
        sorted(states, key=by_clean_validation),
    ]
    selected: list[State] = []
    seen: set[tuple[tuple[str, ...], tuple[str, ...], int]] = set()
    cursor = 0
    while len(selected) < limit:
        added = False
        for group in groups:
            if cursor >= len(group):
                continue
            state = group[cursor]
            key = certificate_key(state)
            if key in seen:
                continue
            selected.append(state)
            seen.add(key)
            added = True
            if len(selected) >= limit:
                break
        cursor += 1
        if not added and all(cursor >= len(group) for group in groups):
            break
    return selected


def frontier_rows(states: list[State], depth: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rank, state in enumerate(states[:50], start=1):
        cal = state.metrics_by_split.get("calibration", {})
        val = state.metrics_by_split.get("validation", {})
        rows.append(
            {
                "depth": depth,
                "rank": rank,
                "certificate_size": state.size,
                "k_positive": state.k_positive,
                "positive_clauses": " | ".join(state.positive_ids),
                "veto_clauses": " | ".join(state.veto_ids),
                "calibration_accepted": cal.get("accepted", 0),
                "calibration_beneficial": cal.get("beneficial", 0),
                "calibration_harmful": cal.get("harmful", 0),
                "calibration_no_risk_change": cal.get("no_risk_change", 0),
                "validation_accepted": val.get("accepted", 0),
                "validation_beneficial": val.get("beneficial", 0),
                "validation_harmful": val.get("harmful", 0),
                "validation_no_risk_change": val.get("no_risk_change", 0),
            }
        )
    return rows


def apply_certificate(
    records: list[dict[str, Any]],
    state: State,
    clause_by_id: dict[str, Clause],
    split_name: str = "all",
) -> dict[str, int]:
    labels = np.array([LABEL_CODE.get(record["audit_label"], 0) for record in records], dtype=np.int8)
    pos_count = np.zeros(len(records), dtype=np.uint8)
    for clause_id in state.positive_ids:
        clause = clause_by_id[clause_id]
        pos_count += clause_mask_for_records(clause, records)
    veto = np.ones(len(records), dtype=bool)
    for clause_id in state.veto_ids:
        clause = clause_by_id[clause_id]
        veto &= clause_mask_for_records(clause, records)
    mask = (pos_count >= state.k_positive) & veto
    out = metrics(labels, mask)
    out["split_name"] = split_name
    return out


def clause_mask_for_records(clause: Clause, records: list[dict[str, Any]]) -> np.ndarray:
    values = np.array([record.get(clause.feature) for record in records], dtype=object)
    if clause.direction == "is_true":
        return np.array([bool(value) for value in values], dtype=bool)
    numeric = np.array([to_float(value, 0.0) for value in values], dtype=float)
    assert clause.threshold is not None
    if clause.direction == ">=":
        return numeric >= clause.threshold
    if clause.direction == "<=":
        return numeric <= clause.threshold
    raise ValueError(f"unsupported clause direction: {clause.direction}")


def certificate_rows(name: str, state: State | None, clause_by_id: dict[str, Clause], result_level: str, source: str) -> list[dict[str, Any]]:
    if state is None:
        return [
            {
                "certificate_name": name,
                "source": source,
                "result_level": result_level,
                "k_positive": "",
                "certificate_size": 0,
                "positive_clauses": "",
                "veto_clauses": "",
                "grammar": "accept iff at least k positive clauses pass and all veto clauses pass",
            }
        ]
    return [
        {
            "certificate_name": name,
            "source": source,
            "result_level": result_level,
            "k_positive": state.k_positive,
            "certificate_size": state.size,
            "positive_clauses": " | ".join(describe_clause(clause_by_id[item]) for item in state.positive_ids),
            "veto_clauses": " | ".join(describe_clause(clause_by_id[item]) for item in state.veto_ids),
            "grammar": "accept iff at least k positive clauses pass and all veto clauses pass",
        }
    ]


def describe_clause(clause: Clause) -> str:
    if clause.direction == "is_true":
        return f"{clause.feature} is true"
    return f"{clause.feature} {clause.direction} {clause.threshold:.6g}"


def result_level(bev_full: dict[str, int], heldout: dict[str, int], i2pnet: dict[str, int]) -> str:
    if contamination(bev_full) > 0 or contamination(heldout) > 0:
        return "Fail"
    if bev_full["beneficial"] >= 332 and i2pnet["beneficial"] > 0 and contamination(i2pnet) == 0:
        return "A-level"
    if 250 <= bev_full["beneficial"] <= 331 and i2pnet["beneficial"] > 0 and contamination(i2pnet) == 0:
        return "B-level"
    if 50 <= bev_full["beneficial"] <= 249:
        return "C-level"
    return "Fail"


def comparison_rows(compiled: dict[str, int], stage10_report: dict[str, Any]) -> list[dict[str, Any]]:
    direct = {"accepted": 68_298, "beneficial": 5_229, "harmful": 4_334, "no_risk_change": 58_735}
    frozen_counts = stage10_report.get("accepted_label_counts") or {}
    frozen = {
        "accepted": int(frozen_counts.get("accepted", 0) or 0),
        "beneficial": int(frozen_counts.get("beneficial", 0) or 0),
        "harmful": int(frozen_counts.get("harmful", 0) or 0),
        "no_risk_change": int(frozen_counts.get("no_risk", 0) or 0),
    }
    rows = []
    for policy, derived_by, metric, claim in (
        ("Direct writeback", "none", direct, "risk_baseline"),
        ("Frozen CalibGuard-Rule", "manual certificate", frozen, "stage10_main_anchor"),
        ("Compiled certificate", "Stage21-A constrained search", compiled, "methodization_audit"),
    ):
        rows.append(
            {
                "policy": policy,
                "derived_by": derived_by,
                "accepted": metric["accepted"],
                "beneficial": metric["beneficial"],
                "harmful": metric["harmful"],
                "no_risk_change": metric["no_risk_change"],
                "claim": claim,
            }
        )
    return rows


def i2pnet_rows(compiled: dict[str, int], stage18i_report: dict[str, Any]) -> list[dict[str, Any]]:
    direct = stage18i_report.get("direct_writeback_counts") or {}
    frozen = stage18i_report.get("accepted_counts") or {}
    rows = []
    for protocol, metric, claim in (
        ("I2PNet direct writeback", direct, "risk_baseline"),
        ("I2PNet frozen CalibGuard", frozen, "stage18i_supplement_anchor"),
        ("I2PNet compiled certificate", compiled, "stage21a_transfer_audit"),
    ):
        rows.append(
            {
                "protocol": protocol,
                "pool": int(metric.get("rows", metric.get("accepted", 0)) or 0),
                "accepted": int(metric.get("accepted", metric.get("rows", 0)) or 0),
                "beneficial": int(metric.get("beneficial", 0) or 0),
                "harmful": int(metric.get("harmful", 0) or 0),
                "no_risk_change": int(metric.get("no_risk_change", 0) or 0),
                "claim": claim,
            }
        )
    return rows


def split_audit_rows(records: list[dict[str, Any]], split_assignment: dict[str, str]) -> list[dict[str, Any]]:
    by_split: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_split.setdefault(split_assignment[record["scene_name"]], []).append(record)
    rows = []
    for split in ("calibration", "validation", "heldout"):
        subset = by_split.get(split, [])
        counts = Counter(record["audit_label"] for record in subset)
        scenes = sorted({record["scene_name"] for record in subset})
        rows.append(
            {
                "split": split,
                "scene_count": len(scenes),
                "candidate_rows": len(subset),
                "beneficial": int(counts.get("beneficial", 0)),
                "harmful": int(counts.get("harmful", 0)),
                "no_risk_change": int(counts.get("no_risk_change", 0)),
                "scene_names_sha256": hashlib.sha256("|".join(scenes).encode("utf-8")).hexdigest(),
            }
        )
    return rows


def scene_overlap(split_assignment: dict[str, str]) -> bool:
    split_to_scenes: dict[str, set[str]] = {}
    for scene, split in split_assignment.items():
        split_to_scenes.setdefault(split, set()).add(scene)
    splits = list(split_to_scenes)
    for i, left in enumerate(splits):
        for right in splits[i + 1 :]:
            if split_to_scenes[left] & split_to_scenes[right]:
                return True
    return False


def primitive_csv_rows(records: list[dict[str, Any]], split_assignment: dict[str, str]) -> list[dict[str, Any]]:
    feature_fields = [name for name, _, _ in POSITIVE_FEATURES + RISK_FEATURES] + [name for name, _, _ in BOOLEAN_VETO_FEATURES]
    rows = []
    for record in records:
        row = {
            "candidate_id": record["candidate_id"],
            "source": record["source"],
            "sample_token": record["sample_token"],
            "scene_name": record["scene_name"],
            "scene_split": split_assignment.get(record["scene_name"], "unassigned"),
            "audit_label": record["audit_label"],
        }
        for field in feature_fields:
            row[field] = record.get(field)
        rows.append(row)
    return rows


def write_tex_table(rows: list[dict[str, Any]], level: str) -> None:
    selected = [row for row in rows if row["policy"] in {"Frozen CalibGuard-Rule", "Compiled certificate"}]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Policy & Accept & Ben. & Harm. & No-risk \\",
        r"\midrule",
    ]
    for row in selected:
        lines.append(
            f"{latex_escape(row['policy'])} & {int(row['accepted']):,} & {int(row['beneficial']):,} & "
            f"{int(row['harmful']):,} & {int(row['no_risk_change']):,} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            (
                r"\caption{Stage21-A compiled certificate audit. "
                rf"The compiled certificate is a {latex_escape(level)} methodization audit and does not alter the Stage10 main table.}}"
            ),
            r"\label{tab:stage21a_compiled_certificate}",
            r"\end{table}",
            "",
        ]
    )
    TEX_TABLE.parent.mkdir(parents=True, exist_ok=True)
    TEX_TABLE.write_text("\n".join(lines), encoding="utf-8")


def latex_escape(value: Any) -> str:
    text = str(value)
    for old, new in {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }.items():
        text = text.replace(old, new)
    return text


def write_frontier_figure(rows: list[dict[str, Any]]) -> None:
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{"calibration_beneficial": 0, "calibration_harmful": 0, "calibration_no_risk_change": 0, "validation_beneficial": 0}]
    x = np.array([int(row.get("calibration_beneficial", 0) or 0) for row in rows], dtype=float)
    y = np.array(
        [
            int(row.get("calibration_harmful", 0) or 0) + int(row.get("calibration_no_risk_change", 0) or 0)
            for row in rows
        ],
        dtype=float,
    )
    c = np.array([int(row.get("validation_beneficial", 0) or 0) for row in rows], dtype=float)
    plt.figure(figsize=(4.2, 3.0))
    sc = plt.scatter(x, y, c=c, s=16, cmap="viridis", alpha=0.75, edgecolor="none")
    plt.axhline(0, color="#111111", linewidth=0.8)
    plt.xlabel("Calibration beneficial accepted")
    plt.ylabel("Calibration contamination")
    plt.title("Stage21-A certificate search frontier")
    cb = plt.colorbar(sc)
    cb.set_label("Validation beneficial")
    plt.tight_layout()
    plt.savefig(FRONTIER_FIGURE)
    plt.close()


def markdown_report(report: dict[str, Any]) -> str:
    full = report.get("compiled_full_counts") or {}
    heldout = report.get("compiled_heldout_counts") or {}
    i2pnet = report.get("compiled_i2pnet_counts") or {}
    lines = [
        "# Stage21-A safety certificate compiler audit",
        "",
        "## Judgment",
        "",
        f"- Result level: `{report.get('result_level')}`.",
        f"- BEVCalib full compiled certificate: {full.get('beneficial', 0)} beneficial / {full.get('harmful', 0)} harmful / {full.get('no_risk_change', 0)} no-risk.",
        f"- BEVCalib held-out compiled certificate: {heldout.get('beneficial', 0)} beneficial / {heldout.get('harmful', 0)} harmful / {heldout.get('no_risk_change', 0)} no-risk.",
        f"- I2PNet-natural compiled certificate: {i2pnet.get('beneficial', 0)} beneficial / {i2pnet.get('harmful', 0)} harmful / {i2pnet.get('no_risk_change', 0)} no-risk.",
        "",
        "## Boundary",
        "",
        "- Stage21-A is a methodization audit, not a Stage10 policy update.",
        "- Thresholds are generated from calibration scenes only.",
        "- Offline labels are used for calibration constraints and audit counts, not for policy execution.",
        "- The full BEVCalib pool and I2PNet pool are audit-only after compilation.",
        "- Stage10 main table remains the frozen 332 beneficial / 0 harmful / 0 no-risk result.",
        "",
    ]
    failures = report.get("failures") or []
    if failures:
        lines.extend(["## Failures", "", *(f"- {item}" for item in failures), ""])
    return "\n".join(lines)


def main() -> None:
    failures: list[str] = []
    required = [
        STAGE10_POLICY_TABLE,
        STAGE10_LOCKED_AUDIT,
        STAGE10_LOCKED_REPORT,
        STAGE18I_POLICY_TABLE,
        STAGE18I_REPORT,
        NUSCENES_SAMPLE,
        NUSCENES_SCENE,
    ]
    for path in required:
        if not path.exists():
            failures.append(f"missing input: {rel(path)}")
    if failures:
        raise SystemExit("\n".join(failures))

    sample_to_scene, scene_by_token = load_scene_maps()
    stage10_rows = load_policy_rows(STAGE10_POLICY_TABLE)
    stage18i_rows = load_policy_rows(STAGE18I_POLICY_TABLE)
    if len(stage10_rows) != EXPECTED_STAGE10_ROWS:
        failures.append(f"Stage10 policy rows={len(stage10_rows)}, expected {EXPECTED_STAGE10_ROWS}")
    if len(stage18i_rows) != EXPECTED_STAGE18I_ROWS:
        failures.append(f"Stage18I policy rows={len(stage18i_rows)}, expected {EXPECTED_STAGE18I_ROWS}")

    stage10_records = [primitive_record(row, "BEVCalib-natural", sample_to_scene, scene_by_token) for row in stage10_rows]
    stage18i_records = [primitive_record(row, "I2PNet-natural", sample_to_scene, scene_by_token) for row in stage18i_rows]
    scenes = sorted({record["scene_name"] for record in stage10_records if record["scene_name"] != "missing_scene"})
    split_assignment = split_scenes(scenes)
    overlap = scene_overlap(split_assignment)
    if overlap:
        failures.append("scene split overlap detected")
    if any(record["scene_name"] == "missing_scene" for record in stage10_records):
        failures.append("BEVCalib primitive rows contain missing scenes")

    selected, frontier, clause_by_id = compile_certificate(stage10_records, split_assignment, "BEVCalib-natural")
    if selected is None:
        compiled_full = {"accepted": 0, "beneficial": 0, "harmful": 0, "no_risk_change": 0, "missing": 0, "split_name": "full"}
        compiled_heldout = {"accepted": 0, "beneficial": 0, "harmful": 0, "no_risk_change": 0, "missing": 0, "split_name": "heldout"}
        compiled_i2pnet = {"accepted": 0, "beneficial": 0, "harmful": 0, "no_risk_change": 0, "missing": 0, "split_name": "i2pnet"}
        level = "Fail"
    else:
        compiled_full = apply_certificate(stage10_records, selected, clause_by_id, "full")
        heldout_records = [record for record in stage10_records if split_assignment[record["scene_name"]] == "heldout"]
        compiled_heldout = apply_certificate(heldout_records, selected, clause_by_id, "heldout")
        compiled_i2pnet = apply_certificate(stage18i_records, selected, clause_by_id, "i2pnet")
        level = result_level(compiled_full, compiled_heldout, compiled_i2pnet)

    fold_rows: list[dict[str, Any]] = []
    for fold in range(3):
        fold_assignment = split_scenes_fold(scenes, fold)
        heldout_records = [record for record in stage10_records if fold_assignment[record["scene_name"]] == "heldout"]
        fold_metric = (
            apply_certificate(heldout_records, selected, clause_by_id, f"fold{fold}_heldout")
            if selected is not None
            else {"accepted": 0, "beneficial": 0, "harmful": 0, "no_risk_change": 0, "missing": 0}
        )
        fold_rows.append(
            {
                "split": f"fold{fold}_heldout",
                "scene_count": len({record["scene_name"] for record in heldout_records}),
                "candidate_rows": len(heldout_records),
                **{key: fold_metric.get(key, 0) for key in ("accepted", "beneficial", "harmful", "no_risk_change", "missing")},
                "certificate_found": selected is not None,
                "fold_protocol": "main_compiled_certificate_applied_to_fold_heldout_scenes",
            }
        )

    stage10_report = read_json(STAGE10_LOCKED_REPORT)
    stage18i_report = read_json(STAGE18I_REPORT)
    split_rows = split_audit_rows(stage10_records, split_assignment)
    split_rows.extend(fold_rows)
    comparison = comparison_rows(compiled_full, stage10_report)
    i2pnet = i2pnet_rows(compiled_i2pnet, stage18i_report)
    cert_rows = certificate_rows("stage21a_main", selected, clause_by_id, level, "BEVCalib-natural")

    write_csv(PRIMITIVE_LIBRARY, primitive_csv_rows(stage10_records, split_assignment))
    write_csv(COMPILED_CERTIFICATES, cert_rows)
    write_csv(SCENE_SPLIT_AUDIT, split_rows)
    write_csv(FULL_AUDIT_COMPARISON, comparison)
    write_csv(I2PNET_TRANSFER_AUDIT, i2pnet)
    write_csv(SEARCH_FRONTIER, frontier)
    write_tex_table(comparison, level)
    write_frontier_figure(frontier)

    compiler_feature_names = [name for name, _, _ in POSITIVE_FEATURES + RISK_FEATURES] + [
        name for name, _, _ in BOOLEAN_VETO_FEATURES
    ]
    forbidden_used = sorted(set(compiler_feature_names) & FORBIDDEN_COMPILER_FIELDS)
    stage10_counts = stage10_report.get("accepted_label_counts") or {}
    stage10_main_consistent = {
        "beneficial": int(stage10_counts.get("beneficial", 0) or 0),
        "harmful": int(stage10_counts.get("harmful", 0) or 0),
        "no_risk_change": int(stage10_counts.get("no_risk", 0) or 0),
    } == EXPECTED_STAGE10_ACCEPT
    checks = {
        "policy_changed": False,
        "stage10_main_table_unchanged": True,
        "stage10_main_anchor_consistent": stage10_main_consistent,
        "labels_used_for_policy_execution": False,
        "labels_used_for_calibration_search": True,
        "threshold_retuned": False,
        "full_pool_used_for_compilation": False,
        "scene_split_overlap": overlap,
        "forbidden_leakage_fields_used": forbidden_used,
        "compiler_completed": True,
    }
    if forbidden_used:
        failures.append(f"forbidden compiler fields used: {forbidden_used}")
    if not stage10_main_consistent:
        failures.append("Stage10 main anchor is not 332/0/0 in Stage10.19 report")

    report = {
        "schema_version": "calibguard.stage21a_certificate_compiler.v1",
        "ready": not failures,
        "stage": STAGE,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_level": level,
        "compiler": {
            "grammar": "accept iff at least k positive clauses pass and all selected veto clauses pass",
            "beam_size": BEAM_SIZE,
            "max_certificate_size": MAX_CERTIFICATE_SIZE,
            "positive_clause_search_limit": 1,
            "min_calibration_accept": MIN_CALIBRATION_ACCEPT,
            "scene_split_seed": SEED,
            "split_protocol": "60% calibration / 20% validation / 20% held-out by scene; plus 3-fold scene audit",
            "threshold_source": "calibration split quantile lattice only",
            "compiler_feature_names": compiler_feature_names,
            "forbidden_fields": sorted(FORBIDDEN_COMPILER_FIELDS),
        },
        "selected_certificate": cert_rows[0] if cert_rows else {},
        "compiled_full_counts": compiled_full,
        "compiled_heldout_counts": compiled_heldout,
        "compiled_i2pnet_counts": compiled_i2pnet,
        "scene_split_overlap": overlap,
        "fold_robustness": fold_rows,
        "checks": checks,
        "claim_boundary": {
            "methodization_audit": True,
            "stage10_policy_changed": False,
            "policy_changed": False,
            "threshold_retuned": False,
            "stage10_main_table_unchanged": True,
            "stage21a_accept_merged_into_stage10_main_table": False,
            "labels_used_for_policy_execution": False,
            "labels_used_for_calibration_search": True,
            "full_pool_used_for_compilation": False,
            "heldout_used_for_compilation": False,
            "i2pnet_used_for_compilation": False,
            "stage21b_not_run": True,
            "stage21c_not_run": True,
        },
        "inputs": {rel(path): sha256_file(path) for path in required},
        "outputs": {
            "report": rel(REPORT),
            "primitive_library": rel(PRIMITIVE_LIBRARY),
            "compiled_certificates": rel(COMPILED_CERTIFICATES),
            "scene_split_audit": rel(SCENE_SPLIT_AUDIT),
            "full_audit_comparison": rel(FULL_AUDIT_COMPARISON),
            "i2pnet_transfer_audit": rel(I2PNET_TRANSFER_AUDIT),
            "certificate_search_frontier": rel(SEARCH_FRONTIER),
            "audit_md": rel(AUDIT_MD),
            "tex_table": rel(TEX_TABLE),
            "frontier_figure": rel(FRONTIER_FIGURE),
        },
        "failures": failures,
    }
    write_json(REPORT, report)
    AUDIT_MD.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_MD.write_text(markdown_report(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "result_level": level,
                "compiled_full_counts": compiled_full,
                "compiled_heldout_counts": compiled_heldout,
                "compiled_i2pnet_counts": compiled_i2pnet,
                "failures": failures,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
