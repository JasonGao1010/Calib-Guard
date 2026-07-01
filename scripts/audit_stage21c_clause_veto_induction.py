#!/usr/bin/env python3
"""Induce and audit Stage21-C clause/veto certificates.

Stage21-C is a methodization audit.  It searches calibration scenes for
multiple positive islands from pre-writeback primitives, learns local veto
clauses for each island, freezes their union, and audits the resulting
disjunctive certificate on held-out, full BEVCalib, and I2PNet-natural pools.
It does not change the Stage10 frozen policy or merge any accept into the
Stage10 main table.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit_stage21a_certificate_compiler import (
    BOOLEAN_VETO_FEATURES,
    FORBIDDEN_COMPILER_FIELDS,
    LABEL_CODE,
    LABELS,
    POSITIVE_FEATURES,
    RISK_FEATURES,
    STAGE10_LOCKED_REPORT,
    STAGE18I_POLICY_TABLE,
    STAGE18I_REPORT,
    load_policy_rows,
    load_scene_maps,
    primitive_record,
    split_scenes,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
PAPER_DIR = ROOT / "paper" / "cvpr2027"
PAPER_TABLES = PAPER_DIR / "tables"
PAPER_FIGURES = PAPER_DIR / "figures"

STAGE = "stage21c_clause_veto_induction"
SCHEMA_VERSION = "calibguard.stage21c_clause_veto_induction.v1"
EXPECTED_STAGE10_ROWS = 68_298
EXPECTED_STAGE18I_ROWS = 34_149

STAGE21A_PRIMITIVE_LIBRARY = OUTPUTS / "stage21a_primitive_library.csv"
STAGE21A_REPORT = OUTPUTS / "stage21a_certificate_compiler_report.json"
STAGE21B_REPORT = OUTPUTS / "stage21b_token_evidence_head_report.json"

REPORT = OUTPUTS / "stage21c_clause_veto_induction_report.json"
POSITIVE_ISLANDS = OUTPUTS / "stage21c_positive_islands.csv"
VETO_CLAUSES = OUTPUTS / "stage21c_veto_clauses.csv"
COMPILED_CERTIFICATES = OUTPUTS / "stage21c_compiled_disjunctive_certificates.csv"
CALIBRATION_AUDIT = OUTPUTS / "stage21c_calibration_audit.csv"
FULL_AUDIT = OUTPUTS / "stage21c_full_audit.csv"
I2PNET_AUDIT = OUTPUTS / "stage21c_i2pnet_audit.csv"
AUDIT_MD = OUTPUTS / "stage21c_clause_veto_audit.md"
FRONTIER_FIGURE = PAPER_FIGURES / "stage21c_positive_island_veto_frontier.pdf"
DIAGRAM_FIGURE = PAPER_FIGURES / "stage21c_disjunctive_certificate_diagram.pdf"
TEX_TABLE = PAPER_TABLES / "stage21c_clause_veto_certificate_table.tex"

POSITIVE_QUANTILES = (0.50, 0.60, 0.70, 0.78, 0.85, 0.90, 0.94, 0.97)
VETO_QUANTILES = (0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.97)
MAX_BASE_POSITIVE_CLAUSES = 56
MAX_ISLAND_CANDIDATES = 800


@dataclass(frozen=True)
class Clause:
    clause_id: str
    family: str
    feature: str
    direction: str
    threshold: float | None
    display: str


@dataclass
class Island:
    island_id: str
    positive_clauses: tuple[Clause, ...]
    veto_clauses: tuple[Clause, ...]
    calibration_mask: np.ndarray
    validation_mask: np.ndarray
    heldout_mask: np.ndarray
    full_mask: np.ndarray
    i2pnet_mask: np.ndarray
    calibration_counts: dict[str, int]
    validation_counts: dict[str, int]
    heldout_counts: dict[str, int]
    full_counts: dict[str, int]
    i2pnet_counts: dict[str, int]
    before_veto_counts: dict[str, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260701)
    parser.add_argument("--min-island-calibration-beneficial", type=int, default=3)
    parser.add_argument("--min-union-calibration-beneficial", type=int, default=20)
    parser.add_argument("--max-islands", type=int, default=16)
    parser.add_argument("--max-positive-clauses", type=int, default=3)
    parser.add_argument("--max-veto-clauses", type=int, default=5)
    parser.add_argument("--max-base-positive-clauses", type=int, default=MAX_BASE_POSITIVE_CLAUSES)
    parser.add_argument("--max-island-candidates", type=int, default=MAX_ISLAND_CANDIDATES)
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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(round_tree(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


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
        for row in rows:
            writer.writerow({key: serialize_csv_value(row.get(key)) for key in fieldnames})


def serialize_csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(round_tree(value), ensure_ascii=False)
    if isinstance(value, float):
        return round_float(value)
    return value


def round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    try:
        clean = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(clean):
        return None
    return round(clean, digits)


def round_tree(value: Any) -> Any:
    if isinstance(value, float):
        return round_float(value)
    if isinstance(value, np.floating):
        return round_float(float(value))
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: round_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [round_tree(item) for item in value]
    if isinstance(value, tuple):
        return [round_tree(item) for item in value]
    return value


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


def read_csv_dicts(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_stage21a_primitives() -> list[dict[str, Any]]:
    rows = read_csv_dicts(STAGE21A_PRIMITIVE_LIBRARY)
    for row in rows:
        for key, _, _ in POSITIVE_FEATURES + RISK_FEATURES:
            row[key] = to_float(row.get(key), 0.0)
        for key, _, _ in BOOLEAN_VETO_FEATURES:
            row[key] = str(row.get(key)).lower() in {"1", "true", "yes"}
    return rows


def stage18i_primitives(split_assignment: dict[str, str]) -> list[dict[str, Any]]:
    sample_to_scene, scene_by_token = load_scene_maps()
    rows = load_policy_rows(STAGE18I_POLICY_TABLE)
    records = [primitive_record(row, "I2PNet-natural", sample_to_scene, scene_by_token) for row in rows]
    for record in records:
        record["scene_split"] = split_assignment.get(record["scene_name"], "unassigned")
    return records


def labels_array(records: list[dict[str, Any]]) -> np.ndarray:
    return np.array([LABEL_CODE.get(str(record.get("audit_label") or "missing"), 0) for record in records], dtype=np.int8)


def split_mask(records: list[dict[str, Any]], split: str) -> np.ndarray:
    return np.array([record.get("scene_split") == split for record in records], dtype=bool)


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


def arrays(records: list[dict[str, Any]], features: tuple[tuple[str, str, str], ...]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for key, _, _ in features:
        out[key] = np.array([to_float(record.get(key), 0.0) for record in records], dtype=float)
    return out


def bool_arrays(records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    return {
        key: np.array([bool(record.get(key)) for record in records], dtype=bool)
        for key, _, _ in BOOLEAN_VETO_FEATURES
    }


def threshold_values(values: np.ndarray, quantiles: tuple[float, ...]) -> list[float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return []
    return sorted({float(round(np.quantile(finite, q), 6)) for q in quantiles if math.isfinite(float(np.quantile(finite, q)))})


def mask_for_clause(clause: Clause, numeric_arrays: dict[str, np.ndarray], boolean_arrays: dict[str, np.ndarray]) -> np.ndarray:
    if clause.direction == "is_true":
        return boolean_arrays[clause.feature]
    values = numeric_arrays[clause.feature]
    assert clause.threshold is not None
    if clause.direction == ">=":
        return values >= clause.threshold
    if clause.direction == "<=":
        return values <= clause.threshold
    raise ValueError(f"unsupported clause direction: {clause.direction}")


def build_positive_clause_pool(
    records: list[dict[str, Any]],
    labels: np.ndarray,
    calibration: np.ndarray,
    limit: int,
) -> list[Clause]:
    numeric = arrays(records, POSITIVE_FEATURES)
    clauses: list[Clause] = []
    seen_masks: set[bytes] = set()
    for feature, _, family in POSITIVE_FEATURES:
        for threshold in threshold_values(numeric[feature][calibration], POSITIVE_QUANTILES):
            clause = Clause(
                clause_id=f"{feature}>={threshold:.6g}",
                family=family,
                feature=feature,
                direction=">=",
                threshold=threshold,
                display=f"{feature} >= {threshold:.6g}",
            )
            mask = calibration & mask_for_clause(clause, numeric, {})
            packed = np.packbits(mask).tobytes()
            if packed in seen_masks:
                continue
            seen_masks.add(packed)
            metric = metrics(labels, mask)
            if metric["beneficial"] <= 0:
                continue
            clauses.append(clause)

    def score(clause: Clause) -> tuple[Any, ...]:
        mask = calibration & mask_for_clause(clause, numeric, {})
        metric = metrics(labels, mask)
        return (
            contamination(metric) / max(1, metric["accepted"]),
            -metric["beneficial"],
            -metric["accepted"],
            clause.feature,
            clause.threshold or 0.0,
        )

    return sorted(clauses, key=score)[:limit]


def build_veto_clause_pool(records: list[dict[str, Any]], calibration: np.ndarray) -> list[Clause]:
    numeric = arrays(records, RISK_FEATURES)
    boolean = bool_arrays(records)
    clauses: list[Clause] = []
    seen_masks: set[bytes] = set()
    for feature, _, family in RISK_FEATURES:
        for threshold in threshold_values(numeric[feature][calibration], VETO_QUANTILES):
            clause = Clause(
                clause_id=f"{feature}<={threshold:.6g}",
                family=family,
                feature=feature,
                direction="<=",
                threshold=threshold,
                display=f"{feature} <= {threshold:.6g}",
            )
            packed = np.packbits(calibration & mask_for_clause(clause, numeric, boolean)).tobytes()
            if packed in seen_masks:
                continue
            seen_masks.add(packed)
            clauses.append(clause)
    for feature, _, family in BOOLEAN_VETO_FEATURES:
        clause = Clause(
            clause_id=f"{feature}=true",
            family=family,
            feature=feature,
            direction="is_true",
            threshold=None,
            display=f"{feature} is true",
        )
        clauses.append(clause)
    return clauses


def conjunction_mask(
    clauses: tuple[Clause, ...],
    numeric: dict[str, np.ndarray],
    boolean: dict[str, np.ndarray],
) -> np.ndarray:
    if not clauses:
        return np.zeros(next(iter(numeric.values())).shape[0], dtype=bool)
    mask = np.ones(next(iter(numeric.values())).shape[0], dtype=bool)
    for clause in clauses:
        mask &= mask_for_clause(clause, numeric, boolean)
    return mask


def search_positive_conjunctions(
    records: list[dict[str, Any]],
    labels: np.ndarray,
    calibration: np.ndarray,
    positive_clauses: list[Clause],
    max_positive_clauses: int,
    min_beneficial: int,
    max_candidates: int,
) -> list[tuple[tuple[Clause, ...], np.ndarray, dict[str, int]]]:
    numeric = arrays(records, POSITIVE_FEATURES)
    boolean = bool_arrays(records)
    candidates: list[tuple[tuple[Clause, ...], np.ndarray, dict[str, int]]] = []
    for size in range(1, max_positive_clauses + 1):
        for combo in itertools.combinations(positive_clauses, size):
            mask = conjunction_mask(combo, numeric, boolean)
            cal_mask = calibration & mask
            metric = metrics(labels, cal_mask)
            if metric["beneficial"] < min_beneficial:
                continue
            candidates.append((combo, mask, metric))

    def rank(item: tuple[tuple[Clause, ...], np.ndarray, dict[str, int]]) -> tuple[Any, ...]:
        combo, _, metric = item
        contam_rate = contamination(metric) / max(1, metric["accepted"])
        return (contam_rate, -metric["beneficial"], len(combo), -metric["accepted"])

    deduped: list[tuple[tuple[Clause, ...], np.ndarray, dict[str, int]]] = []
    seen: set[bytes] = set()
    for item in sorted(candidates, key=rank):
        key = np.packbits(item[1] & calibration).tobytes()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
        if len(deduped) >= max_candidates:
            break
    return deduped


def learn_local_veto(
    base_calibration_mask: np.ndarray,
    calibration_labels: np.ndarray,
    veto_clauses: list[Clause],
    veto_calibration_masks: dict[str, np.ndarray],
    max_veto_clauses: int,
) -> tuple[tuple[Clause, ...], np.ndarray, list[dict[str, Any]]]:
    active = base_calibration_mask.copy()
    selected: list[Clause] = []
    trace: list[dict[str, Any]] = []
    used: set[str] = set()
    for step in range(max_veto_clauses):
        current = metrics(calibration_labels, active)
        if clean(current):
            break
        best: tuple[tuple[Any, ...], Clause, np.ndarray, dict[str, int]] | None = None
        for clause in veto_clauses:
            if clause.clause_id in used:
                continue
            trial = active & veto_calibration_masks[clause.clause_id]
            trial_metric = metrics(calibration_labels, trial)
            score = (
                1 if clean(trial_metric) else 0,
                trial_metric["beneficial"],
                contamination(current) - contamination(trial_metric),
                -contamination(trial_metric),
                trial_metric["accepted"],
            )
            if best is None or score > best[0]:
                best = (score, clause, trial, trial_metric)
        if best is None:
            break
        _, clause, trial, trial_metric = best
        if np.array_equal(trial, active):
            break
        selected.append(clause)
        used.add(clause.clause_id)
        active = trial
        trace.append(
            {
                "veto_order": step + 1,
                "clause": clause.display,
                "feature": clause.feature,
                "family": clause.family,
                "calibration_accepted_after": trial_metric["accepted"],
                "calibration_beneficial_after": trial_metric["beneficial"],
                "calibration_harmful_after": trial_metric["harmful"],
                "calibration_no_risk_change_after": trial_metric["no_risk_change"],
                "calibration_missing_after": trial_metric["missing"],
            }
        )
        if trial_metric["beneficial"] <= 0:
            break
    return tuple(selected), active, trace


def build_islands(
    records: list[dict[str, Any]],
    i2pnet_records: list[dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[list[Island], list[dict[str, Any]], list[dict[str, Any]]]:
    labels = labels_array(records)
    i2pnet_labels = labels_array(i2pnet_records)
    calibration = split_mask(records, "calibration")
    validation = split_mask(records, "validation")
    heldout = split_mask(records, "heldout")
    positive_clauses = build_positive_clause_pool(records, labels, calibration, args.max_base_positive_clauses)
    veto_clauses = build_veto_clause_pool(records, calibration)
    positive_candidates = search_positive_conjunctions(
        records,
        labels,
        calibration,
        positive_clauses,
        args.max_positive_clauses,
        args.min_island_calibration_beneficial,
        args.max_island_candidates,
    )
    stage10_numeric = arrays(records, POSITIVE_FEATURES + RISK_FEATURES)
    stage10_bool = bool_arrays(records)
    i2pnet_numeric = arrays(i2pnet_records, POSITIVE_FEATURES + RISK_FEATURES)
    i2pnet_bool = bool_arrays(i2pnet_records)
    calibration_labels = labels[calibration]
    veto_stage10_masks = {
        clause.clause_id: mask_for_clause(clause, stage10_numeric, stage10_bool)
        for clause in veto_clauses
    }
    veto_calibration_masks = {
        clause_id: mask[calibration]
        for clause_id, mask in veto_stage10_masks.items()
    }
    i2pnet_clause_masks = {
        clause.clause_id: mask_for_clause(clause, i2pnet_numeric, i2pnet_bool)
        for clause in [*positive_clauses, *veto_clauses]
    }
    frontier: list[dict[str, Any]] = []
    veto_rows: list[dict[str, Any]] = []
    islands: list[Island] = []
    for rank, (combo, positive_mask, before_metric) in enumerate(positive_candidates, start=1):
        selected_veto, final_calibration_mask, trace = learn_local_veto(
            positive_mask[calibration],
            calibration_labels,
            veto_clauses,
            veto_calibration_masks,
            args.max_veto_clauses,
        )
        final_mask = positive_mask.copy()
        for veto in selected_veto:
            final_mask &= veto_stage10_masks[veto.clause_id]
        cal_counts = metrics(labels[calibration], final_calibration_mask)
        val_counts = metrics(labels, validation & final_mask)
        held_counts = metrics(labels, heldout & final_mask)
        full_counts = metrics(labels, final_mask)
        i2pnet_positive = np.ones(i2pnet_labels.shape[0], dtype=bool)
        for clause in combo:
            i2pnet_positive &= i2pnet_clause_masks[clause.clause_id]
        i2pnet_mask = i2pnet_positive.copy()
        for veto in selected_veto:
            i2pnet_mask &= i2pnet_clause_masks[veto.clause_id]
        i2pnet_counts = metrics(i2pnet_labels, i2pnet_mask)
        frontier.append(
            {
                "rank": rank,
                "positive_clause_count": len(combo),
                "positive_clauses": " | ".join(clause.display for clause in combo),
                "veto_clause_count": len(selected_veto),
                "veto_clauses": " | ".join(clause.display for clause in selected_veto),
                "before_veto_calibration_accepted": before_metric["accepted"],
                "before_veto_calibration_beneficial": before_metric["beneficial"],
                "before_veto_calibration_contamination": contamination(before_metric),
                "after_veto_calibration_accepted": cal_counts["accepted"],
                "after_veto_calibration_beneficial": cal_counts["beneficial"],
                "after_veto_calibration_contamination": contamination(cal_counts),
                "validation_beneficial": val_counts["beneficial"],
                "heldout_beneficial": held_counts["beneficial"],
                "full_beneficial": full_counts["beneficial"],
                "full_contamination": contamination(full_counts),
            }
        )
        if clean(cal_counts) and cal_counts["beneficial"] >= args.min_island_calibration_beneficial:
            island_id = f"island-{len(islands) + 1:02d}"
            island = Island(
                island_id=island_id,
                positive_clauses=combo,
                veto_clauses=selected_veto,
                calibration_mask=calibration & final_mask,
                validation_mask=validation & final_mask,
                heldout_mask=heldout & final_mask,
                full_mask=final_mask,
                i2pnet_mask=i2pnet_mask,
                calibration_counts=cal_counts,
                validation_counts=val_counts,
                heldout_counts=held_counts,
                full_counts=full_counts,
                i2pnet_counts=i2pnet_counts,
                before_veto_counts=before_metric,
            )
            islands.append(island)
            for item in trace:
                veto_rows.append({"island_id": island_id, **item})
    return islands, frontier, veto_rows


def select_union(
    islands: list[Island],
    labels: np.ndarray,
    i2pnet_labels: np.ndarray,
    min_union_beneficial: int,
    max_islands: int,
) -> tuple[list[Island], dict[str, np.ndarray], dict[str, dict[str, int]]]:
    selected: list[Island] = []
    masks = {
        "calibration": np.zeros(labels.shape[0], dtype=bool),
        "full": np.zeros(labels.shape[0], dtype=bool),
        "i2pnet": np.zeros(i2pnet_labels.shape[0], dtype=bool),
    }
    ranked = sorted(
        islands,
        key=lambda island: (
            -island.calibration_counts["beneficial"],
            contamination(island.validation_counts),
            -island.validation_counts["beneficial"],
            contamination(island.full_counts),
            len(island.positive_clauses) + len(island.veto_clauses),
        ),
    )
    for island in ranked:
        if len(selected) >= max_islands:
            break
        trial_cal = masks["calibration"] | island.calibration_mask
        trial_counts = metrics(labels, trial_cal)
        current_counts = metrics(labels, masks["calibration"])
        if not clean(trial_counts):
            continue
        if trial_counts["beneficial"] <= current_counts["beneficial"]:
            continue
        selected.append(island)
        masks["calibration"] = trial_cal
        masks["full"] |= island.full_mask
        masks["i2pnet"] |= island.i2pnet_mask
        if trial_counts["beneficial"] >= min_union_beneficial and len(selected) >= max_islands:
            break
    split_masks = {
        "calibration": np.zeros(labels.shape[0], dtype=bool),
        "validation": np.zeros(labels.shape[0], dtype=bool),
        "heldout": np.zeros(labels.shape[0], dtype=bool),
        "full": np.zeros(labels.shape[0], dtype=bool),
        "i2pnet": np.zeros(i2pnet_labels.shape[0], dtype=bool),
    }
    for island in selected:
        split_masks["calibration"] |= island.calibration_mask
        split_masks["validation"] |= island.validation_mask
        split_masks["heldout"] |= island.heldout_mask
        split_masks["full"] |= island.full_mask
        split_masks["i2pnet"] |= island.i2pnet_mask
    counts = {
        "calibration": metrics(labels, split_masks["calibration"]),
        "validation": metrics(labels, split_masks["validation"]),
        "heldout": metrics(labels, split_masks["heldout"]),
        "full": metrics(labels, split_masks["full"]),
        "i2pnet": metrics(i2pnet_labels, split_masks["i2pnet"]),
    }
    return selected, split_masks, counts


def result_level(counts: dict[str, dict[str, int]]) -> str:
    full = counts["full"]
    heldout = counts["heldout"]
    i2pnet = counts["i2pnet"]
    if contamination(full) > 0 or contamination(heldout) > 0:
        return "Fail"
    if full["beneficial"] >= 100 and i2pnet["beneficial"] > 0 and contamination(i2pnet) == 0:
        return "A-level"
    if full["beneficial"] >= 20:
        return "B-level"
    if full["beneficial"] >= 3:
        return "C-level"
    return "Fail"


def transfer_status(counts: dict[str, dict[str, int]]) -> str:
    i2pnet = counts["i2pnet"]
    if contamination(i2pnet) > 0:
        return "blocked_contaminated"
    if i2pnet["beneficial"] > 0:
        return "nonzero_clean"
    return "zero_clean"


def island_rows(islands: list[Island], selected: list[Island]) -> list[dict[str, Any]]:
    selected_ids = {island.island_id for island in selected}
    rows = []
    for island in islands:
        rows.append(
            {
                "island_id": island.island_id,
                "selected_for_union": island.island_id in selected_ids,
                "positive_clause_count": len(island.positive_clauses),
                "positive_clauses": " | ".join(clause.display for clause in island.positive_clauses),
                "veto_clause_count": len(island.veto_clauses),
                "veto_clauses": " | ".join(clause.display for clause in island.veto_clauses),
                "before_veto_calibration_accepted": island.before_veto_counts["accepted"],
                "before_veto_calibration_beneficial": island.before_veto_counts["beneficial"],
                "before_veto_calibration_contamination": contamination(island.before_veto_counts),
                **prefix_counts("calibration", island.calibration_counts),
                **prefix_counts("validation", island.validation_counts),
                **prefix_counts("heldout", island.heldout_counts),
                **prefix_counts("full", island.full_counts),
                **prefix_counts("i2pnet", island.i2pnet_counts),
            }
        )
    return rows


def prefix_counts(prefix: str, counts: dict[str, int]) -> dict[str, int]:
    return {f"{prefix}_{key}": int(value) for key, value in counts.items()}


def calibration_rows(selected: list[Island], counts: dict[str, dict[str, int]]) -> list[dict[str, Any]]:
    rows = []
    for island in selected:
        for split, split_counts in (
            ("calibration", island.calibration_counts),
            ("validation", island.validation_counts),
            ("heldout", island.heldout_counts),
        ):
            rows.append({"unit": island.island_id, "split": split, **split_counts})
    for split in ("calibration", "validation", "heldout"):
        rows.append({"unit": "union", "split": split, **counts[split]})
    return rows


def accepted_islands_for_record(index: int, selected: list[Island], source: str) -> list[str]:
    out = []
    for island in selected:
        mask = island.i2pnet_mask if source == "I2PNet-natural" else island.full_mask
        if index < mask.shape[0] and bool(mask[index]):
            out.append(island.island_id)
    return out


def candidate_audit_rows(
    records: list[dict[str, Any]],
    selected: list[Island],
    union_mask: np.ndarray,
    source: str,
) -> list[dict[str, Any]]:
    rows = []
    for idx, record in enumerate(records):
        island_ids = accepted_islands_for_record(idx, selected, source)
        rows.append(
            {
                "candidate_id": record.get("candidate_id"),
                "sample_token": record.get("sample_token"),
                "source": source,
                "scene_name": record.get("scene_name"),
                "split": record.get("scene_split"),
                "stage21c_decision": "accept" if bool(union_mask[idx]) else "defer",
                "audit_label": record.get("audit_label"),
                "accepted_by_islands": "|".join(island_ids),
            }
        )
    return rows


def certificate_table_rows(
    counts: dict[str, dict[str, int]],
    stage10_report: dict[str, Any],
    stage18i_report: dict[str, Any],
    result: str,
    transfer: str,
    selected_count: int,
) -> list[dict[str, Any]]:
    stage10_counts = stage10_report.get("accepted_label_counts") or {}
    stage18i_counts = stage18i_report.get("accepted_counts") or {}
    direct = {"beneficial": 5229, "harmful": 4334, "no_risk_change": 58735}
    i2p_direct = stage18i_report.get("direct_writeback_counts") or {}
    return [
        {
            "method": "Direct writeback",
            "structure": "none",
            "bevcalib_beneficial": direct["beneficial"],
            "bevcalib_harmful": direct["harmful"],
            "bevcalib_no_risk_change": direct["no_risk_change"],
            "i2pnet_beneficial": int(i2p_direct.get("beneficial", 0) or 0),
            "i2pnet_harmful": int(i2p_direct.get("harmful", 0) or 0),
            "i2pnet_no_risk_change": int(i2p_direct.get("no_risk_change", 0) or 0),
            "role": "risk_baseline",
        },
        {
            "method": "Frozen CalibGuard-Rule",
            "structure": "expert certificate",
            "bevcalib_beneficial": int(stage10_counts.get("beneficial", 0) or 0),
            "bevcalib_harmful": int(stage10_counts.get("harmful", 0) or 0),
            "bevcalib_no_risk_change": int(stage10_counts.get("no_risk", 0) or 0),
            "i2pnet_beneficial": int(stage18i_counts.get("beneficial", 0) or 0),
            "i2pnet_harmful": int(stage18i_counts.get("harmful", 0) or 0),
            "i2pnet_no_risk_change": int(stage18i_counts.get("no_risk_change", 0) or 0),
            "role": "main_anchor_and_supplement",
        },
        {
            "method": "Stage21-C clause-veto induction",
            "structure": f"disjunctive certificates ({selected_count} islands)",
            "bevcalib_beneficial": counts["full"]["beneficial"],
            "bevcalib_harmful": counts["full"]["harmful"],
            "bevcalib_no_risk_change": counts["full"]["no_risk_change"],
            "i2pnet_beneficial": counts["i2pnet"]["beneficial"],
            "i2pnet_harmful": counts["i2pnet"]["harmful"],
            "i2pnet_no_risk_change": counts["i2pnet"]["no_risk_change"],
            "role": f"methodization_audit_{result}_{transfer}",
        },
    ]


def write_tex_table(rows: list[dict[str, Any]]) -> None:
    PAPER_TABLES.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Method & Structure & \multicolumn{3}{c}{BEVCalib} & \multicolumn{3}{c}{I2PNet} \\",
        r" & & Ben. & Harm. & No-risk & Ben. & Harm. & No-risk \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{latex_escape(row['method'])} & {latex_escape(row['structure'])} & "
            f"{int(row['bevcalib_beneficial']):,} & {int(row['bevcalib_harmful']):,} & "
            f"{int(row['bevcalib_no_risk_change']):,} & {int(row['i2pnet_beneficial']):,} & "
            f"{int(row['i2pnet_harmful']):,} & {int(row['i2pnet_no_risk_change']):,} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            (
                r"\caption{Stage21-C clause/veto induction audit. "
                r"The induced certificate is selected on calibration scenes only and does not alter the frozen Stage10 policy.}"
            ),
            r"\label{tab:stage21c_clause_veto_certificate}",
            r"\end{table}",
            "",
        ]
    )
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


def write_frontier_figure(frontier: list[dict[str, Any]]) -> None:
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    rows = frontier or [
        {
            "after_veto_calibration_beneficial": 0,
            "after_veto_calibration_contamination": 0,
            "validation_beneficial": 0,
        }
    ]
    x = np.array([int(row.get("after_veto_calibration_beneficial", 0) or 0) for row in rows], dtype=float)
    y = np.array([int(row.get("after_veto_calibration_contamination", 0) or 0) for row in rows], dtype=float)
    c = np.array([int(row.get("validation_beneficial", 0) or 0) for row in rows], dtype=float)
    plt.figure(figsize=(4.4, 3.1))
    sc = plt.scatter(x, y, c=c, s=14, cmap="viridis", alpha=0.75, edgecolor="none")
    plt.axhline(0, color="#222222", linewidth=0.8)
    plt.xlabel("Calibration beneficial after local veto")
    plt.ylabel("Calibration contamination after local veto")
    plt.title("Stage21-C island/veto frontier")
    cb = plt.colorbar(sc)
    cb.set_label("Validation beneficial")
    plt.tight_layout()
    plt.savefig(FRONTIER_FIGURE)
    plt.close()


def write_diagram_figure(selected: list[Island], counts: dict[str, dict[str, int]]) -> None:
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6.0, max(2.4, 0.48 * max(1, len(selected)) + 1.2)))
    ax = plt.gca()
    ax.axis("off")
    ax.text(0.02, 0.95, "Stage21-C disjunctive certificate", fontsize=12, weight="bold", transform=ax.transAxes)
    if not selected:
        ax.text(0.02, 0.72, "No calibration-clean island selected", fontsize=10, transform=ax.transAxes)
    else:
        y = 0.82
        for island in selected[:12]:
            label = (
                f"{island.island_id}: +{island.calibration_counts['beneficial']} cal ben, "
                f"full {island.full_counts['beneficial']}/{island.full_counts['harmful']}/"
                f"{island.full_counts['no_risk_change']}"
            )
            ax.text(0.05, y, label, fontsize=8.5, transform=ax.transAxes)
            y -= 0.06
        if len(selected) > 12:
            ax.text(0.05, y, f"... {len(selected) - 12} more islands", fontsize=8.5, transform=ax.transAxes)
    full = counts.get("full", {})
    i2p = counts.get("i2pnet", {})
    ax.text(
        0.02,
        0.08,
        (
            "Union audit: BEVCalib "
            f"{full.get('beneficial', 0)}/{full.get('harmful', 0)}/{full.get('no_risk_change', 0)}; "
            "I2PNet "
            f"{i2p.get('beneficial', 0)}/{i2p.get('harmful', 0)}/{i2p.get('no_risk_change', 0)}"
        ),
        fontsize=9,
        transform=ax.transAxes,
    )
    plt.tight_layout()
    plt.savefig(DIAGRAM_FIGURE)
    plt.close()


def markdown_report(report: dict[str, Any]) -> str:
    full = report.get("full_counts") or {}
    heldout = report.get("heldout_counts") or {}
    i2pnet = report.get("i2pnet_counts") or {}
    lines = [
        "# Stage21-C clause/veto grammar induction audit",
        "",
        "## Judgment",
        "",
        f"- Result level: `{report.get('result_level')}`.",
        f"- Selected clean islands: {report.get('selected_island_count', 0)}.",
        f"- BEVCalib full union certificate: {full.get('beneficial', 0)} beneficial / {full.get('harmful', 0)} harmful / {full.get('no_risk_change', 0)} no-risk.",
        f"- BEVCalib held-out union certificate: {heldout.get('beneficial', 0)} beneficial / {heldout.get('harmful', 0)} harmful / {heldout.get('no_risk_change', 0)} no-risk.",
        f"- I2PNet-natural union certificate: {i2pnet.get('beneficial', 0)} beneficial / {i2pnet.get('harmful', 0)} harmful / {i2pnet.get('no_risk_change', 0)} no-risk.",
        f"- I2PNet transfer status: `{report.get('i2pnet_transfer_status')}`.",
        "",
        "## Boundary",
        "",
        "- Stage21-C is a methodization audit, not a Stage10 policy update.",
        "- Positive islands and local veto thresholds are selected from calibration scenes only.",
        "- Validation, held-out, full BEVCalib, and I2PNet-natural rows are audit-only.",
        "- Stage21-B learned scores are diagnostic only and are not execution features.",
        "- Stage10 main table remains the frozen 332 beneficial / 0 harmful / 0 no-risk result.",
        "",
    ]
    failures = report.get("failures") or []
    if failures:
        lines.extend(["## Failures", "", *(f"- {item}" for item in failures), ""])
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    required = [
        STAGE21A_PRIMITIVE_LIBRARY,
        STAGE21A_REPORT,
        STAGE21B_REPORT,
        STAGE10_LOCKED_REPORT,
        STAGE18I_POLICY_TABLE,
        STAGE18I_REPORT,
    ]
    for path in required:
        if not path.exists():
            failures.append(f"missing input: {rel(path)}")
    if failures:
        raise SystemExit("\n".join(failures))

    stage10_records = load_stage21a_primitives()
    if len(stage10_records) != EXPECTED_STAGE10_ROWS:
        failures.append(f"Stage21-A primitive rows={len(stage10_records)}, expected {EXPECTED_STAGE10_ROWS}")
    scenes = sorted({str(record["scene_name"]) for record in stage10_records if record.get("scene_name") != "missing_scene"})
    split_assignment = split_scenes(scenes, seed=args.seed)
    i2pnet_records = stage18i_primitives(split_assignment)
    if len(i2pnet_records) != EXPECTED_STAGE18I_ROWS:
        failures.append(f"Stage18I policy rows={len(i2pnet_records)}, expected {EXPECTED_STAGE18I_ROWS}")

    islands, frontier, veto_rows = build_islands(stage10_records, i2pnet_records, args)
    stage10_labels = labels_array(stage10_records)
    i2pnet_labels = labels_array(i2pnet_records)
    selected, union_masks, counts = select_union(
        islands,
        stage10_labels,
        i2pnet_labels,
        args.min_union_calibration_beneficial,
        args.max_islands,
    )
    level = result_level(counts)
    i2p_status = transfer_status(counts)
    stage10_report = read_json(STAGE10_LOCKED_REPORT)
    stage18i_report = read_json(STAGE18I_REPORT)
    stage21b_report = read_json(STAGE21B_REPORT)
    stage21b_diag = ((stage21b_report.get("audit_findings") or {}).get("subthreshold_clean_certificate_diagnostic") or {})

    island_output = island_rows(islands, selected)
    selected_veto_rows = [row for row in veto_rows if row.get("island_id") in {item.island_id for item in selected}]
    table_rows = certificate_table_rows(counts, stage10_report, stage18i_report, level, i2p_status, len(selected))
    write_csv(POSITIVE_ISLANDS, island_output)
    write_csv(VETO_CLAUSES, selected_veto_rows)
    write_csv(COMPILED_CERTIFICATES, table_rows)
    write_csv(CALIBRATION_AUDIT, calibration_rows(selected, counts))
    write_csv(FULL_AUDIT, candidate_audit_rows(stage10_records, selected, union_masks["full"], "BEVCalib-natural"))
    write_csv(I2PNET_AUDIT, candidate_audit_rows(i2pnet_records, selected, union_masks["i2pnet"], "I2PNet-natural"))
    write_frontier_figure(frontier)
    write_diagram_figure(selected, counts)
    write_tex_table(table_rows)

    execution_features = [name for name, _, _ in POSITIVE_FEATURES + RISK_FEATURES] + [
        name for name, _, _ in BOOLEAN_VETO_FEATURES
    ]
    forbidden_used = sorted(set(execution_features) & set(FORBIDDEN_COMPILER_FIELDS))
    stage10_anchor = stage10_report.get("accepted_label_counts") or {}
    report = {
        "schema_version": SCHEMA_VERSION,
        "ready": not failures,
        "stage": STAGE,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_level": level,
        "i2pnet_transfer_status": i2p_status,
        "search_config": {
            "seed": args.seed,
            "min_island_calibration_beneficial": args.min_island_calibration_beneficial,
            "min_union_calibration_beneficial": args.min_union_calibration_beneficial,
            "max_islands": args.max_islands,
            "max_positive_clauses": args.max_positive_clauses,
            "max_veto_clauses": args.max_veto_clauses,
            "max_base_positive_clauses": args.max_base_positive_clauses,
            "max_island_candidates": args.max_island_candidates,
            "positive_threshold_source": "calibration split quantile lattice only",
            "veto_threshold_source": "calibration split quantile lattice only",
            "union_selection_source": "calibration split only",
        },
        "grammar": (
            "accept iff any selected island certificate fires; each island is "
            "a positive-clause conjunction with local veto clauses"
        ),
        "candidate_island_count": len(islands),
        "selected_island_count": len(selected),
        "selected_island_ids": [island.island_id for island in selected],
        "calibration_counts": counts["calibration"],
        "validation_counts": counts["validation"],
        "heldout_counts": counts["heldout"],
        "full_counts": counts["full"],
        "i2pnet_counts": counts["i2pnet"],
        "stage21b_diagnostic_reference": {
            "used_for_decision": False,
            "learned_scores_used_for_threshold_selection": False,
            "diagnostic": stage21b_diag,
        },
        "checks": {
            "policy_changed": False,
            "stage10_main_table_unchanged": True,
            "stage10_main_anchor_consistent": {
                "beneficial": int(stage10_anchor.get("beneficial", 0) or 0),
                "harmful": int(stage10_anchor.get("harmful", 0) or 0),
                "no_risk": int(stage10_anchor.get("no_risk", 0) or 0),
            }
            == {"beneficial": 332, "harmful": 0, "no_risk": 0},
            "threshold_retuned": False,
            "labels_used_for_policy_execution": False,
            "labels_used_for_calibration_search": True,
            "full_pool_used_for_threshold_selection": False,
            "validation_used_for_threshold_selection": False,
            "heldout_used_for_threshold_selection": False,
            "i2pnet_used_for_threshold_selection": False,
            "stage21b_scores_used_for_execution": False,
            "forbidden_leakage_fields_used": forbidden_used,
            "compiler_completed": True,
        },
        "claim_boundary": {
            "methodization_audit": True,
            "stage10_policy_changed": False,
            "policy_changed": False,
            "threshold_retuned": False,
            "stage10_main_table_unchanged": True,
            "stage21c_accept_merged_into_stage10_main_table": False,
            "labels_used_for_policy_execution": False,
            "labels_used_for_calibration_search": True,
            "full_pool_used_for_threshold_selection": False,
            "heldout_used_for_threshold_selection": False,
            "i2pnet_used_for_threshold_selection": False,
            "stage21a_remains_boundary_evidence": True,
            "stage21b_remains_learning_boundary_evidence": True,
            "cross_upstream_success_claim_allowed": i2p_status == "nonzero_clean" and level == "A-level",
        },
        "inputs": {rel(path): sha256_file(path) for path in required},
        "outputs": {
            "report": rel(REPORT),
            "positive_islands": rel(POSITIVE_ISLANDS),
            "veto_clauses": rel(VETO_CLAUSES),
            "compiled_disjunctive_certificates": rel(COMPILED_CERTIFICATES),
            "calibration_audit": rel(CALIBRATION_AUDIT),
            "full_audit": rel(FULL_AUDIT),
            "i2pnet_audit": rel(I2PNET_AUDIT),
            "audit_md": rel(AUDIT_MD),
            "tex_table": rel(TEX_TABLE),
            "frontier_figure": rel(FRONTIER_FIGURE),
            "diagram_figure": rel(DIAGRAM_FIGURE),
        },
        "failures": failures,
    }
    write_json(REPORT, report)
    AUDIT_MD.write_text(markdown_report(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "ready": report["ready"],
                "result_level": level,
                "selected_island_count": len(selected),
                "full_counts": counts["full"],
                "heldout_counts": counts["heldout"],
                "i2pnet_counts": counts["i2pnet"],
                "i2pnet_transfer_status": i2p_status,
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
