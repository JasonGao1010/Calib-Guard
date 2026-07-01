#!/usr/bin/env python3
"""Stage21-E bounded full-resolution / full-point compression-gap pilot.

This is an audit-only diagnostic.  It builds a fixed near-boundary subset,
extracts richer image and point features from pre-writeback inputs, and
compares diagnostic rankings.  It does not change the Stage10 frozen policy,
tune a deployment threshold, or create new accept rows.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pickle
import random
import sys
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import generate_stage9_v4_multisweep_3d_occupancy_evidence as v4_gen  # noqa: E402
import generate_stage9_v5_2_dense_correspondence_tokens as v52_gen  # noqa: E402
import run_target_semantic_temporal_evidence as temporal  # noqa: E402


OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
NUSCENES_META = NUSCENES_ROOT / "v1.0-trainval"

STAGE = "stage21e_bounded_fullres_fullpoint_pilot"
SCHEMA_VERSION = "calibguard.stage21e_bounded_fullres_fullpoint_pilot.v1"
EXPECTED_STAGE10_ROWS = 68_298
EXPECTED_STAGE10_ACCEPT = {"beneficial": 332, "harmful": 0, "no_risk_change": 0}

STAGE10_LOCK_REPORT = OUTPUTS / "stage10_19_final_locked_full_audit_report.json"
STAGE10_LOCKED_CANDIDATES = OUTPUTS / "stage10_19_final_locked_candidate_audit.jsonl"
STAGE10_POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
STAGE10_23_REPORT = OUTPUTS / "stage10_23_defer_boundary_report.json"
STAGE10_23_NEAREST = OUTPUTS / "stage10_23_nearest_neighbor_ambiguity.csv"
STAGE21B_REPORT = OUTPUTS / "stage21b_token_evidence_head_report.json"
STAGE21B_TOKEN_MANIFEST = OUTPUTS / "stage21b_token_manifest.jsonl"
STAGE21C_REPORT = OUTPUTS / "stage21c_clause_veto_induction_report.json"
STAGE21C_FULL_AUDIT = OUTPUTS / "stage21c_full_audit.csv"
STAGE21C_I2PNET_AUDIT = OUTPUTS / "stage21c_i2pnet_audit.csv"
STAGE21D_REPORT = OUTPUTS / "stage21d_evidence_utilization_report.json"
STAGE18I_REPORT = OUTPUTS / "stage18i_i2pnet_natural_transfer_report.json"
STAGE18I_POLICY_TABLE = OUTPUTS / "stage18i_i2pnet_natural_frozen_policy_table.json"

STAGE10_DENSE_TOKEN_SET = OUTPUTS / "stage10_12_full_68298_v5_3_dense_token_set_dataset.jsonl"
STAGE18I_DENSE_TOKEN_SET = OUTPUTS / "stage18i_i2pnet_natural_v5_3_dense_token_set_dataset.jsonl"
STAGE10_V5_FULL_SENSOR = OUTPUTS / "stage10_12_full_68298_v5_full_sensor.jsonl"
STAGE18I_V5_FULL_SENSOR = OUTPUTS / "stage18i_i2pnet_natural_v5_full_sensor.jsonl"
STAGE10_V3_RAW = OUTPUTS / "stage10_12_full_68298_v3_raw_geometric.jsonl"
STAGE18I_V3_RAW = OUTPUTS / "stage18i_i2pnet_natural_v3_raw_geometric.jsonl"
STAGE10_V4_MULTISWEEP = OUTPUTS / "stage10_12_full_68298_v4_multisweep_3d_occupancy.jsonl"
STAGE18I_V4_MULTISWEEP = OUTPUTS / "stage18i_i2pnet_natural_v4_multisweep_3d_occupancy.jsonl"
STAGE10_MULTICAM_CACHE = OUTPUTS / "stage10_12_full_68298_multicam_semantic_cache.jsonl"
STAGE18I_MULTICAM_CACHE = OUTPUTS / "stage18i_i2pnet_natural_multicam_semantic_cache.jsonl"

BEVCALIB_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
I2PNET_NATURAL_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "i2pnet_natural_candidates_nuscenes_trainval.jsonl"
TRAIN_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"
VAL_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"
NUSCENES_SAMPLE = NUSCENES_META / "sample.json"
NUSCENES_SCENE = NUSCENES_META / "scene.json"

LABELS = ("beneficial", "harmful", "no_risk_change")
VERSIONS = ("current", "full_res_image", "full_point", "full_res+full_point")
K_VALUES = (10, 20, 50, 100, 200)
NONFRONT_CAMERAS = ("CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
SUPPORT_CODES = {v52_gen.GROUP_TO_CODE["target"], v52_gen.GROUP_TO_CODE["structure"]}


@dataclass
class Paths:
    subset_csv: Path
    subset_jsonl: Path
    features: Path
    scores: Path
    topk: Path
    report: Path
    audit_md: Path


@dataclass
class Ranker:
    version: str
    l2: float
    feature_names: list[str]
    mean: np.ndarray
    std: np.ndarray
    weights: np.ndarray
    bias: float
    validation_score: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260701)
    parser.add_argument("--subset-min", type=int, default=2000)
    parser.add_argument("--subset-max", type=int, default=3000)
    parser.add_argument("--output-prefix", default="stage21e")
    parser.add_argument("--max-rows", type=int, default=0, help="0 means use the bounded full subset")
    parser.add_argument("--dataroot", type=Path, default=NUSCENES_ROOT)
    parser.add_argument("--max-sweeps", type=int, default=10)
    parser.add_argument("--max-points-per-sweep", type=int, default=1600)
    parser.add_argument("--cache-samples", type=int, default=256)
    parser.add_argument("--cache-images", type=int, default=8)
    parser.add_argument("--semantic-model", default=temporal.DEFAULT_SEMANTIC_MODEL)
    parser.add_argument("--semantic-model-dir", type=Path, default=temporal.DEFAULT_SEMANTIC_MODEL_DIR)
    parser.add_argument("--semantic-cache-dir", type=Path, default=temporal.DEFAULT_SEMANTIC_CACHE_DIR)
    parser.add_argument("--semantic-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--semantic-local-files-only", dest="semantic_local_files_only", action="store_true", default=True)
    parser.add_argument("--semantic-allow-remote", dest="semantic_local_files_only", action="store_false")
    parser.add_argument("--disable-semantic-cache", action="store_true", default=False)
    parser.add_argument(
        "--semantic-recompute-limit",
        type=int,
        default=0,
        help="Maximum missing CAM_FRONT semantic caches to recompute inside this bounded pilot.",
    )
    return parser.parse_args()


def artifact_paths(prefix: str) -> Paths:
    return Paths(
        subset_csv=OUTPUTS / f"{prefix}_subset_manifest.csv",
        subset_jsonl=OUTPUTS / f"{prefix}_subset_manifest.jsonl",
        features=OUTPUTS / f"{prefix}_fullres_fullpoint_features.jsonl",
        scores=OUTPUTS / f"{prefix}_diagnostic_scores.csv",
        topk=OUTPUTS / f"{prefix}_topk_curve.csv",
        report=OUTPUTS / f"{prefix}_bounded_fullres_fullpoint_report.json",
        audit_md=OUTPUTS / f"{prefix}_bounded_fullres_fullpoint_audit.md",
    )


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def round_float(value: Any, digits: int = 6) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return round(out, digits)


def round_tree(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: round_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [round_tree(item) for item in value]
    if isinstance(value, tuple):
        return [round_tree(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return round_float(float(value))
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float):
        return round_float(value)
    return value


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def safe_mean(values: list[float] | np.ndarray, default: float = 0.0) -> float:
    if len(values) == 0:
        return default
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def safe_quantile(values: list[float] | np.ndarray, q: float, default: float = 0.0) -> float:
    if len(values) == 0:
        return default
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def normalize_label(value: Any) -> str:
    text = str(value or "")
    if text in {"no-risk", "no_risk", "neutral"}:
        return "no_risk_change"
    if text in {"beneficial", "harmful", "no_risk_change"}:
        return text
    return "missing"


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
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            yield line_no, json.loads(line)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(round_tree(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def serialize_csv(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(round_tree(value), ensure_ascii=False, sort_keys=True)
    if isinstance(value, float):
        return round_float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return round_float(float(value))
    return value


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
            writer.writerow({key: serialize_csv(row.get(key)) for key in fieldnames})


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(round_tree(row), ensure_ascii=False) + "\n")


def flatten_numeric(prefix: str, payload: Any, out: dict[str, float]) -> None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            flatten_numeric(name, value, out)
    elif isinstance(payload, bool):
        out[prefix] = 1.0 if payload else 0.0
    elif isinstance(payload, (int, float, np.integer, np.floating)):
        value = float(payload)
        if math.isfinite(value):
            out[prefix] = value


def load_stage10_locked() -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    by_id: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for _, row in iter_jsonl(STAGE10_LOCKED_CANDIDATES):
        candidate_id = str(row.get("candidate_id") or "")
        if not candidate_id:
            continue
        label = normalize_label(row.get("offline_label"))
        action = str(row.get("action") or ("accept" if row.get("bucket") == "R0_safe_accept" else "defer"))
        item = {
            "candidate_id": candidate_id,
            "sample_token": candidate_id.split("_")[1] if "_" in candidate_id else "",
            "source": "BEVCalib-natural",
            "audit_label": label,
            "policy_action": action,
            "policy_bucket": str(row.get("bucket") or ""),
            "T_base": row.get("T_base"),
            "T_prop": row.get("T_prop"),
            "DeltaH": row.get("DeltaH"),
            "raw": row,
        }
        by_id[candidate_id] = item
        rows.append(item)
    return by_id, rows


def load_stage10_policy() -> dict[str, dict[str, Any]]:
    table = read_json(STAGE10_POLICY_TABLE)
    return {str(row.get("candidate_id")): row for row in table.get("rows") or [] if row.get("candidate_id")}


def load_i2pnet_policy() -> dict[str, dict[str, Any]]:
    table = read_json(STAGE18I_POLICY_TABLE)
    return {str(row.get("candidate_id")): row for row in table.get("rows") or [] if row.get("candidate_id")}


def load_token_manifest() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for _, row in iter_jsonl(STAGE21B_TOKEN_MANIFEST):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id:
            out[candidate_id] = row
    return out


def label_for_i2pnet(row: dict[str, Any]) -> str:
    return normalize_label(row.get("R0_label_for_audit"))


def policy_action_from_bucket(bucket: str) -> str:
    if bucket == "R0_safe_accept":
        return "accept"
    if bucket == "reject_diagnostic":
        return "reject"
    return "defer"


def load_i2pnet_locked_like(policy: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for candidate_id, row in policy.items():
        bucket = str(row.get("stage10_9_policy_bucket") or "")
        out[candidate_id] = {
            "candidate_id": candidate_id,
            "sample_token": str(row.get("sample_token") or ""),
            "source": "I2PNet-natural",
            "audit_label": label_for_i2pnet(row),
            "policy_action": policy_action_from_bucket(bucket),
            "policy_bucket": bucket,
            "T_base": None,
            "T_prop": None,
            "DeltaH": None,
            "raw": row,
        }
    return out


def stage21c_pollution_rows(rows: list[dict[str, str]], locked: dict[str, dict[str, Any]], source: str) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for row in rows:
        if row.get("stage21c_decision") != "accept":
            continue
        label = normalize_label(row.get("audit_label"))
        if label == "beneficial":
            continue
        candidate_id = str(row.get("candidate_id") or "")
        base = locked.get(candidate_id)
        if base is None:
            base = {
                "candidate_id": candidate_id,
                "sample_token": str(row.get("sample_token") or ""),
                "source": source,
                "audit_label": label,
                "policy_action": "defer",
                "policy_bucket": "",
                "T_base": None,
                "T_prop": None,
                "DeltaH": None,
                "raw": {},
            }
        selected.append({**base, "subset_tag": "stage21c_pollution"})
    return selected


def add_subset_row(
    rows: list[dict[str, Any]],
    seen: set[str],
    base: dict[str, Any] | None,
    tag: str,
    priority: int,
    extra: dict[str, Any] | None = None,
) -> None:
    if base is None:
        return
    candidate_id = str(base.get("candidate_id") or "")
    if not candidate_id or candidate_id in seen:
        return
    row = {key: value for key, value in base.items() if key != "raw"}
    row["subset_tag"] = tag
    row["subset_priority"] = priority
    if extra:
        row.update(extra)
    rows.append(row)
    seen.add(candidate_id)


def deterministic_sample(rows: list[dict[str, Any]], limit: int, seed: int, key: str) -> list[dict[str, Any]]:
    if len(rows) <= limit:
        return rows
    rng = random.Random(f"{seed}:{key}")
    keyed = list(rows)
    rng.shuffle(keyed)
    return keyed[:limit]


def stratified_sample_by_label(
    candidates: list[dict[str, Any]],
    limit: int,
    seed: int,
    key: str,
) -> list[dict[str, Any]]:
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        by_label[normalize_label(row.get("audit_label"))].append(row)
    picked: list[dict[str, Any]] = []
    per_label = max(1, limit // max(1, len([label for label in LABELS if by_label.get(label)])))
    for label in LABELS:
        picked.extend(deterministic_sample(by_label.get(label, []), per_label, seed, f"{key}:{label}"))
    if len(picked) < limit:
        chosen = {str(row.get("candidate_id")) for row in picked}
        rest = [row for row in candidates if str(row.get("candidate_id")) not in chosen]
        picked.extend(deterministic_sample(rest, limit - len(picked), seed, f"{key}:rest"))
    return picked[:limit]


def fallback_candidate_ids_from_cache(cache_path: Path) -> set[str]:
    ids: set[str] = set()
    for _, row in iter_jsonl(cache_path):
        projection = row.get("projection") or {}
        used = projection.get("used_sweeps")
        if str(used) == "1":
            candidate_id = str(row.get("candidate_id") or "")
            if candidate_id:
                ids.add(candidate_id)
    return ids


def build_subset(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stage10_by_id, stage10_rows = load_stage10_locked()
    stage10_policy = load_stage10_policy()
    i2pnet_policy = load_i2pnet_policy()
    i2pnet_by_id = load_i2pnet_locked_like(i2pnet_policy)
    token_manifest = load_token_manifest()

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    priority = 0

    for base in stage10_rows:
        if base.get("policy_action") == "accept":
            priority += 1
            add_subset_row(rows, seen, base, "stage10_accepted_anchor", priority)

    nearest_rows = read_csv_rows(STAGE10_23_NEAREST)
    missed = [row for row in nearest_rows if normalize_label(row.get("offline_label")) == "beneficial"]
    missed.sort(key=lambda row: to_float(row.get("distance_to_nearest_accepted_beneficial"), 1e9))
    for row in missed[:500]:
        priority += 1
        add_subset_row(
            rows,
            seen,
            stage10_by_id.get(str(row.get("candidate_id") or "")),
            "stage10_23_near_accept_missed_beneficial",
            priority,
            {"stage10_23_distance_to_accept": to_float(row.get("distance_to_nearest_accepted_beneficial"), 0.0)},
        )

    nearest_harmful = []
    nearest_norisk = []
    for row in missed[:500]:
        hid = str(row.get("nearest_deferred_harmful_id") or "")
        nid = str(row.get("nearest_deferred_no_risk_id") or "")
        if hid and hid in stage10_by_id:
            nearest_harmful.append(
                {
                    **stage10_by_id[hid],
                    "distance_from_missed_beneficial": to_float(row.get("distance_to_nearest_deferred_harmful"), 0.0),
                }
            )
        if nid and nid in stage10_by_id:
            nearest_norisk.append(
                {
                    **stage10_by_id[nid],
                    "distance_from_missed_beneficial": to_float(row.get("distance_to_nearest_deferred_no_risk"), 0.0),
                }
            )

    def sorted_unique(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        local: dict[str, dict[str, Any]] = {}
        for item in items:
            cid = str(item.get("candidate_id") or "")
            old = local.get(cid)
            if old is None or to_float(item.get("distance_from_missed_beneficial"), 1e9) < to_float(
                old.get("distance_from_missed_beneficial"), 1e9
            ):
                local[cid] = item
        return sorted(local.values(), key=lambda item: to_float(item.get("distance_from_missed_beneficial"), 1e9))

    for base in sorted_unique(nearest_harmful)[:500]:
        priority += 1
        add_subset_row(rows, seen, base, "stage10_23_nearest_harmful_to_missed_beneficial", priority)
    harmful_fill = [
        base
        for base in stage10_rows
        if base["audit_label"] == "harmful" and base.get("policy_action") != "accept" and base["candidate_id"] not in seen
    ]
    harmful_fill.sort(key=lambda base: to_float((stage10_policy.get(base["candidate_id"]) or {}).get("front_top1_risk"), 0.0), reverse=True)
    while sum(1 for row in rows if row["subset_tag"] == "stage10_23_nearest_harmful_to_missed_beneficial") < 500 and harmful_fill:
        priority += 1
        add_subset_row(rows, seen, harmful_fill.pop(0), "stage10_23_nearest_harmful_to_missed_beneficial", priority)

    for base in sorted_unique(nearest_norisk)[:500]:
        priority += 1
        add_subset_row(rows, seen, base, "stage10_23_nearest_norisk_to_missed_beneficial", priority)
    norisk_fill = [
        base
        for base in stage10_rows
        if base["audit_label"] == "no_risk_change" and base.get("policy_action") != "accept" and base["candidate_id"] not in seen
    ]
    norisk_fill.sort(key=lambda base: to_float((stage10_policy.get(base["candidate_id"]) or {}).get("front_top1_risk"), 0.0), reverse=True)
    while sum(1 for row in rows if row["subset_tag"] == "stage10_23_nearest_norisk_to_missed_beneficial") < 500 and norisk_fill:
        priority += 1
        add_subset_row(rows, seen, norisk_fill.pop(0), "stage10_23_nearest_norisk_to_missed_beneficial", priority)

    for base in stage21c_pollution_rows(read_csv_rows(STAGE21C_FULL_AUDIT), stage10_by_id, "BEVCalib-natural"):
        priority += 1
        add_subset_row(rows, seen, base, "stage21c_pollution", priority)
    for base in stage21c_pollution_rows(read_csv_rows(STAGE21C_I2PNET_AUDIT), i2pnet_by_id, "I2PNet-natural"):
        priority += 1
        add_subset_row(rows, seen, base, "stage21c_pollution", priority)

    bev_fallback_ids = fallback_candidate_ids_from_cache(STAGE10_MULTICAM_CACHE)
    i2p_fallback_ids = fallback_candidate_ids_from_cache(STAGE18I_MULTICAM_CACHE)
    fallback_groups = [
        ("BEVCalib-natural", bev_fallback_ids, stage10_by_id),
        ("I2PNet-natural", i2p_fallback_ids, i2pnet_by_id),
    ]
    for source, ids, index in fallback_groups:
        items = [index[cid] for cid in sorted(ids) if cid in index and cid not in seen]
        for base in stratified_sample_by_label(items, 250, args.seed, f"fallback:{source}"):
            priority += 1
            add_subset_row(rows, seen, base, "one_sweep_fallback_candidate", priority)

    missing_by_source_label: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for candidate_id, row in token_manifest.items():
        if bool(row.get("token_available")):
            continue
        source = str(row.get("source") or "")
        index = stage10_by_id if source == "BEVCalib-natural" else i2pnet_by_id
        base = index.get(candidate_id)
        if base is None or candidate_id in seen:
            continue
        missing_by_source_label[(source, normalize_label(base.get("audit_label")))].append(base)
    for source in ("BEVCalib-natural", "I2PNet-natural"):
        for label in LABELS:
            items = missing_by_source_label.get((source, label), [])
            for base in deterministic_sample(items, 75, args.seed, f"missing:{source}:{label}"):
                priority += 1
                add_subset_row(rows, seen, base, "token_missing_label_stratum", priority)

    if len(rows) < args.subset_min:
        existing = {str(row["candidate_id"]) for row in rows}
        fill_pool = [
            base
            for base in stage10_rows
            if base.get("policy_action") != "accept" and str(base["candidate_id"]) not in existing
        ]
        fill_pool.sort(
            key=lambda base: (
                0 if base.get("audit_label") == "beneficial" else 1,
                str(base.get("candidate_id") or ""),
            )
        )
        for base in fill_pool:
            if len(rows) >= args.subset_min:
                break
            priority += 1
            add_subset_row(rows, seen, base, "stage10_23_min_size_backfill", priority)

    rows.sort(key=lambda row: int(row.get("subset_priority") or 0))
    if args.max_rows:
        rows = rows[: args.max_rows]
    elif len(rows) > args.subset_max:
        rows = rows[: args.subset_max]

    scene_counts = Counter(str(row.get("source")) for row in rows)
    summary = {
        "candidate_rows": len(rows),
        "unique_candidate_rows": len({row["candidate_id"] for row in rows}),
        "source_counts": dict(scene_counts),
        "label_counts": dict(Counter(str(row.get("audit_label")) for row in rows)),
        "tag_counts": dict(Counter(str(row.get("subset_tag")) for row in rows)),
    }
    return rows, summary


def load_index_jsonl(path: Path, needed: set[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not needed or not path.exists():
        return out
    for _, row in iter_jsonl(path):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id in needed:
            out[candidate_id] = row
            if len(out) == len(needed):
                break
    return out


def load_candidate_map(path: Path, needed: set[str]) -> dict[str, dict[str, Any]]:
    return v4_gen.load_candidate_map(path, needed)


def load_info_maps(needed_samples: set[str]) -> dict[str, dict[str, Any]]:
    infos = v4_gen.load_info_subset(VAL_INFO, needed_samples)
    missing = needed_samples - set(infos)
    if missing:
        infos.update(v4_gen.load_info_subset(TRAIN_INFO, missing))
    return infos


def load_scene_split_by_sample() -> tuple[dict[str, str], dict[str, str]]:
    sample_to_scene: dict[str, str] = {}
    scene_token_to_name: dict[str, str] = {}
    if NUSCENES_SCENE.exists():
        for row in json.loads(NUSCENES_SCENE.read_text(encoding="utf-8")):
            scene_token_to_name[str(row.get("token"))] = str(row.get("name") or row.get("token") or "")
    if NUSCENES_SAMPLE.exists():
        for row in json.loads(NUSCENES_SAMPLE.read_text(encoding="utf-8")):
            sample_to_scene[str(row.get("token"))] = scene_token_to_name.get(str(row.get("scene_token")), "")
    manifest = load_token_manifest()
    sample_to_split: dict[str, str] = {}
    for row in manifest.values():
        token = str(row.get("sample_token") or "")
        split = str(row.get("scene_split") or "")
        if token and split:
            sample_to_split[token] = split
    return sample_to_scene, sample_to_split


class SemanticManager:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.model_source = v52_gen.model_source(args)
        self.id_to_name = v52_gen.load_id_to_name(args)
        self.segmenter = None
        self.recomputed = 0
        self.cache_hits = 0
        self.cache_missing = 0
        self.recompute_failures: list[str] = []
        self.cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def get(self, image_path: Path) -> dict[str, Any]:
        key = str(image_path)
        if key in self.cache:
            item = self.cache.pop(key)
            self.cache[key] = item
            return item
        cache_path = temporal.semantic_cache_path(image_path, self.model_source, self.args.semantic_cache_dir)
        source = "missing"
        class_map = None
        confidence = None
        if cache_path.exists():
            payload = np.load(cache_path)
            class_map = payload["classes"].astype(np.int16)
            confidence = payload["confidence"].astype(np.float32)
            source = "cache"
            self.cache_hits += 1
        else:
            self.cache_missing += 1
            if self.recomputed < max(0, int(self.args.semantic_recompute_limit)) and temporal.semantic_model_dir_ready(
                self.args.semantic_model_dir
            ):
                try:
                    if self.segmenter is None:
                        self.segmenter = temporal.build_segmenter(self.args)
                        self.model_source = self.segmenter.model_id
                    class_map, confidence = temporal.segment_image(image_path, self.segmenter, self.args)
                    source = "recomputed"
                    self.recomputed += 1
                except Exception as exc:  # noqa: BLE001
                    self.recompute_failures.append(f"{image_path}: {type(exc).__name__}: {exc}")
        if class_map is None or confidence is None:
            item = {
                "source": source,
                "cache_path": str(cache_path),
                "class_map": None,
                "confidence": None,
                "group_codes": None,
                "boundary": None,
            }
        else:
            group_codes = v52_gen.group_lookup_array(class_map, self.id_to_name)
            support = np.isin(group_codes, list(SUPPORT_CODES))
            boundary = boundary_map(support)
            item = {
                "source": source,
                "cache_path": str(cache_path),
                "class_map": class_map,
                "confidence": confidence.astype(np.float64),
                "group_codes": group_codes,
                "boundary": boundary,
            }
        self.cache[key] = item
        while len(self.cache) > max(1, int(self.args.cache_images)):
            self.cache.popitem(last=False)
        return item


def boundary_map(mask: np.ndarray) -> np.ndarray:
    if mask is None or mask.size == 0:
        return np.zeros((0, 0), dtype=bool)
    out = np.zeros(mask.shape, dtype=bool)
    out[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    out[:, :-1] |= mask[:, 1:] != mask[:, :-1]
    out[1:, :] |= mask[1:, :] != mask[:-1, :]
    out[:-1, :] |= mask[1:, :] != mask[:-1, :]
    return out


def pixel_lookup(array: np.ndarray | None, pixels: np.ndarray, default: float = 0.0) -> np.ndarray:
    if array is None or len(pixels) == 0:
        return np.full((len(pixels),), default, dtype=np.float64)
    height, width = array.shape[:2]
    xs = np.rint(pixels[:, 0]).astype(np.int64)
    ys = np.rint(pixels[:, 1]).astype(np.int64)
    valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    out = np.full((len(pixels),), default, dtype=np.float64)
    if bool(valid.any()):
        out[valid] = array[ys[valid], xs[valid]]
    return out


def patch_luma_stats(image_path: Path, pixels: np.ndarray, radius: int = 6) -> dict[str, float]:
    if len(pixels) == 0 or not image_path.exists():
        return {"patch_luma_mean": 0.0, "patch_luma_std": 0.0, "patch_edge_mean": 0.0}
    with Image.open(image_path) as image:
        gray = np.asarray(image.convert("L"), dtype=np.float64) / 255.0
    height, width = gray.shape
    means: list[float] = []
    stds: list[float] = []
    edges: list[float] = []
    limit = min(len(pixels), 256)
    for x, y in pixels[:limit]:
        cx = int(round(float(x)))
        cy = int(round(float(y)))
        left = max(0, cx - radius)
        right = min(width, cx + radius + 1)
        top = max(0, cy - radius)
        bottom = min(height, cy + radius + 1)
        patch = gray[top:bottom, left:right]
        if patch.size == 0:
            continue
        means.append(float(np.mean(patch)))
        stds.append(float(np.std(patch)))
        gx = np.abs(np.diff(patch, axis=1, append=patch[:, -1:]))
        gy = np.abs(np.diff(patch, axis=0, append=patch[-1:, :]))
        edges.append(float(np.mean((gx + gy) > 0.08)))
    return {
        "patch_luma_mean": safe_mean(means),
        "patch_luma_std": safe_mean(stds),
        "patch_edge_mean": safe_mean(edges),
    }


def token_summary(dense_row: dict[str, Any] | None) -> dict[str, float]:
    if not dense_row:
        return {}
    token_set = dense_row.get("dense_token_set") or {}
    tokens = [token for token in token_set.get("tokens") or [] if isinstance(token, dict)]
    out = {
        "dense_token_count": float(token_set.get("token_count") or 0),
        "dense_shared_projected_points": float(token_set.get("source_shared_projected_points") or 0),
    }
    if not tokens:
        return out
    risks = [to_float(token.get("dense_risk")) for token in tokens]
    margins = [to_float(token.get("dense_margin")) for token in tokens]
    displacement = [to_float(token.get("displacement_px")) for token in tokens]
    conf = [to_float(token.get("confidence_margin")) for token in tokens]
    depths = [to_float(token.get("depth_m")) for token in tokens]
    sweeps = {int(to_float(token.get("sweep_id"), -1)) for token in tokens if token.get("sweep_id") is not None}
    transitions = sum(1 for token in tokens if token.get("current_group") != token.get("candidate_group"))
    out.update(
        {
            "dense_risk_mean": safe_mean(risks),
            "dense_risk_p90": safe_quantile(risks, 0.90),
            "dense_risk_max": max(risks) if risks else 0.0,
            "dense_margin_mean": safe_mean(margins),
            "dense_margin_p90": safe_quantile(margins, 0.90),
            "dense_positive_fraction": safe_mean([1.0 if value > 0 else 0.0 for value in margins]),
            "dense_transition_fraction": transitions / max(1, len(tokens)),
            "dense_displacement_p90": safe_quantile(displacement, 0.90),
            "dense_confidence_margin_mean": safe_mean(conf),
            "dense_depth_p90": safe_quantile(depths, 0.90),
            "dense_sweep_count": float(len(sweeps)),
        }
    )
    return out


def current_features(policy_row: dict[str, Any] | None, dense_row: dict[str, Any] | None, v5_row: dict[str, Any] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if policy_row:
        for key in (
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
            "max_candidate_support_fraction",
            "max_candidate_target_fraction",
            "max_nonfront_risk",
            "support_camera_count_ge_0_20",
        ):
            out[f"current.{key}"] = to_float(policy_row.get(key))
        flatten_numeric("current.primary", policy_row.get("primary_evidence") or {}, out)
    out.update({f"current.{key}": value for key, value in token_summary(dense_row).items()})
    if v5_row:
        flatten_numeric("current.v5_scores", v5_row.get("v5_heuristic_scores") or {}, out)
        compressed = v5_row.get("frozen_feature_vector") or {}
        for key, value in compressed.items():
            if key.startswith(("v2.", "v31.", "v4.", "tokens.", "image.")):
                out[f"current.v5.{key}"] = to_float(value)
    return out


def camera_image_path(info: dict[str, Any], camera: str, dataroot: Path) -> Path | None:
    cam = (info.get("cams") or {}).get(camera) or {}
    data_path = cam.get("data_path")
    if not data_path:
        return None
    return dataroot / str(data_path)


def image_shape_from_path(path: Path | None) -> tuple[int, int]:
    if path is not None and path.exists():
        with Image.open(path) as image:
            return int(image.size[1]), int(image.size[0])
    return 900, 1600


def intrinsic_from_info(info: dict[str, Any]) -> np.ndarray:
    return v52_gen.intrinsic_from_sample(info)


def matrices_for_row(row: dict[str, Any], candidates: dict[str, dict[str, Any]]) -> tuple[np.ndarray | None, np.ndarray | None]:
    if row.get("T_base") is not None and row.get("T_prop") is not None:
        return v4_gen.matrix(row["T_base"]), v4_gen.matrix(row["T_prop"])
    candidate = candidates.get(str(row.get("candidate_id") or ""))
    if candidate is None:
        return None, None
    return v4_gen.matrix(candidate.get("current_extrinsic")), v4_gen.matrix(candidate.get("candidate_extrinsic"))


def dense_pixels(dense_row: dict[str, Any] | None) -> tuple[np.ndarray, np.ndarray]:
    if not dense_row:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 2), dtype=np.float64)
    tokens = (dense_row.get("dense_token_set") or {}).get("tokens") or []
    cur: list[list[float]] = []
    cand: list[list[float]] = []
    for token in tokens:
        current_uv = token.get("current_uv")
        candidate_uv = token.get("candidate_uv")
        if isinstance(current_uv, list) and len(current_uv) == 2:
            cur.append([to_float(current_uv[0]), to_float(current_uv[1])])
        if isinstance(candidate_uv, list) and len(candidate_uv) == 2:
            cand.append([to_float(candidate_uv[0]), to_float(candidate_uv[1])])
    return np.asarray(cur, dtype=np.float64), np.asarray(cand, dtype=np.float64)


def full_res_image_features(
    row: dict[str, Any],
    info: dict[str, Any] | None,
    dense_row: dict[str, Any] | None,
    multicam_rows: list[dict[str, Any]],
    semantic: SemanticManager,
) -> dict[str, float]:
    out: dict[str, float] = {}
    cur_pixels, cand_pixels = dense_pixels(dense_row)
    if info is not None:
        image_path = camera_image_path(info, "CAM_FRONT", NUSCENES_ROOT)
        if image_path is not None:
            sem = semantic.get(image_path)
            group_codes = sem.get("group_codes")
            confidence = sem.get("confidence")
            boundary = sem.get("boundary")
            cand_groups = pixel_lookup(group_codes, cand_pixels, default=v52_gen.GROUP_TO_CODE["uncertain"])
            cur_groups = pixel_lookup(group_codes, cur_pixels, default=v52_gen.GROUP_TO_CODE["uncertain"])
            cand_conf = pixel_lookup(confidence, cand_pixels, default=0.0)
            cand_boundary = pixel_lookup(boundary, cand_pixels, default=0.0)
            cur_boundary = pixel_lookup(boundary, cur_pixels, default=0.0)
            support = np.isin(cand_groups, list(SUPPORT_CODES))
            free = cand_groups == v52_gen.GROUP_TO_CODE["free_space"]
            transitions = cur_groups != cand_groups if len(cur_groups) == len(cand_groups) else np.zeros((len(cand_groups),), dtype=bool)
            patch_stats = patch_luma_stats(image_path, cand_pixels)
            out.update(
                {
                    "image.front_semantic_cache_available": 1.0 if sem.get("source") in {"cache", "recomputed"} else 0.0,
                    "image.front_semantic_cache_recomputed": 1.0 if sem.get("source") == "recomputed" else 0.0,
                    "image.semantic_confidence_mean": safe_mean(cand_conf),
                    "image.semantic_confidence_low_fraction": safe_mean((cand_conf < 0.60).astype(float)) if len(cand_conf) else 1.0,
                    "image.object_edge_crossing_fraction": safe_mean(cand_boundary.astype(float)) if len(cand_boundary) else 0.0,
                    "image.current_edge_fraction": safe_mean(cur_boundary.astype(float)) if len(cur_boundary) else 0.0,
                    "image.semantic_transition_fraction": safe_mean(transitions.astype(float)) if len(transitions) else 0.0,
                    "image.support_fraction": safe_mean(support.astype(float)) if len(support) else 0.0,
                    "image.free_space_fraction": safe_mean(free.astype(float)) if len(free) else 0.0,
                }
            )
            out.update({f"image.{key}": value for key, value in patch_stats.items()})
    nonfront_risks: list[float] = []
    nonfront_support: list[float] = []
    nonfront_conf: list[float] = []
    used_sweeps: list[float] = []
    for cache_row in multicam_rows:
        proj = cache_row.get("projected_semantics") or {}
        shared_current = proj.get("shared_current") or {}
        shared_candidate = proj.get("shared_candidate") or {}
        candidate = proj.get("candidate_all") or {}
        support_gain = to_float(shared_candidate.get("support_fraction")) - to_float(shared_current.get("support_fraction"))
        free_gain = to_float(shared_candidate.get("free_space_fraction")) - to_float(shared_current.get("free_space_fraction"))
        low_conf = to_float(candidate.get("low_confidence_fraction"))
        risk = clip01(max(0.0, free_gain) + max(0.0, -support_gain) + 0.30 * low_conf)
        nonfront_risks.append(risk)
        nonfront_support.append(to_float(candidate.get("support_fraction")))
        nonfront_conf.append(to_float(candidate.get("confidence_mean")))
        used_sweeps.append(to_float((cache_row.get("projection") or {}).get("used_sweeps")))
    if nonfront_risks:
        out.update(
            {
                "image.nonfront_risk_tail_max": max(nonfront_risks),
                "image.nonfront_risk_tail_mean": safe_mean(nonfront_risks),
                "image.nonfront_support_mean": safe_mean(nonfront_support),
                "image.nonfront_confidence_mean": safe_mean(nonfront_conf),
                "image.nonfront_camera_count": float(len(nonfront_risks)),
                "image.one_sweep_nonfront_fraction": safe_mean([1.0 if value == 1.0 else 0.0 for value in used_sweeps]),
            }
        )
    return out


def depth_bin_features(depths: np.ndarray) -> dict[str, float]:
    if len(depths) == 0:
        return {
            "point.near_fraction": 0.0,
            "point.mid_fraction": 0.0,
            "point.far_fraction": 0.0,
            "point.depth_p50": 0.0,
            "point.depth_p90": 0.0,
        }
    return {
        "point.near_fraction": float(np.mean(depths < 15.0)),
        "point.mid_fraction": float(np.mean((depths >= 15.0) & (depths < 40.0))),
        "point.far_fraction": float(np.mean(depths >= 40.0)),
        "point.depth_p50": safe_quantile(depths, 0.50),
        "point.depth_p90": safe_quantile(depths, 0.90),
    }


def full_point_features(
    row: dict[str, Any],
    info: dict[str, Any] | None,
    candidates: dict[str, dict[str, Any]],
    sample_cache: OrderedDict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, float]:
    if info is None:
        return {}
    current, candidate = matrices_for_row(row, candidates)
    if current is None or candidate is None:
        return {}
    image_shape = image_shape_from_path(camera_image_path(info, "CAM_FRONT", NUSCENES_ROOT))
    intrinsic = intrinsic_from_info(info)
    blob = v52_gen.load_multisweep_cached(str(row.get("sample_token") or ""), info, args, sample_cache)
    points = blob.get("points")
    if points is None or len(points) == 0:
        return {}
    sweep_ids = np.asarray(blob.get("sweep_ids"), dtype=np.int16)
    time_lags = np.asarray(blob.get("time_lags"), dtype=np.float64)
    cur_idx, cur_pixels, cur_depths = v52_gen.project_with_depth(points, current, intrinsic, image_shape)
    cand_idx, cand_pixels, cand_depths = v52_gen.project_with_depth(points, candidate, intrinsic, image_shape)
    shared, cur_pos, cand_pos = np.intersect1d(cur_idx, cand_idx, assume_unique=False, return_indices=True)
    shared_cur = cur_pixels[cur_pos] if len(shared) else np.empty((0, 2), dtype=np.float64)
    shared_cand = cand_pixels[cand_pos] if len(shared) else np.empty((0, 2), dtype=np.float64)
    displacement = np.linalg.norm(shared_cand - shared_cur, axis=1) if len(shared) else np.empty((0,), dtype=np.float64)
    cand_sweeps = sweep_ids[cand_idx] if len(cand_idx) else np.empty((0,), dtype=np.int16)
    cand_lags = time_lags[cand_idx] if len(cand_idx) else np.empty((0,), dtype=np.float64)
    sweep_counts = Counter(int(value) for value in cand_sweeps.tolist())
    stable_sweeps = sum(1 for count in sweep_counts.values() if count >= 32)
    out = {
        "point.raw_loaded_points": float(len(points)),
        "point.current_projected_points": float(len(cur_idx)),
        "point.candidate_projected_points": float(len(cand_idx)),
        "point.shared_projected_points": float(len(shared)),
        "point.shared_fraction_of_candidate": float(len(shared) / max(1, len(cand_idx))),
        "point.projected_fraction": float(len(cand_idx) / max(1, len(points))),
        "point.sweep_count": float(len(set(int(value) for value in cand_sweeps.tolist()))),
        "point.sweep_age_persistence": float(len(set(int(value) for value in cand_sweeps.tolist())) / max(1, args.max_sweeps)),
        "point.multi_sweep_stable_support": float(stable_sweeps / max(1, args.max_sweeps)),
        "point.time_lag_min": float(np.min(cand_lags)) if len(cand_lags) else 0.0,
        "point.time_lag_max": float(np.max(cand_lags)) if len(cand_lags) else 0.0,
        "point.displacement_p50": safe_quantile(displacement, 0.50),
        "point.displacement_p90": safe_quantile(displacement, 0.90),
        "point.displacement_p95": safe_quantile(displacement, 0.95),
        "point.depth_bin_risk_tail": clip01(safe_quantile(displacement, 0.90) / 80.0 + (1.0 - stable_sweeps / max(1, args.max_sweeps)) * 0.25),
    }
    out.update(depth_bin_features(cand_depths))
    return out


def merge_existing_point_features(v3_row: dict[str, Any] | None, v4_row: dict[str, Any] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if v3_row:
        flatten_numeric("point.v3_raw", v3_row.get("raw_scores") or {}, out)
        flatten_numeric("point.v3_shift", v3_row.get("pixel_shift_evidence") or {}, out)
        flatten_numeric("point.v3_free", v3_row.get("free_space_evidence") or {}, out)
    if v4_row:
        flatten_numeric("point.v4_raw", v4_row.get("raw_3d_scores") or {}, out)
        flatten_numeric("point.v4_sweep", v4_row.get("multi_sweep_occupancy_consistency") or {}, out)
        flatten_numeric("point.v4_observability", v4_row.get("observability_3d") or {}, out)
    return out


def heuristic_score(features: dict[str, float], version: str) -> float:
    current_positive = (
        0.26 * features.get("current.primary.safe_transition_support", 0.0)
        + 0.18 * features.get("current.primary.multicam_positive_v6_1", 0.0)
        + 0.14 * features.get("current.max_support_gain", 0.0)
        + 0.12 * features.get("current.dense_positive_fraction", 0.0)
        + 0.10 * features.get("current.v5_scores.beneficial_sensor_score", 0.0)
    )
    current_risk = (
        0.20 * features.get("current.front_risk_token_fraction", 0.0)
        + 0.18 * features.get("current.max_nonfront_risk", 0.0)
        + 0.16 * features.get("current.front_free_space_crossing_tail", 0.0)
        + 0.12 * features.get("current.dense_risk_p90", 0.0)
        + 0.10 * features.get("current.v5_scores.harmful_sensor_score", 0.0)
    )
    image_positive = (
        0.20 * features.get("image.support_fraction", 0.0)
        + 0.16 * features.get("image.semantic_confidence_mean", 0.0)
        + 0.14 * features.get("image.patch_edge_mean", 0.0)
        + 0.14 * features.get("image.nonfront_support_mean", 0.0)
    )
    image_risk = (
        0.20 * features.get("image.free_space_fraction", 0.0)
        + 0.18 * features.get("image.semantic_transition_fraction", 0.0)
        + 0.16 * features.get("image.object_edge_crossing_fraction", 0.0)
        + 0.14 * features.get("image.nonfront_risk_tail_max", 0.0)
        + 0.12 * features.get("image.semantic_confidence_low_fraction", 0.0)
    )
    point_positive = (
        0.18 * features.get("point.sweep_age_persistence", 0.0)
        + 0.16 * features.get("point.multi_sweep_stable_support", 0.0)
        + 0.12 * features.get("point.shared_fraction_of_candidate", 0.0)
        + 0.12 * features.get("point.v4_raw.occupancy_stable_positive_score", 0.0)
        + 0.10 * features.get("point.v4_sweep.occupancy_consistency_score", 0.0)
    )
    point_risk = (
        0.20 * features.get("point.depth_bin_risk_tail", 0.0)
        + 0.16 * features.get("point.v4_raw.raw_3d_hazard_score", 0.0)
        + 0.14 * features.get("point.v4_sweep.candidate_temporal_cell_count_cv", 0.0)
        + 0.14 * features.get("point.v3_shift.pixel_shift_pressure", 0.0)
        + 0.10 * features.get("point.far_fraction", 0.0)
    )
    if version == "current":
        return current_positive - current_risk
    if version == "full_res_image":
        return current_positive + image_positive - current_risk - image_risk
    if version == "full_point":
        return current_positive + point_positive - current_risk - point_risk
    return current_positive + image_positive + point_positive - current_risk - image_risk - point_risk


def feature_set_for_version(features: dict[str, float], version: str) -> dict[str, float]:
    prefixes = ["current."]
    if version in {"full_res_image", "full_res+full_point"}:
        prefixes.append("image.")
    if version in {"full_point", "full_res+full_point"}:
        prefixes.append("point.")
    return {key: value for key, value in features.items() if any(key.startswith(prefix) for prefix in prefixes)}


def train_logistic_ranker(rows: list[dict[str, Any]], version: str, l2: float, epochs: int = 240, lr: float = 0.08) -> Ranker | None:
    train = [row for row in rows if row.get("source") == "BEVCalib-natural" and row.get("split") == "calibration"]
    valid = [row for row in rows if row.get("source") == "BEVCalib-natural" and row.get("split") == "validation"]
    if len(train) < 20 or len(valid) < 5:
        return None
    feature_names = sorted({key for row in train for key in feature_set_for_version(row["features"], version)})
    if not feature_names:
        return None
    x_train = np.asarray([[row["features"].get(key, 0.0) for key in feature_names] for row in train], dtype=np.float64)
    y_train = np.asarray([1.0 if row.get("audit_label") == "beneficial" else 0.0 for row in train], dtype=np.float64)
    mean = np.mean(x_train, axis=0)
    std = np.std(x_train, axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    x_train = np.nan_to_num((x_train - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
    pos_weight = float((len(y_train) - np.sum(y_train)) / max(1.0, np.sum(y_train)))
    weights = np.zeros((x_train.shape[1],), dtype=np.float64)
    bias = 0.0
    for _ in range(epochs):
        logits = np.clip(x_train @ weights + bias, -30.0, 30.0)
        prob = 1.0 / (1.0 + np.exp(-logits))
        sample_weight = np.where(y_train > 0.5, pos_weight, 1.0)
        grad = (prob - y_train) * sample_weight
        weights -= lr * ((x_train.T @ grad) / len(x_train) + l2 * weights)
        bias -= lr * float(np.mean(grad))
    validation_score = validation_topk_score(valid, version, feature_names, mean, std, weights, bias)
    return Ranker(version, l2, feature_names, mean, std, weights, float(bias), validation_score)


def validation_topk_score(
    rows: list[dict[str, Any]],
    version: str,
    names: list[str],
    mean: np.ndarray,
    std: np.ndarray,
    weights: np.ndarray,
    bias: float,
) -> float:
    scored: list[tuple[float, dict[str, Any]]] = []
    for row in rows:
        x = np.asarray([row["features"].get(key, 0.0) for key in names], dtype=np.float64)
        x = np.nan_to_num((x - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
        score = float(x @ weights + bias)
        scored.append((score, row))
    if not scored:
        return -1e9
    scored.sort(key=lambda item: item[0], reverse=True)
    total = 0.0
    for k in (50, 100):
        top = [row for _, row in scored[: min(k, len(scored))]]
        counts = Counter(str(row.get("audit_label")) for row in top)
        total += counts.get("beneficial", 0) - 3.0 * counts.get("harmful", 0) - 1.2 * counts.get("no_risk_change", 0)
    return total


def train_rankers(rows: list[dict[str, Any]]) -> dict[str, Ranker | None]:
    rankers: dict[str, Ranker | None] = {}
    for version in VERSIONS:
        candidates = [train_logistic_ranker(rows, version, l2) for l2 in (0.001, 0.01, 0.05, 0.10)]
        clean = [ranker for ranker in candidates if ranker is not None]
        rankers[version] = max(clean, key=lambda ranker: ranker.validation_score) if clean else None
    return rankers


def ranker_score(row: dict[str, Any], ranker: Ranker | None) -> float:
    if ranker is None:
        return 0.0
    x = np.asarray([row["features"].get(key, 0.0) for key in ranker.feature_names], dtype=np.float64)
    x = np.nan_to_num((x - ranker.mean) / ranker.std, nan=0.0, posinf=0.0, neginf=0.0)
    return float(x @ ranker.weights + ranker.bias)


def topk_rows(score_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    groups = [
        ("calibration", lambda row: row.get("source") == "BEVCalib-natural" and row.get("split") == "calibration"),
        ("validation", lambda row: row.get("source") == "BEVCalib-natural" and row.get("split") == "validation"),
        ("heldout", lambda row: row.get("source") == "BEVCalib-natural" and row.get("split") == "heldout"),
        ("full-selected", lambda row: row.get("source") == "BEVCalib-natural"),
        ("I2PNet", lambda row: row.get("source") == "I2PNet-natural"),
    ]
    for scorer_type in ("heuristic", "ranker"):
        for version in VERSIONS:
            score_key = f"{scorer_type}_{version}_score"
            for group_name, predicate in groups:
                pool = [row for row in score_rows if predicate(row)]
                pool.sort(key=lambda row: to_float(row.get(score_key)), reverse=True)
                for k in K_VALUES:
                    top = pool[: min(k, len(pool))]
                    counts = Counter(str(row.get("audit_label")) for row in top)
                    contamination = counts.get("harmful", 0) + counts.get("no_risk_change", 0)
                    first_harmful = first_rank(pool, score_key, "harmful")
                    first_norisk = first_rank(pool, score_key, "no_risk_change")
                    first_contam = min([rank for rank in (first_harmful, first_norisk) if rank is not None], default=None)
                    out.append(
                        {
                            "scorer_type": scorer_type,
                            "feature_version": version,
                            "audit_group": group_name,
                            "k": k,
                            "source_rows": len(pool),
                            "rows": len(top),
                            "beneficial": counts.get("beneficial", 0),
                            "harmful": counts.get("harmful", 0),
                            "no_risk": counts.get("no_risk_change", 0),
                            "contamination": contamination,
                            "contamination_rate": contamination / max(1, len(top)),
                            "first_harmful_rank": first_harmful,
                            "first_no_risk_rank": first_norisk,
                            "first_contamination_rank": first_contam,
                            "policy_action": "audit_only_no_accept_change",
                        }
                    )
    return out


def first_rank(pool: list[dict[str, Any]], score_key: str, label: str) -> int | None:
    del score_key
    for index, row in enumerate(pool, start=1):
        if row.get("audit_label") == label:
            return index
    return None


def diagnostic_verdict(curves: list[dict[str, Any]]) -> dict[str, Any]:
    def lookup(scorer: str, version: str, group: str, k: int) -> dict[str, Any] | None:
        for row in curves:
            if (
                row["scorer_type"] == scorer
                and row["feature_version"] == version
                and row["audit_group"] == group
                and int(row["k"]) == k
            ):
                return row
        return None

    comparisons: list[dict[str, Any]] = []
    positive_votes = 0
    negative_votes = 0
    for scorer in ("heuristic", "ranker"):
        for k in (50, 100):
            cur = lookup(scorer, "current", "heldout", k)
            combo = lookup(scorer, "full_res+full_point", "heldout", k)
            i2_cur = lookup(scorer, "current", "I2PNet", k)
            i2_combo = lookup(scorer, "full_res+full_point", "I2PNet", k)
            if not cur or not combo:
                continue
            clean_gain = int(combo["beneficial"]) - int(cur["beneficial"])
            contamination_delta = int(combo["contamination"]) - int(cur["contamination"])
            i2_contamination_delta = None
            if i2_cur and i2_combo:
                i2_contamination_delta = int(i2_combo["contamination"]) - int(i2_cur["contamination"])
            positive = contamination_delta < 0 or (
                contamination_delta == 0 and clean_gain > 0 and (i2_contamination_delta is None or i2_contamination_delta <= 0)
            )
            negative = contamination_delta > 0 or (i2_contamination_delta is not None and i2_contamination_delta > 0)
            positive_votes += 1 if positive else 0
            negative_votes += 1 if negative else 0
            comparisons.append(
                {
                    "scorer_type": scorer,
                    "k": k,
                    "heldout_beneficial_gain": clean_gain,
                    "heldout_contamination_delta": contamination_delta,
                    "i2pnet_contamination_delta": i2_contamination_delta,
                    "positive_signal": positive,
                    "negative_signal": negative,
                }
            )
    if positive_votes >= 2 and negative_votes == 0:
        result_level = "PositiveDiagnosticSignal"
    elif negative_votes > 0:
        result_level = "NegativeOrMixedDiagnosticSignal"
    else:
        result_level = "WeakOrInconclusiveDiagnosticSignal"
    return {
        "result_level": result_level,
        "positive_votes": positive_votes,
        "negative_votes": negative_votes,
        "comparisons": comparisons,
        "claim_boundary": (
            "Stage21-E is a bounded diagnostic pilot.  It can motivate Stage22 only if held-out top-k contamination "
            "is delayed; it does not create new accept rows."
        ),
    }


def extract_all_features(args: argparse.Namespace, subset: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidate_ids = {str(row["candidate_id"]) for row in subset}
    samples = {str(row.get("sample_token") or "") for row in subset if row.get("sample_token")}
    bev_ids = {row["candidate_id"] for row in subset if row.get("source") == "BEVCalib-natural"}
    i2p_ids = {row["candidate_id"] for row in subset if row.get("source") == "I2PNet-natural"}

    stage10_policy = load_stage10_policy()
    i2pnet_policy = load_i2pnet_policy()
    token_manifest = load_token_manifest()
    sample_to_scene, sample_to_split = load_scene_split_by_sample()
    infos = load_info_maps(samples)
    bev_candidates = load_candidate_map(BEVCALIB_CANDIDATES, bev_ids)
    i2p_candidates = load_candidate_map(I2PNET_NATURAL_CANDIDATES, i2p_ids)
    candidate_map = {**bev_candidates, **i2p_candidates}

    dense = {
        **load_index_jsonl(STAGE10_DENSE_TOKEN_SET, bev_ids),
        **load_index_jsonl(STAGE18I_DENSE_TOKEN_SET, i2p_ids),
    }
    v5 = {
        **load_index_jsonl(STAGE10_V5_FULL_SENSOR, bev_ids),
        **load_index_jsonl(STAGE18I_V5_FULL_SENSOR, i2p_ids),
    }
    v3 = {
        **load_index_jsonl(STAGE10_V3_RAW, bev_ids),
        **load_index_jsonl(STAGE18I_V3_RAW, i2p_ids),
    }
    v4 = {
        **load_index_jsonl(STAGE10_V4_MULTISWEEP, bev_ids),
        **load_index_jsonl(STAGE18I_V4_MULTISWEEP, i2p_ids),
    }

    multicam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path, needed in ((STAGE10_MULTICAM_CACHE, bev_ids), (STAGE18I_MULTICAM_CACHE, i2p_ids)):
        if not path.exists():
            continue
        for _, row in iter_jsonl(path):
            cid = str(row.get("candidate_id") or "")
            if cid in needed:
                multicam[cid].append(row)

    semantic = SemanticManager(args)
    sample_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
    features_rows: list[dict[str, Any]] = []
    failures: list[str] = []

    for index, row in enumerate(subset, start=1):
        candidate_id = str(row["candidate_id"])
        sample_token = str(row.get("sample_token") or "")
        source = str(row.get("source") or "")
        info = infos.get(sample_token)
        policy_row = stage10_policy.get(candidate_id) if source == "BEVCalib-natural" else i2pnet_policy.get(candidate_id)
        dense_row = dense.get(candidate_id)
        feature_map: dict[str, float] = {}
        try:
            feature_map.update(current_features(policy_row, dense_row, v5.get(candidate_id)))
            feature_map.update(full_res_image_features(row, info, dense_row, multicam.get(candidate_id, []), semantic))
            feature_map.update(full_point_features(row, info, candidate_map, sample_cache, args))
            feature_map.update(merge_existing_point_features(v3.get(candidate_id), v4.get(candidate_id)))
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{candidate_id}: {type(exc).__name__}: {exc}")
        split = str((token_manifest.get(candidate_id) or {}).get("scene_split") or sample_to_split.get(sample_token) or "unknown")
        scene = str((token_manifest.get(candidate_id) or {}).get("scene_name") or sample_to_scene.get(sample_token) or "")
        feature_row = {
            "schema_version": "calibguard.stage21e_fullres_fullpoint_feature_row.v1",
            "candidate_id": candidate_id,
            "sample_token": sample_token,
            "source": source,
            "scene_name": scene,
            "split": split,
            "audit_label": normalize_label(row.get("audit_label")),
            "policy_action": row.get("policy_action"),
            "policy_bucket": row.get("policy_bucket"),
            "subset_tag": row.get("subset_tag"),
            "subset_priority": row.get("subset_priority"),
            "policy_execution_features_only_prewriteback": True,
            "labels_used_only_for_audit": True,
            "features": {key: round_float(value) for key, value in sorted(feature_map.items())},
        }
        features_rows.append(feature_row)
        if index % 250 == 0:
            print(f"progress stage21e features={index}/{len(subset)}", flush=True)

    diagnostics = {
        "feature_rows": len(features_rows),
        "feature_failures": failures[:20],
        "feature_failure_count": len(failures),
        "semantic_cache_hits": semantic.cache_hits,
        "semantic_cache_missing_rows": semantic.cache_missing,
        "semantic_cache_recomputed_rows": semantic.recomputed,
        "semantic_recompute_failures": semantic.recompute_failures[:12],
        "missing_dense_rows": sum(1 for row in subset if row["candidate_id"] not in dense),
        "missing_v5_rows": sum(1 for row in subset if row["candidate_id"] not in v5),
        "missing_v3_rows": sum(1 for row in subset if row["candidate_id"] not in v3),
        "missing_v4_rows": sum(1 for row in subset if row["candidate_id"] not in v4),
        "missing_info_rows": sum(1 for row in subset if str(row.get("sample_token") or "") not in infos),
        "missing_candidate_extrinsic_rows": sum(1 for row in subset if row["candidate_id"] not in candidate_map and row.get("T_base") is None),
    }
    return features_rows, diagnostics


def make_score_rows(features_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rankers = train_rankers(features_rows)
    score_rows: list[dict[str, Any]] = []
    for row in features_rows:
        out = {
            "candidate_id": row["candidate_id"],
            "sample_token": row["sample_token"],
            "source": row["source"],
            "scene_name": row.get("scene_name"),
            "split": row.get("split"),
            "audit_label": row["audit_label"],
            "policy_action": row.get("policy_action"),
            "policy_bucket": row.get("policy_bucket"),
            "subset_tag": row.get("subset_tag"),
        }
        for version in VERSIONS:
            out[f"heuristic_{version}_score"] = heuristic_score(row["features"], version)
            out[f"ranker_{version}_score"] = ranker_score(row, rankers.get(version))
        score_rows.append(out)
    ranker_summary = {
        version: (
            {
                "trained": True,
                "l2": ranker.l2,
                "feature_count": len(ranker.feature_names),
                "validation_score": ranker.validation_score,
            }
            if ranker is not None
            else {"trained": False}
        )
        for version, ranker in rankers.items()
    }
    return score_rows, ranker_summary


def write_audit_md(path: Path, report: dict[str, Any], curves: list[dict[str, Any]]) -> None:
    selected = [
        row
        for row in curves
        if row["audit_group"] in {"heldout", "I2PNet"}
        and row["k"] in {50, 100}
        and row["feature_version"] in {"current", "full_res+full_point"}
    ]
    lines = [
        "# Stage21-E Bounded Full-Res / Full-Point Pilot",
        "",
        "## Verdict",
        "",
        f"- Ready: `{str(report['ready']).lower()}`.",
        f"- Result level: `{report['result_level']}`.",
        "- Policy changed: `false`; threshold retuned: `false`; new accepts: `0`.",
        "",
        "## Subset",
        "",
        f"- Rows: `{report['subset_summary']['candidate_rows']}`.",
        f"- Source counts: `{json.dumps(report['subset_summary']['source_counts'], sort_keys=True)}`.",
        f"- Label counts: `{json.dumps(report['subset_summary']['label_counts'], sort_keys=True)}`.",
        "",
        "## Key Top-K Rows",
        "",
        "| scorer | version | group | k | beneficial | harmful | no-risk | first contamination |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in selected:
        lines.append(
            f"| {row['scorer_type']} | {row['feature_version']} | {row['audit_group']} | {row['k']} | "
            f"{row['beneficial']} | {row['harmful']} | {row['no_risk']} | {row['first_contamination_rank']} |"
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- This is diagnostic ranking evidence only.",
            "- It does not modify Stage10, Stage18I, candidate top-m, or second-downstream readiness.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    paths = artifact_paths(args.output_prefix)
    subset, subset_summary = build_subset(args)
    features_rows, feature_diagnostics = extract_all_features(args, subset)
    score_rows, ranker_summary = make_score_rows(features_rows)
    curves = topk_rows(score_rows)
    verdict = diagnostic_verdict(curves)

    subset_csv_rows = [
        {
            key: row.get(key)
            for key in (
                "candidate_id",
                "sample_token",
                "source",
                "audit_label",
                "policy_action",
                "policy_bucket",
                "subset_tag",
                "subset_priority",
                "stage10_23_distance_to_accept",
                "distance_from_missed_beneficial",
            )
        }
        for row in subset
    ]
    write_csv(paths.subset_csv, subset_csv_rows)
    write_jsonl(paths.subset_jsonl, subset_csv_rows)
    write_jsonl(paths.features, features_rows)
    write_csv(paths.scores, score_rows)
    write_csv(paths.topk, curves)

    checks = {
        "policy_changed": False,
        "threshold_retuned": False,
        "new_accepts": 0,
        "stage10_main_table_unchanged": True,
        "labels_used_for_policy_execution": False,
        "labels_used_for_diagnostic_training": True,
        "ranker_threshold_source": "calibration_training_validation_selection_only",
        "i2pnet_used_for_training": False,
        "heldout_used_for_training": False,
        "second_downstream_used": False,
        "candidate_top_m_selection_executed": False,
        "stage21e_accept_merged_into_stage10_main_table": False,
        "subset_candidate_ids_unique": subset_summary["candidate_rows"] == subset_summary["unique_candidate_rows"],
        "subset_within_bounds_or_smoke": bool(args.max_rows)
        or (args.subset_min <= subset_summary["candidate_rows"] <= args.subset_max),
        "topk_has_required_k": set(K_VALUES).issubset({int(row["k"]) for row in curves}),
    }
    ready = (
        bool(features_rows)
        and checks["subset_candidate_ids_unique"]
        and checks["topk_has_required_k"]
        and not checks["policy_changed"]
        and not checks["threshold_retuned"]
        and checks["new_accepts"] == 0
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "ready": ready,
        "stage": STAGE,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_level": verdict["result_level"],
        "diagnostic_verdict": verdict,
        "subset_summary": subset_summary,
        "feature_diagnostics": feature_diagnostics,
        "ranker_summary": ranker_summary,
        "checks": checks,
        "claim_boundary": {
            "audit_only": True,
            "policy_changed": False,
            "threshold_retuned": False,
            "new_accepts": 0,
            "stage10_main_table_unchanged": True,
            "full_res_full_point_pilot_executed": True,
            "stage22_risk_moat_expansion_executed": False,
            "candidate_top_m_selection_executed": False,
            "second_downstream_d2_established": False,
        },
        "inputs": {
            "stage10_lock_report": rel(STAGE10_LOCK_REPORT),
            "stage10_locked_candidates": rel(STAGE10_LOCKED_CANDIDATES),
            "stage10_23_report": rel(STAGE10_23_REPORT),
            "stage10_23_nearest_neighbor_ambiguity": rel(STAGE10_23_NEAREST),
            "stage21b_report": rel(STAGE21B_REPORT),
            "stage21b_token_manifest": rel(STAGE21B_TOKEN_MANIFEST),
            "stage21c_report": rel(STAGE21C_REPORT),
            "stage21d_report": rel(STAGE21D_REPORT),
            "stage18i_report": rel(STAGE18I_REPORT),
            "stage10_dense_token_set": rel(STAGE10_DENSE_TOKEN_SET),
            "stage18i_dense_token_set": rel(STAGE18I_DENSE_TOKEN_SET),
            "stage10_multicam_cache": rel(STAGE10_MULTICAM_CACHE),
            "stage18i_multicam_cache": rel(STAGE18I_MULTICAM_CACHE),
        },
        "input_hashes": {
            "stage10_lock_report": sha256_file(STAGE10_LOCK_REPORT),
            "stage10_locked_candidates": sha256_file(STAGE10_LOCKED_CANDIDATES),
            "stage10_23_report": sha256_file(STAGE10_23_REPORT),
            "stage10_23_nearest_neighbor_ambiguity": sha256_file(STAGE10_23_NEAREST),
            "stage21b_report": sha256_file(STAGE21B_REPORT),
            "stage21b_token_manifest": sha256_file(STAGE21B_TOKEN_MANIFEST),
            "stage21c_report": sha256_file(STAGE21C_REPORT),
            "stage21c_full_audit": sha256_file(STAGE21C_FULL_AUDIT),
            "stage21c_i2pnet_audit": sha256_file(STAGE21C_I2PNET_AUDIT),
            "stage21d_report": sha256_file(STAGE21D_REPORT),
            "stage18i_report": sha256_file(STAGE18I_REPORT),
            "stage18i_policy_table": sha256_file(STAGE18I_POLICY_TABLE),
            "stage10_policy_table": sha256_file(STAGE10_POLICY_TABLE),
            "stage10_dense_token_set": sha256_file(STAGE10_DENSE_TOKEN_SET),
            "stage18i_dense_token_set": sha256_file(STAGE18I_DENSE_TOKEN_SET),
            "stage10_multicam_cache": sha256_file(STAGE10_MULTICAM_CACHE),
            "stage18i_multicam_cache": sha256_file(STAGE18I_MULTICAM_CACHE),
        },
        "outputs": {
            "subset_csv": rel(paths.subset_csv),
            "subset_jsonl": rel(paths.subset_jsonl),
            "features": rel(paths.features),
            "scores": rel(paths.scores),
            "topk_curve": rel(paths.topk),
            "report": rel(paths.report),
            "audit_md": rel(paths.audit_md),
        },
        "failures": feature_diagnostics.get("feature_failures", []),
    }
    write_json(paths.report, report)
    write_audit_md(paths.audit_md, report, curves)


if __name__ == "__main__":
    main()
