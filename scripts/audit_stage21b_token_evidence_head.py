#!/usr/bin/env python3
"""Train and audit the Stage21-B token-level evidence head.

Stage21-B is a methodization audit, not a Stage10 policy update.  It trains a
small token-set evidence model on calibration scenes, chooses a certificate
threshold from calibration scenes only, and audits the frozen certificate on
validation, held-out, full BEVCalib, and I2PNet-natural pools.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_META = DATA_ROOT / "nuscenes" / "v1.0-trainval"

STAGE10_POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
STAGE10_LOCKED_REPORT = OUTPUTS / "stage10_19_final_locked_full_audit_report.json"
STAGE10_DENSE_TOKEN_SET = OUTPUTS / "stage10_12_full_68298_v5_3_dense_token_set_dataset.jsonl"
STAGE10_DENSE_TOKEN_REPORT = OUTPUTS / "stage10_12_full_68298_v5_3_dense_token_set_dataset_report.json"
STAGE10_MULTICAM_CACHE = OUTPUTS / "stage10_12_full_68298_multicam_semantic_cache.jsonl"
STAGE18I_POLICY_TABLE = OUTPUTS / "stage18i_i2pnet_natural_frozen_policy_table.json"
STAGE18I_REPORT = OUTPUTS / "stage18i_i2pnet_natural_transfer_report.json"
STAGE18I_DENSE_TOKEN_SET = OUTPUTS / "stage18i_i2pnet_natural_v5_3_dense_token_set_dataset.jsonl"
STAGE18I_DENSE_TOKEN_REPORT = OUTPUTS / "stage18i_i2pnet_natural_v5_3_dense_token_set_dataset_report.json"
STAGE18I_MULTICAM_CACHE = OUTPUTS / "stage18i_i2pnet_natural_multicam_semantic_cache.jsonl"
STAGE21A_REPORT = OUTPUTS / "stage21a_certificate_compiler_report.json"
NUSCENES_SAMPLE = NUSCENES_META / "sample.json"
NUSCENES_SCENE = NUSCENES_META / "scene.json"

STAGE = "stage21b_token_evidence_head"
SEED = 20260701
EXPECTED_STAGE10_ROWS = 68_298
EXPECTED_STAGE18I_ROWS = 34_149
EXPECTED_STAGE10_ACCEPT = {"beneficial": 332, "harmful": 0, "no_risk_change": 0}
LABELS = ("beneficial", "harmful", "no_risk_change")
LABEL_CODE = {"missing": 0, "beneficial": 1, "harmful": 2, "no_risk_change": 3}
SCORE_NAMES = ("E_pos", "E_risk", "E_missing", "E_conflict", "E_secondary")

GROUPS = {
    "free_space": 0.0,
    "structure": 0.5,
    "target": 1.0,
    "uncertain": 0.25,
}
REASONS = (
    "top_risk",
    "top_positive",
    "semantic_transition",
    "temporal_inconsistent",
    "high_displacement",
    "stratified_background",
)
FORBIDDEN_EXECUTION_FIELDS = {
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

TOKEN_FEATURE_NAMES = (
    "sweep_id_scaled",
    "time_lag_scaled",
    "depth_scaled",
    "displacement_scaled",
    "current_group_code",
    "candidate_group_code",
    "target_core_margin",
    "support_margin",
    "free_space_margin",
    "edge_margin",
    "confidence_margin",
    "target_distance_margin",
    "support_distance_margin",
    "free_distance_margin",
    "depth_conflict_delta",
    "positive_score",
    "dense_margin",
    "dense_risk",
    *[f"reason_{name}" for name in REASONS],
)
AUX_FEATURE_NAMES = (
    "support_camera_count_scaled",
    "positive_camera_entropy_scaled",
    "low_confidence_semantic_ratio",
    "front_risk_token_fraction",
    "front_boundary_damage_tail_scaled",
    "front_semantic_damage_tail",
    "front_free_space_crossing_tail",
    "max_nonfront_risk",
    "max_free_space_gain",
    "max_support_gain",
    "max_target_gain",
    "missing_reason_count_scaled",
    "missing_semantic_flag",
    "missing_dense_flag",
    "missing_temporal_flag",
)


@dataclass
class ArtifactPaths:
    report: Path
    manifest: Path
    split_audit: Path
    calibration_curve: Path
    full_audit: Path
    i2pnet_audit: Path
    case_panel: Path
    audit_md: Path


@dataclass
class Certificate:
    tau_pos: float
    tau_risk: float
    tau_missing: float
    tau_conflict: float
    tau_secondary: float
    calibration_counts: dict[str, int]
    search_rank: int


class TokenEvidenceDataset(Dataset):
    def __init__(
        self,
        x: np.ndarray,
        mask: np.ndarray,
        aux: np.ndarray,
        targets: np.ndarray,
        token_targets: np.ndarray,
    ) -> None:
        self.x = torch.from_numpy(x)
        self.mask = torch.from_numpy(mask)
        self.aux = torch.from_numpy(aux)
        self.targets = torch.from_numpy(targets)
        self.token_targets = torch.from_numpy(token_targets)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x[idx], self.mask[idx], self.aux[idx], self.targets[idx], self.token_targets[idx]


class TokenEvidenceHead(nn.Module):
    def __init__(self, token_dim: int, aux_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.token_encoder = nn.Sequential(
            nn.Linear(token_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.token_pos_head = nn.Linear(hidden_dim, 1)
        self.token_risk_head = nn.Linear(hidden_dim, 1)
        self.candidate_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + aux_dim + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, len(SCORE_NAMES)),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor, aux: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.token_encoder(x)
        weights = mask.unsqueeze(-1)
        denom = weights.sum(dim=1).clamp_min(1.0)
        pooled_mean = (h * weights).sum(dim=1) / denom
        h_masked = h.masked_fill(weights <= 0, -1e6)
        pooled_max = torch.max(h_masked, dim=1).values
        pooled_max = torch.where(torch.isfinite(pooled_max), pooled_max, torch.zeros_like(pooled_max))
        token_pos_logits = self.token_pos_head(h).squeeze(-1)
        token_risk_logits = self.token_risk_head(h).squeeze(-1)
        pos_prob = torch.sigmoid(token_pos_logits) * mask
        risk_prob = torch.sigmoid(token_risk_logits) * mask
        pos_tail = pos_prob.topk(k=min(16, pos_prob.shape[1]), dim=1).values.mean(dim=1, keepdim=True)
        risk_tail = risk_prob.topk(k=min(16, risk_prob.shape[1]), dim=1).values.mean(dim=1, keepdim=True)
        candidate_input = torch.cat([pooled_mean, pooled_max, aux, pos_tail, risk_tail], dim=1)
        candidate_logits = self.candidate_head(candidate_input)
        return candidate_logits, token_pos_logits, token_risk_logits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-prefix", default="stage21b")
    parser.add_argument("--max-rows", type=int, default=0, help="0 means full policy table")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--min-calibration-accept", type=int, default=20)
    parser.add_argument("--max-case-panels", type=int, default=48)
    return parser.parse_args()


def artifact_paths(prefix: str) -> ArtifactPaths:
    return ArtifactPaths(
        report=OUTPUTS / f"{prefix}_token_evidence_head_report.json",
        manifest=OUTPUTS / f"{prefix}_token_manifest.jsonl",
        split_audit=OUTPUTS / f"{prefix}_training_split_audit.csv",
        calibration_curve=OUTPUTS / f"{prefix}_calibration_curve.csv",
        full_audit=OUTPUTS / f"{prefix}_full_policy_audit.csv",
        i2pnet_audit=OUTPUTS / f"{prefix}_i2pnet_transfer_audit.csv",
        case_panel=OUTPUTS / f"{prefix}_token_evidence_case_panel.jsonl",
        audit_md=OUTPUTS / f"{prefix}_token_evidence_audit.md",
    )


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


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{rel(path)}:{line_number} is not valid JSONL") from exc


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: list[str] = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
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
    if isinstance(value, dict):
        return {key: round_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [round_tree(item) for item in value]
    if isinstance(value, tuple):
        return [round_tree(item) for item in value]
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_float(value: Any, scale: float = 1.0, default: float = 0.0) -> float:
    try:
        result = float(value) / scale
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return float(max(min(result, 10.0), -10.0))


def clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def normalize_label(value: Any) -> str:
    text = str(value or "").strip()
    if text in LABELS:
        return text
    if text == "no_risk":
        return "no_risk_change"
    return "missing"


def load_policy_rows(path: Path, max_rows: int) -> list[dict[str, Any]]:
    rows = read_json(path).get("rows") or []
    if max_rows > 0:
        return rows[:max_rows]
    return rows


def load_scene_maps() -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    samples = json.loads(NUSCENES_SAMPLE.read_text(encoding="utf-8"))
    scenes = json.loads(NUSCENES_SCENE.read_text(encoding="utf-8"))
    scene_by_token = {
        str(row["token"]): {
            "scene_name": str(row.get("name") or row["token"]),
            "scene_description": str(row.get("description") or ""),
        }
        for row in scenes
    }
    sample_to_scene = {str(row["token"]): str(row.get("scene_token") or "") for row in samples}
    return sample_to_scene, scene_by_token


def scene_name_for(sample_token: str, sample_to_scene: dict[str, str], scene_by_token: dict[str, dict[str, str]]) -> str:
    scene_token = sample_to_scene.get(sample_token, "")
    return scene_by_token.get(scene_token, {"scene_name": "missing_scene"})["scene_name"]


def split_scenes(scene_names: list[str], seed: int) -> dict[str, str]:
    names = sorted(set(scene_names))
    rng = random.Random(seed)
    rng.shuffle(names)
    n_total = len(names)
    n_cal = int(round(n_total * 0.60))
    n_val = int(round(n_total * 0.20))
    cal = set(names[:n_cal])
    val = set(names[n_cal : n_cal + n_val])
    return {
        name: "calibration" if name in cal else "validation" if name in val else "heldout"
        for name in names
    }


def scene_overlap(split_assignment: dict[str, str]) -> bool:
    split_to_scenes: dict[str, set[str]] = {}
    for scene, split in split_assignment.items():
        split_to_scenes.setdefault(split, set()).add(scene)
    splits = list(split_to_scenes)
    for index, left in enumerate(splits):
        for right in splits[index + 1 :]:
            if split_to_scenes[left] & split_to_scenes[right]:
                return True
    return False


def row_missing_reasons(row: dict[str, Any]) -> set[str]:
    return {str(item) for item in (row.get("stage10_12_missing_evidence_reasons") or [])}


def row_slices(row: dict[str, Any]) -> set[str]:
    return {str(item) for item in (row.get("stage10_9_slice_memberships") or [])}


def row_num(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = row.get(key, default)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return default


def aux_features(row: dict[str, Any]) -> list[float]:
    reasons = row_missing_reasons(row)
    return [
        safe_float(row.get("support_camera_count_ge_0_20"), 6.0),
        safe_float(row.get("positive_camera_entropy"), 2.0),
        clip01(row_num(row, "low_confidence_semantic_ratio")),
        clip01(row_num(row, "front_risk_token_fraction")),
        safe_float(row.get("front_boundary_damage_tail"), 2.0),
        clip01(row_num(row, "front_semantic_damage_tail")),
        clip01(row_num(row, "front_free_space_crossing_tail")),
        clip01(row_num(row, "max_nonfront_risk")),
        clip01(max(0.0, row_num(row, "max_free_space_gain"))),
        clip01(max(0.0, row_num(row, "max_support_gain"))),
        clip01(max(0.0, row_num(row, "max_target_gain"))),
        min(1.0, len(reasons) / 3.0),
        1.0 if "semantic_missing_or_weak" in reasons else 0.0,
        1.0 if "dense_missing_or_unusable" in reasons else 0.0,
        1.0 if "temporal_incomplete" in reasons else 0.0,
    ]


def token_features(token: dict[str, Any]) -> list[float]:
    current_group = GROUPS.get(str(token.get("current_group") or ""), 0.25)
    candidate_group = GROUPS.get(str(token.get("candidate_group") or ""), 0.25)
    reasons = set(token.get("selection_reasons") or [])
    return [
        safe_float(token.get("sweep_id"), 9.0),
        safe_float(token.get("time_lag_s"), 0.5),
        safe_float(token.get("depth_m"), 80.0),
        safe_float(token.get("displacement_px"), 80.0),
        current_group,
        candidate_group,
        safe_float(token.get("target_core_margin")),
        safe_float(token.get("support_margin")),
        safe_float(token.get("free_space_margin")),
        safe_float(token.get("edge_margin")),
        safe_float(token.get("confidence_margin")),
        safe_float(token.get("target_distance_margin")),
        safe_float(token.get("support_distance_margin")),
        safe_float(token.get("free_distance_margin")),
        safe_float(token.get("depth_conflict_delta")),
        safe_float(token.get("positive_score")),
        safe_float(token.get("dense_margin")),
        safe_float(token.get("dense_risk")),
        *[1.0 if reason in reasons else 0.0 for reason in REASONS],
    ]


def token_weak_targets(token: dict[str, Any]) -> tuple[float, float]:
    current_group = str(token.get("current_group") or "")
    candidate_group = str(token.get("candidate_group") or "")
    positive_score = max(0.0, safe_float(token.get("positive_score")))
    dense_margin = max(0.0, safe_float(token.get("dense_margin")))
    dense_risk = max(0.0, safe_float(token.get("dense_risk")))
    free_pressure = max(0.0, safe_float(token.get("free_space_margin"))) + 0.5 * max(
        0.0, safe_float(token.get("free_distance_margin"))
    )
    depth_conflict = max(0.0, safe_float(token.get("depth_conflict_delta")))
    object_to_free = current_group in {"target", "structure"} and candidate_group == "free_space"
    positive = (
        (positive_score >= 0.018 or dense_margin >= 0.025)
        and candidate_group != "free_space"
        and dense_risk <= 0.22
        and free_pressure <= 0.22
        and not object_to_free
    )
    risk = dense_risk >= 0.28 or free_pressure >= 0.28 or depth_conflict >= 0.12 or object_to_free
    return (1.0 if positive else 0.0, 1.0 if risk else 0.0)


def policy_targets(row: dict[str, Any]) -> list[float]:
    label = normalize_label(row.get("R0_label_for_audit"))
    bucket = str(row.get("stage10_9_policy_bucket") or "")
    slices = row_slices(row)
    reasons = row_missing_reasons(row)
    positive = bucket == "R0_safe_accept"
    # The frozen safe-accept rows can still carry legacy diagnostic slice names
    # such as high_CAM_FRONT_risk_tail.  Those slices are not veto labels once
    # the frozen rule has accepted the row, so keep the weak-supervision heads
    # mutually consistent for accepted positives.
    risk = (not positive) and (label == "harmful" or bucket == "risk_conflict_defer")
    missing = (not positive) and (bool(reasons) or "low_confidence_semantic" in slices)
    conflict = (not positive) and ("non_front_risk_tail" in slices or row_num(row, "max_nonfront_risk") > 0.20)
    secondary = (not positive) and (bucket == "secondary_risk_defer" or "secondary_risk_like_no_risk" in slices)
    return [float(positive), float(risk), float(missing), float(conflict), float(secondary)]


def build_record(
    row: dict[str, Any],
    source: str,
    split_assignment: dict[str, str],
    sample_to_scene: dict[str, str],
    scene_by_token: dict[str, dict[str, str]],
) -> dict[str, Any]:
    sample_token = str(row.get("sample_token") or "")
    scene_name = scene_name_for(sample_token, sample_to_scene, scene_by_token)
    return {
        "candidate_id": str(row.get("candidate_id") or ""),
        "sample_token": sample_token,
        "scene_name": scene_name,
        "scene_split": split_assignment.get(scene_name, "unassigned"),
        "source": source,
        "audit_label": normalize_label(row.get("R0_label_for_audit")),
        "policy_bucket": str(row.get("stage10_9_policy_bucket") or ""),
        "missing_reasons": sorted(row_missing_reasons(row)),
        "slice_memberships": sorted(row_slices(row)),
        "targets": policy_targets(row),
        "aux_features": aux_features(row),
    }


def load_token_ids(path: Path, allowed_ids: set[str]) -> set[str]:
    found: set[str] = set()
    for row in iter_jsonl(path):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id in allowed_ids:
            found.add(candidate_id)
            if len(found) == len(allowed_ids):
                break
    return found


def token_payload_to_arrays(row: dict[str, Any], max_tokens: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    token_dim = len(TOKEN_FEATURE_NAMES)
    x = np.zeros((max_tokens, token_dim), dtype=np.float32)
    mask = np.zeros((max_tokens,), dtype=np.float32)
    token_targets = np.zeros((max_tokens, 2), dtype=np.float32)
    tokens = (row.get("dense_token_set") or {}).get("tokens") or []
    for idx, token in enumerate(tokens[:max_tokens]):
        x[idx] = np.asarray(token_features(token), dtype=np.float32)
        token_targets[idx] = np.asarray(token_weak_targets(token), dtype=np.float32)
        mask[idx] = 1.0
    return x, mask, token_targets


def load_stage10_training_arrays(
    token_path: Path,
    record_by_id: dict[str, dict[str, Any]],
    max_tokens: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    token_ids = set(record_by_id)
    x_rows: list[np.ndarray] = []
    mask_rows: list[np.ndarray] = []
    aux_rows: list[np.ndarray] = []
    target_rows: list[np.ndarray] = []
    token_target_rows: list[np.ndarray] = []
    candidate_ids: list[str] = []
    seen: set[str] = set()
    for row in iter_jsonl(token_path):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id not in token_ids or candidate_id in seen:
            continue
        x, mask, token_targets = token_payload_to_arrays(row, max_tokens)
        if mask.sum() <= 0:
            continue
        record = record_by_id[candidate_id]
        x_rows.append(x)
        mask_rows.append(mask)
        aux_rows.append(np.asarray(record["aux_features"], dtype=np.float32))
        target_rows.append(np.asarray(record["targets"], dtype=np.float32))
        token_target_rows.append(token_targets)
        candidate_ids.append(candidate_id)
        seen.add(candidate_id)
        if len(seen) == len(token_ids):
            break
    if not x_rows:
        return (
            np.zeros((0, max_tokens, len(TOKEN_FEATURE_NAMES)), dtype=np.float32),
            np.zeros((0, max_tokens), dtype=np.float32),
            np.zeros((0, len(AUX_FEATURE_NAMES)), dtype=np.float32),
            np.zeros((0, len(SCORE_NAMES)), dtype=np.float32),
            np.zeros((0, max_tokens, 2), dtype=np.float32),
            [],
        )
    return (
        np.stack(x_rows),
        np.stack(mask_rows),
        np.stack(aux_rows),
        np.stack(target_rows),
        np.stack(token_target_rows),
        candidate_ids,
    )


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def train_model(
    args: argparse.Namespace,
    x: np.ndarray,
    mask: np.ndarray,
    aux: np.ndarray,
    targets: np.ndarray,
    token_targets: np.ndarray,
    train_indices: np.ndarray,
) -> tuple[TokenEvidenceHead, dict[str, Any]]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    model = TokenEvidenceHead(x.shape[-1], aux.shape[-1], args.hidden_dim).to(device)
    if train_indices.size == 0:
        return model, {"failures": ["no calibration token rows available for training"], "device": str(device)}

    dataset = TokenEvidenceDataset(
        x[train_indices],
        mask[train_indices],
        aux[train_indices],
        targets[train_indices],
        token_targets[train_indices],
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    target_train = targets[train_indices]
    positives = np.maximum(target_train.sum(axis=0), 1.0)
    negatives = np.maximum(target_train.shape[0] - positives, 1.0)
    pos_weight = torch.from_numpy(np.clip(negatives / positives, 1.0, 50.0).astype(np.float32)).to(device)
    candidate_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    token_loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    history: list[dict[str, float]] = []
    for epoch in range(args.epochs):
        model.train()
        totals = {"candidate": 0.0, "token_pos": 0.0, "token_risk": 0.0, "total": 0.0}
        batches = 0
        for xb, mb, ab, yb, tb in loader:
            xb = xb.to(device)
            mb = mb.to(device)
            ab = ab.to(device)
            yb = yb.to(device)
            tb = tb.to(device)
            candidate_logits, token_pos_logits, token_risk_logits = model(xb, mb, ab)
            candidate_loss = candidate_loss_fn(candidate_logits, yb)
            token_pos_loss = (token_loss_fn(token_pos_logits, tb[:, :, 0]) * mb).sum() / mb.sum().clamp_min(1.0)
            token_risk_loss = (token_loss_fn(token_risk_logits, tb[:, :, 1]) * mb).sum() / mb.sum().clamp_min(1.0)
            loss = candidate_loss + 0.20 * token_pos_loss + 0.20 * token_risk_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            totals["candidate"] += float(candidate_loss.detach().cpu())
            totals["token_pos"] += float(token_pos_loss.detach().cpu())
            totals["token_risk"] += float(token_risk_loss.detach().cpu())
            totals["total"] += float(loss.detach().cpu())
            batches += 1
        history.append({key: round(value / max(batches, 1), 6) for key, value in totals.items()} | {"epoch": epoch + 1})
    report = {
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_tokens": args.max_tokens,
        "hidden_dim": args.hidden_dim,
        "training_rows": int(train_indices.size),
        "target_positive_counts": {
            name: int(target_train[:, idx].sum())
            for idx, name in enumerate(SCORE_NAMES)
        },
        "pos_weight": [round_float(float(item)) for item in pos_weight.detach().cpu().numpy()],
        "loss_history": history,
        "final_losses": history[-1] if history else {},
        "failures": [],
    }
    return model, report


@torch.no_grad()
def infer_arrays(
    model: TokenEvidenceHead,
    x: np.ndarray,
    mask: np.ndarray,
    aux: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    scores: list[np.ndarray] = []
    token_pos: list[np.ndarray] = []
    token_risk: list[np.ndarray] = []
    for start in range(0, x.shape[0], batch_size):
        xb = torch.from_numpy(x[start : start + batch_size]).to(device)
        mb = torch.from_numpy(mask[start : start + batch_size]).to(device)
        ab = torch.from_numpy(aux[start : start + batch_size]).to(device)
        logits, pos_logits, risk_logits = model(xb, mb, ab)
        candidate_scores = torch.sigmoid(logits)
        pos_prob = torch.sigmoid(pos_logits) * mb
        risk_prob = torch.sigmoid(risk_logits) * mb
        k = min(16, pos_prob.shape[1])
        pos_tail = pos_prob.topk(k=k, dim=1).values.mean(dim=1)
        risk_tail = risk_prob.topk(k=k, dim=1).values.mean(dim=1)
        combined = candidate_scores.clone()
        combined[:, 0] = 0.65 * candidate_scores[:, 0] + 0.35 * pos_tail
        combined[:, 1] = 0.65 * candidate_scores[:, 1] + 0.35 * risk_tail
        scores.append(combined.detach().cpu().numpy().astype(np.float32))
        token_pos.append(pos_prob.detach().cpu().numpy().astype(np.float32))
        token_risk.append(risk_prob.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(scores, axis=0), np.concatenate(token_pos, axis=0), np.concatenate(token_risk, axis=0)


def empty_scores(row_count: int) -> np.ndarray:
    scores = np.zeros((row_count, len(SCORE_NAMES)), dtype=np.float32)
    scores[:, 1] = 0.0
    scores[:, 2] = 1.0
    scores[:, 3] = 0.0
    scores[:, 4] = 0.0
    return scores


def metrics(labels: list[str], mask: np.ndarray) -> dict[str, int]:
    selected = [label for label, keep in zip(labels, mask) if keep]
    counts = Counter(selected)
    return {
        "accepted": int(mask.sum()),
        "beneficial": int(counts.get("beneficial", 0)),
        "harmful": int(counts.get("harmful", 0)),
        "no_risk_change": int(counts.get("no_risk_change", 0)),
        "missing": int(counts.get("missing", 0)),
    }


def contamination(metric: dict[str, int]) -> int:
    return int(metric.get("harmful", 0)) + int(metric.get("no_risk_change", 0)) + int(metric.get("missing", 0))


def certificate_mask(scores: np.ndarray, cert: Certificate) -> np.ndarray:
    return (
        (scores[:, 0] >= cert.tau_pos)
        & (scores[:, 1] <= cert.tau_risk)
        & (scores[:, 2] <= cert.tau_missing)
        & (scores[:, 3] <= cert.tau_conflict)
        & (scores[:, 4] <= cert.tau_secondary)
    )


def greedy_calibrate(
    scores: np.ndarray,
    labels: list[str],
    split_names: list[str],
    min_accept: int,
) -> tuple[Certificate | None, list[dict[str, Any]]]:
    calibration = np.asarray([split == "calibration" for split in split_names], dtype=bool)
    cal_scores = scores[calibration]
    cal_labels = [label for label, keep in zip(labels, calibration) if keep]
    if len(cal_labels) == 0:
        return None, []
    pos = cal_scores[:, 0]
    quantiles = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 0.995]
    tau_pos_values = sorted({float(np.quantile(pos, q)) for q in quantiles} | {0.50, 0.55, 0.60}, reverse=True)
    frontier: list[dict[str, Any]] = []
    candidates: list[Certificate] = []
    rank = 0
    labels_arr = np.asarray([LABEL_CODE.get(label, 0) for label in cal_labels], dtype=np.int8)
    for tau_pos in tau_pos_values:
        thresholds = np.ones(4, dtype=np.float32)
        active = cal_scores[:, 0] >= tau_pos
        used_dims: set[int] = set()
        for step in range(5):
            metric = metrics(cal_labels, active)
            rank += 1
            frontier.append(
                {
                    "rank": rank,
                    "step": step,
                    "tau_pos": tau_pos,
                    "tau_risk": thresholds[0],
                    "tau_missing": thresholds[1],
                    "tau_conflict": thresholds[2],
                    "tau_secondary": thresholds[3],
                    "calibration_accepted": metric["accepted"],
                    "calibration_beneficial": metric["beneficial"],
                    "calibration_harmful": metric["harmful"],
                    "calibration_no_risk_change": metric["no_risk_change"],
                    "calibration_missing": metric["missing"],
                }
            )
            if contamination(metric) == 0:
                if metric["accepted"] >= min_accept:
                    candidates.append(
                        Certificate(
                            tau_pos=float(tau_pos),
                            tau_risk=float(thresholds[0]),
                            tau_missing=float(thresholds[1]),
                            tau_conflict=float(thresholds[2]),
                            tau_secondary=float(thresholds[3]),
                            calibration_counts=metric,
                            search_rank=rank,
                        )
                    )
                break
            contam_mask = active & (labels_arr != LABEL_CODE["beneficial"])
            if not contam_mask.any():
                break
            best: tuple[tuple[int, int, int, int, int, int], int, float, np.ndarray] | None = None
            for dim_offset, dim in enumerate(range(1, 5)):
                if dim_offset in used_dims:
                    continue
                bad_values = cal_scores[contam_mask, dim]
                if bad_values.size == 0:
                    continue
                threshold_values = sorted(
                    {
                        float(np.quantile(bad_values, q))
                        for q in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.75)
                    }
                    | {0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70},
                    reverse=True,
                )
                for threshold in threshold_values:
                    if threshold >= thresholds[dim_offset]:
                        continue
                    trial = active & (cal_scores[:, dim] <= threshold)
                    trial_metric = metrics(cal_labels, trial)
                    removed_contam = contamination(metric) - contamination(trial_metric)
                    kept_beneficial = trial_metric["beneficial"]
                    accepted = trial_metric["accepted"]
                    trial_contam = contamination(trial_metric)
                    score = (
                        1 if trial_contam == 0 and accepted >= min_accept else 0,
                        1 if accepted >= min_accept else 0,
                        kept_beneficial,
                        removed_contam,
                        -trial_contam,
                        accepted,
                    )
                    if best is None or score > best[0]:
                        best = (score, dim_offset, float(threshold), trial)
            if best is None or np.array_equal(best[3], active):
                break
            thresholds[best[1]] = best[2]
            used_dims.add(best[1])
            active = best[3]
    if not candidates:
        return None, frontier
    selected = sorted(
        candidates,
        key=lambda cert: (
            -cert.calibration_counts["beneficial"],
            -cert.calibration_counts["accepted"],
            cert.tau_pos,
            cert.search_rank,
        ),
    )[0]
    return selected, frontier


def subthreshold_clean_certificate_diagnostic(
    scores: np.ndarray,
    records: list[dict[str, Any]],
    min_accept: int,
) -> dict[str, Any]:
    """Record tiny calibration-clean islands without using them for decisions."""

    labels = [record["audit_label"] for record in records]
    splits = [record["scene_split"] for record in records]
    calibration = np.asarray([split == "calibration" for split in splits], dtype=bool)
    beneficial = np.asarray([label == "beneficial" for label in labels], dtype=bool)
    contamination_mask = ~beneficial
    best: dict[str, Any] | None = None
    best_mask: np.ndarray | None = None
    for idx in np.where(calibration & beneficial)[0]:
        tau_pos = float(scores[idx, 0])
        thresholds = scores[idx, 1:5]
        cal_mask = calibration & (scores[:, 0] >= tau_pos) & np.all(scores[:, 1:5] <= thresholds, axis=1)
        if (cal_mask & contamination_mask).any():
            continue
        cal_counts = metrics(labels, cal_mask)
        full_mask = (scores[:, 0] >= tau_pos) & np.all(scores[:, 1:5] <= thresholds, axis=1)
        full_counts = metrics(labels, full_mask)
        candidate = {
            "diagnostic_only": True,
            "used_for_decision": False,
            "non_trivial_min_accept": int(min_accept),
            "non_trivial": cal_counts["accepted"] >= min_accept,
            "anchor_candidate_id": records[idx]["candidate_id"],
            "thresholds": {
                "tau_pos": tau_pos,
                "tau_risk": float(thresholds[0]),
                "tau_missing": float(thresholds[1]),
                "tau_conflict": float(thresholds[2]),
                "tau_secondary": float(thresholds[3]),
            },
            "calibration_counts": cal_counts,
            "full_counts_if_applied": full_counts,
        }
        if best is None or (
            cal_counts["beneficial"],
            -contamination(full_counts),
            full_counts["beneficial"],
            -full_counts["accepted"],
        ) > (
            best["calibration_counts"]["beneficial"],
            -contamination(best["full_counts_if_applied"]),
            best["full_counts_if_applied"]["beneficial"],
            -best["full_counts_if_applied"]["accepted"],
        ):
            best = candidate
            best_mask = full_mask
    if best is None:
        return {
            "diagnostic_only": True,
            "used_for_decision": False,
            "non_trivial_min_accept": int(min_accept),
            "non_trivial": False,
            "finding": "no_calibration_clean_subthreshold_island_found",
        }
    best["finding"] = (
        "subthreshold_clean_island_found"
        if not best["non_trivial"]
        else "diagnostic_found_non_trivial_island_not_selected"
    )
    if best_mask is not None:
        split_rows = {}
        for split in ("calibration", "validation", "heldout"):
            split_mask = np.asarray([record["scene_split"] == split for record in records], dtype=bool)
            split_rows[split] = metrics(
                [record["audit_label"] for record, keep in zip(records, split_mask) if keep],
                best_mask[split_mask],
            )
        best["split_counts_if_applied"] = split_rows
    return round_tree(best)


def result_level(full_counts: dict[str, int], heldout_counts: dict[str, int], i2pnet_counts: dict[str, int]) -> str:
    if contamination(full_counts) > 0 or contamination(heldout_counts) > 0:
        return "Fail"
    if full_counts["beneficial"] >= 332 and contamination(i2pnet_counts) == 0:
        return "A-level"
    if 150 <= full_counts["beneficial"] <= 331 and i2pnet_counts["beneficial"] > 0 and contamination(i2pnet_counts) == 0:
        return "B-level"
    if 20 <= full_counts["beneficial"] <= 149:
        return "C-level"
    return "Fail"


def counts_by_split(records: list[dict[str, Any]], masks: dict[str, np.ndarray] | None = None) -> list[dict[str, Any]]:
    rows = []
    for split in ("calibration", "validation", "heldout", "unassigned"):
        indices = [idx for idx, record in enumerate(records) if record["scene_split"] == split]
        if not indices:
            continue
        subset = [records[idx] for idx in indices]
        labels = [record["audit_label"] for record in subset]
        base = {
            "split": split,
            "scene_count": len({record["scene_name"] for record in subset}),
            "candidate_rows": len(subset),
            "token_available": int(sum(bool(record.get("token_available")) for record in subset)),
            "beneficial": int(sum(label == "beneficial" for label in labels)),
            "harmful": int(sum(label == "harmful" for label in labels)),
            "no_risk_change": int(sum(label == "no_risk_change" for label in labels)),
        }
        if masks:
            for name, mask in masks.items():
                submask = np.asarray([mask[idx] for idx in indices], dtype=bool)
                metric = metrics(labels, submask)
                for key, value in metric.items():
                    base[f"{name}_{key}"] = value
        rows.append(base)
    return rows


def build_audit_rows(
    records: list[dict[str, Any]],
    scores: np.ndarray,
    cert: Certificate | None,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    if cert is None:
        accept_mask = np.zeros(len(records), dtype=bool)
    else:
        accept_mask = certificate_mask(scores, cert)
    rows: list[dict[str, Any]] = []
    for idx, record in enumerate(records):
        flags = []
        if not record.get("token_available"):
            flags.append("missing_token_set")
        if accept_mask[idx]:
            flags.append("stage21b_accept")
        if record["audit_label"] != "beneficial" and accept_mask[idx]:
            flags.append("contamination")
        rows.append(
            {
                "candidate_id": record["candidate_id"],
                "sample_token": record["sample_token"],
                "source": record["source"],
                "scene_name": record["scene_name"],
                "split": record["scene_split"],
                "E_pos": scores[idx, 0],
                "E_risk": scores[idx, 1],
                "E_missing": scores[idx, 2],
                "E_conflict": scores[idx, 3],
                "E_secondary": scores[idx, 4],
                "stage21b_decision": "accept" if accept_mask[idx] else "defer",
                "audit_label": record["audit_label"],
                "bucket": record["policy_bucket"],
                "case_flags": flags,
            }
        )
    return rows, accept_mask


def score_i2pnet_stream(
    model: TokenEvidenceHead,
    records: list[dict[str, Any]],
    token_path: Path,
    max_tokens: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    score_matrix = empty_scores(len(records))
    index_by_id = {record["candidate_id"]: idx for idx, record in enumerate(records)}
    x_rows: list[np.ndarray] = []
    mask_rows: list[np.ndarray] = []
    aux_rows: list[np.ndarray] = []
    indices: list[int] = []

    def flush() -> None:
        if not x_rows:
            return
        x_np = np.stack(x_rows)
        mask_np = np.stack(mask_rows)
        aux_np = np.stack(aux_rows)
        scores_np, _, _ = infer_arrays(model, x_np, mask_np, aux_np, batch_size, device)
        for local_idx, score in zip(indices, scores_np):
            score_matrix[local_idx] = score
            records[local_idx]["token_available"] = True
        x_rows.clear()
        mask_rows.clear()
        aux_rows.clear()
        indices.clear()

    seen: set[str] = set()
    for row in iter_jsonl(token_path):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id not in index_by_id or candidate_id in seen:
            continue
        record_idx = index_by_id[candidate_id]
        x, mask, _ = token_payload_to_arrays(row, max_tokens)
        if mask.sum() <= 0:
            continue
        x_rows.append(x)
        mask_rows.append(mask)
        aux_rows.append(np.asarray(records[record_idx]["aux_features"], dtype=np.float32))
        indices.append(record_idx)
        seen.add(candidate_id)
        if len(x_rows) >= batch_size:
            flush()
    flush()
    return score_matrix


def select_case_ids(records: list[dict[str, Any]], scores: np.ndarray, accept_mask: np.ndarray, limit: int) -> list[str]:
    accepted = [idx for idx, keep in enumerate(accept_mask) if keep]
    contamination_cases = [idx for idx in accepted if records[idx]["audit_label"] != "beneficial"]
    beneficial_cases = [idx for idx in accepted if records[idx]["audit_label"] == "beneficial"]
    top_positive = sorted(range(len(records)), key=lambda idx: float(scores[idx, 0]), reverse=True)[: max(10, limit)]
    chosen: list[int] = []
    for group in (contamination_cases, beneficial_cases, top_positive):
        for idx in group:
            if idx not in chosen:
                chosen.append(idx)
            if len(chosen) >= limit:
                break
        if len(chosen) >= limit:
            break
    return [records[idx]["candidate_id"] for idx in chosen]


@torch.no_grad()
def score_one_token_payload(
    model: TokenEvidenceHead,
    row: dict[str, Any],
    record: dict[str, Any],
    max_tokens: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    x, mask, _ = token_payload_to_arrays(row, max_tokens)
    aux = np.asarray(record["aux_features"], dtype=np.float32)[None, :]
    _, token_pos, token_risk = infer_arrays(model, x[None, :, :], mask[None, :], aux, 1, device)
    tokens = ((row.get("dense_token_set") or {}).get("tokens") or [])[:max_tokens]
    return token_pos[0], token_risk[0], tokens


def write_case_panel(
    path: Path,
    model: TokenEvidenceHead,
    case_ids: list[str],
    stage10_records: list[dict[str, Any]],
    i2pnet_records: list[dict[str, Any]],
    stage10_scores: np.ndarray,
    i2pnet_scores: np.ndarray,
    token_paths: list[Path],
    max_tokens: int,
    device: torch.device,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record_by_id = {record["candidate_id"]: record for record in stage10_records + i2pnet_records}
    score_by_id = {
        record["candidate_id"]: stage10_scores[idx]
        for idx, record in enumerate(stage10_records)
    }
    score_by_id.update({record["candidate_id"]: i2pnet_scores[idx] for idx, record in enumerate(i2pnet_records)})
    remaining = set(case_ids)
    with path.open("w", encoding="utf-8") as handle:
        for token_path in token_paths:
            if not remaining:
                break
            for row in iter_jsonl(token_path):
                candidate_id = str(row.get("candidate_id") or "")
                if candidate_id not in remaining:
                    continue
                record = record_by_id[candidate_id]
                pos_scores, risk_scores, tokens = score_one_token_payload(model, row, record, max_tokens, device)
                top_pos = top_tokens(tokens, pos_scores, "positive")
                top_risk = top_tokens(tokens, risk_scores, "risk")
                payload = {
                    "schema_version": "calibguard.stage21b_token_evidence_case.v1",
                    "candidate_id": candidate_id,
                    "source": record["source"],
                    "audit_label": record["audit_label"],
                    "bucket": record["policy_bucket"],
                    "scores": {
                        name: float(score_by_id[candidate_id][idx])
                        for idx, name in enumerate(SCORE_NAMES)
                    },
                    "top_positive_tokens": top_pos,
                    "top_risk_tokens": top_risk,
                }
                handle.write(json.dumps(round_tree(payload), ensure_ascii=False) + "\n")
                remaining.remove(candidate_id)
                if not remaining:
                    break


def top_tokens(tokens: list[dict[str, Any]], scores: np.ndarray, score_name: str, limit: int = 8) -> list[dict[str, Any]]:
    order = np.argsort(-scores)[:limit]
    out: list[dict[str, Any]] = []
    for idx in order:
        if idx >= len(tokens):
            continue
        token = tokens[int(idx)]
        out.append(
            {
                f"{score_name}_score": float(scores[int(idx)]),
                "point_index": token.get("point_index"),
                "sweep_id": token.get("sweep_id"),
                "time_lag_s": token.get("time_lag_s"),
                "current_group": token.get("current_group"),
                "candidate_group": token.get("candidate_group"),
                "depth_m": token.get("depth_m"),
                "current_uv": token.get("current_uv"),
                "candidate_uv": token.get("candidate_uv"),
                "displacement_px": token.get("displacement_px"),
                "positive_score": token.get("positive_score"),
                "dense_margin": token.get("dense_margin"),
                "dense_risk": token.get("dense_risk"),
                "selection_reasons": token.get("selection_reasons"),
            }
        )
    return out


def markdown_report(report: dict[str, Any]) -> str:
    full = report.get("full_counts") or {}
    heldout = report.get("heldout_counts") or {}
    i2pnet = report.get("i2pnet_counts") or {}
    diagnostic = ((report.get("audit_findings") or {}).get("subthreshold_clean_certificate_diagnostic") or {})
    diagnostic_counts = diagnostic.get("calibration_counts") or {}
    lines = [
        "# Stage21-B token evidence head audit",
        "",
        "## Judgment",
        "",
        f"- Result level: `{report.get('result_level')}`.",
        f"- BEVCalib full Stage21-B certificate: {full.get('beneficial', 0)} beneficial / {full.get('harmful', 0)} harmful / {full.get('no_risk_change', 0)} no-risk.",
        f"- BEVCalib held-out Stage21-B certificate: {heldout.get('beneficial', 0)} beneficial / {heldout.get('harmful', 0)} harmful / {heldout.get('no_risk_change', 0)} no-risk.",
        f"- I2PNet-natural Stage21-B certificate: {i2pnet.get('beneficial', 0)} beneficial / {i2pnet.get('harmful', 0)} harmful / {i2pnet.get('no_risk_change', 0)} no-risk.",
        f"- Diagnostic subthreshold clean island: {diagnostic_counts.get('beneficial', 0)} calibration beneficial, decision-disabled below the non-trivial minimum.",
        "",
        "## Boundary",
        "",
        "- Stage21-B is a methodization audit, not a Stage10 policy update.",
        "- Training labels and buckets are used only for weak-supervision targets on calibration scenes.",
        "- Certificate thresholds are selected from calibration scenes only.",
        "- Validation, held-out, full BEVCalib, and I2PNet-natural rows are audit-only.",
        "- Stage10 main table remains the frozen 332 beneficial / 0 harmful / 0 no-risk result.",
        "",
    ]
    failures = report.get("failures") or []
    if failures:
        lines.extend(["## Failures", "", *(f"- {item}" for item in failures), ""])
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    paths = artifact_paths(args.output_prefix)
    failures: list[str] = []
    required = [
        STAGE10_POLICY_TABLE,
        STAGE10_LOCKED_REPORT,
        STAGE10_DENSE_TOKEN_SET,
        STAGE10_DENSE_TOKEN_REPORT,
        STAGE10_MULTICAM_CACHE,
        STAGE18I_POLICY_TABLE,
        STAGE18I_REPORT,
        STAGE18I_DENSE_TOKEN_SET,
        STAGE18I_DENSE_TOKEN_REPORT,
        STAGE18I_MULTICAM_CACHE,
        STAGE21A_REPORT,
        NUSCENES_SAMPLE,
        NUSCENES_SCENE,
    ]
    for path in required:
        if not path.exists():
            failures.append(f"missing input: {rel(path)}")
    if failures:
        raise SystemExit("\n".join(failures))

    sample_to_scene, scene_by_token = load_scene_maps()
    stage10_policy_rows = load_policy_rows(STAGE10_POLICY_TABLE, args.max_rows)
    stage18i_policy_rows = load_policy_rows(STAGE18I_POLICY_TABLE, args.max_rows)
    expected_stage10_rows = args.max_rows if args.max_rows > 0 else EXPECTED_STAGE10_ROWS
    expected_stage18i_rows = args.max_rows if args.max_rows > 0 else EXPECTED_STAGE18I_ROWS
    if len(stage10_policy_rows) != expected_stage10_rows:
        failures.append(f"Stage10 rows={len(stage10_policy_rows)}, expected {expected_stage10_rows}")
    if len(stage18i_policy_rows) != expected_stage18i_rows:
        failures.append(f"Stage18I rows={len(stage18i_policy_rows)}, expected {expected_stage18i_rows}")

    stage10_scenes = [
        scene_name_for(str(row.get("sample_token") or ""), sample_to_scene, scene_by_token)
        for row in stage10_policy_rows
    ]
    scene_assignment = split_scenes([scene for scene in stage10_scenes if scene != "missing_scene"], args.seed)
    overlap = scene_overlap(scene_assignment)
    if overlap:
        failures.append("scene split overlap detected")

    stage10_records = [
        build_record(row, "BEVCalib-natural", scene_assignment, sample_to_scene, scene_by_token)
        for row in stage10_policy_rows
    ]
    i2pnet_records = [
        build_record(row, "I2PNet-natural", scene_assignment, sample_to_scene, scene_by_token)
        for row in stage18i_policy_rows
    ]
    stage10_id_set = {record["candidate_id"] for record in stage10_records}
    i2pnet_id_set = {record["candidate_id"] for record in i2pnet_records}
    stage10_token_ids = load_token_ids(STAGE10_DENSE_TOKEN_SET, stage10_id_set)
    i2pnet_token_ids = load_token_ids(STAGE18I_DENSE_TOKEN_SET, i2pnet_id_set)
    for record in stage10_records:
        record["token_available"] = record["candidate_id"] in stage10_token_ids
    for record in i2pnet_records:
        record["token_available"] = record["candidate_id"] in i2pnet_token_ids

    paths.manifest.parent.mkdir(parents=True, exist_ok=True)
    with paths.manifest.open("w", encoding="utf-8") as handle:
        for record in stage10_records + i2pnet_records:
            item = {
                "schema_version": "calibguard.stage21b_token_manifest.v1",
                "candidate_id": record["candidate_id"],
                "sample_token": record["sample_token"],
                "source": record["source"],
                "scene_name": record["scene_name"],
                "scene_split": record["scene_split"],
                "token_available": bool(record["token_available"]),
                "training_role": "train" if record["source"] == "BEVCalib-natural" and record["scene_split"] == "calibration" else "audit",
                "policy_execution_features_only_prewriteback": True,
            }
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    token_record_by_id = {
        record["candidate_id"]: record
        for record in stage10_records
        if record["token_available"]
    }
    x, mask, aux, targets, token_targets, token_candidate_ids = load_stage10_training_arrays(
        STAGE10_DENSE_TOKEN_SET,
        token_record_by_id,
        args.max_tokens,
    )
    if x.shape[0] == 0:
        failures.append("no Stage21-B token arrays loaded")
    id_to_array_idx = {candidate_id: idx for idx, candidate_id in enumerate(token_candidate_ids)}
    train_indices = np.asarray(
        [
            id_to_array_idx[record["candidate_id"]]
            for record in stage10_records
            if record["candidate_id"] in id_to_array_idx and record["scene_split"] == "calibration"
        ],
        dtype=np.int64,
    )
    model, training_report = train_model(args, x, mask, aux, targets, token_targets, train_indices)
    failures.extend(training_report.get("failures", []))
    device = choose_device(args.device)
    model.to(device)
    token_scores, token_pos_maps, token_risk_maps = (
        infer_arrays(model, x, mask, aux, args.batch_size, device)
        if x.shape[0] > 0
        else (
            np.zeros((0, len(SCORE_NAMES)), dtype=np.float32),
            np.zeros((0, args.max_tokens), dtype=np.float32),
            np.zeros((0, args.max_tokens), dtype=np.float32),
        )
    )
    stage10_scores = empty_scores(len(stage10_records))
    stage10_record_index_by_id = {record["candidate_id"]: idx for idx, record in enumerate(stage10_records)}
    for candidate_id, array_idx in id_to_array_idx.items():
        record_idx = stage10_record_index_by_id[candidate_id]
        stage10_scores[record_idx] = token_scores[array_idx]

    labels = [record["audit_label"] for record in stage10_records]
    split_names = [record["scene_split"] for record in stage10_records]
    cert, frontier = greedy_calibrate(stage10_scores, labels, split_names, args.min_calibration_accept)
    subthreshold_diagnostic = subthreshold_clean_certificate_diagnostic(
        stage10_scores,
        stage10_records,
        args.min_calibration_accept,
    )

    full_rows, full_accept_mask = build_audit_rows(stage10_records, stage10_scores, cert)
    i2pnet_scores = score_i2pnet_stream(
        model,
        i2pnet_records,
        STAGE18I_DENSE_TOKEN_SET,
        args.max_tokens,
        args.batch_size,
        device,
    )
    i2pnet_rows, i2pnet_accept_mask = build_audit_rows(i2pnet_records, i2pnet_scores, cert)
    full_counts = metrics([record["audit_label"] for record in stage10_records], full_accept_mask)
    heldout_mask = np.asarray([record["scene_split"] == "heldout" for record in stage10_records], dtype=bool)
    heldout_counts = metrics(
        [record["audit_label"] for record, keep in zip(stage10_records, heldout_mask) if keep],
        full_accept_mask[heldout_mask],
    )
    validation_mask = np.asarray([record["scene_split"] == "validation" for record in stage10_records], dtype=bool)
    validation_counts = metrics(
        [record["audit_label"] for record, keep in zip(stage10_records, validation_mask) if keep],
        full_accept_mask[validation_mask],
    )
    calibration_mask = np.asarray([record["scene_split"] == "calibration" for record in stage10_records], dtype=bool)
    calibration_counts = metrics(
        [record["audit_label"] for record, keep in zip(stage10_records, calibration_mask) if keep],
        full_accept_mask[calibration_mask],
    )
    i2pnet_counts = metrics([record["audit_label"] for record in i2pnet_records], i2pnet_accept_mask)
    level = result_level(full_counts, heldout_counts, i2pnet_counts) if cert is not None else "Fail"

    write_csv(paths.full_audit, full_rows)
    write_csv(paths.i2pnet_audit, i2pnet_rows)
    write_csv(paths.calibration_curve, frontier)
    split_rows = counts_by_split(stage10_records, {"stage21b": full_accept_mask})
    write_csv(paths.split_audit, split_rows)
    case_ids = select_case_ids(stage10_records, stage10_scores, full_accept_mask, args.max_case_panels)
    case_ids.extend(
        candidate_id
        for candidate_id in select_case_ids(i2pnet_records, i2pnet_scores, i2pnet_accept_mask, max(8, args.max_case_panels // 4))
        if candidate_id not in set(case_ids)
    )
    write_case_panel(
        paths.case_panel,
        model,
        case_ids[: args.max_case_panels],
        stage10_records,
        i2pnet_records,
        stage10_scores,
        i2pnet_scores,
        [STAGE10_DENSE_TOKEN_SET, STAGE18I_DENSE_TOKEN_SET],
        args.max_tokens,
        device,
    )

    locked_report = read_json(STAGE10_LOCKED_REPORT)
    stage21a_report = read_json(STAGE21A_REPORT)
    locked_counts = locked_report.get("accepted_label_counts") or {}
    stage10_anchor_consistent = {
        "beneficial": int(locked_counts.get("beneficial", 0) or 0),
        "harmful": int(locked_counts.get("harmful", 0) or 0),
        "no_risk_change": int(locked_counts.get("no_risk", 0) or 0),
    } == EXPECTED_STAGE10_ACCEPT
    if not stage10_anchor_consistent and args.max_rows <= 0:
        failures.append("Stage10.19 main anchor is not 332/0/0")

    execution_feature_names = list(TOKEN_FEATURE_NAMES) + list(AUX_FEATURE_NAMES)
    forbidden_used = sorted(set(execution_feature_names) & FORBIDDEN_EXECUTION_FIELDS)
    if forbidden_used:
        failures.append(f"forbidden execution features used: {forbidden_used}")
    selected_certificate = (
        {
            "grammar": "accept iff E_pos >= tau_pos and all veto evidence scores are below frozen thresholds",
            "tau_pos": cert.tau_pos,
            "tau_risk": cert.tau_risk,
            "tau_missing": cert.tau_missing,
            "tau_conflict": cert.tau_conflict,
            "tau_secondary": cert.tau_secondary,
            "threshold_source": "calibration scenes only",
            "calibration_counts": cert.calibration_counts,
            "search_rank": cert.search_rank,
        }
        if cert is not None
        else {
            "grammar": "accept iff E_pos >= tau_pos and all veto evidence scores are below frozen thresholds",
            "threshold_source": "calibration scenes only",
            "certificate_found": False,
        }
    )
    coverage_audit = {
        "stage10_policy_rows": len(stage10_records),
        "stage10_token_rows_available": int(sum(record["token_available"] for record in stage10_records)),
        "stage10_missing_token_rows": int(sum(not record["token_available"] for record in stage10_records)),
        "i2pnet_policy_rows": len(i2pnet_records),
        "i2pnet_token_rows_available": int(sum(record["token_available"] for record in i2pnet_records)),
        "i2pnet_missing_token_rows": int(sum(not record["token_available"] for record in i2pnet_records)),
        "missing_token_policy": "defer via E_missing=1.0",
    }
    checks = {
        "policy_changed": False,
        "stage10_main_table_unchanged": True,
        "stage10_main_anchor_consistent": stage10_anchor_consistent or args.max_rows > 0,
        "labels_used_for_training": True,
        "labels_used_for_policy_execution": False,
        "buckets_used_for_training_targets": True,
        "buckets_used_for_policy_execution": False,
        "threshold_retuned": False,
        "threshold_source_calibration_only": True,
        "full_pool_used_for_training": False,
        "full_pool_used_for_threshold_selection": False,
        "validation_used_for_threshold_selection": False,
        "heldout_used_for_threshold_selection": False,
        "i2pnet_used_for_training": False,
        "i2pnet_used_for_threshold_selection": False,
        "scene_split_overlap": overlap,
        "forbidden_execution_fields_used": forbidden_used,
        "compiler_completed": True,
        "certificate_found": cert is not None,
    }
    report = {
        "schema_version": "calibguard.stage21b_token_evidence_head.v1",
        "ready": not failures,
        "stage": STAGE,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "result_level": level,
        "coverage_audit": coverage_audit,
        "scene_split_audit": split_rows,
        "training_config": training_report,
        "model": {
            "architecture": "token MLP + masked pooling + five evidence heads",
            "token_feature_names": execution_feature_names,
            "target_names": SCORE_NAMES,
            "weak_supervision_sources": [
                "R0_label_for_audit",
                "stage10_9_policy_bucket",
                "stage10_12_missing_evidence_reasons",
                "stage10_9_slice_memberships",
            ],
        },
        "selected_certificate": selected_certificate,
        "threshold_source": "calibration scenes only",
        "audit_findings": {
            "non_trivial_calibration_clean_certificate_found": cert is not None,
            "finding": "no_non_trivial_calibration_clean_certificate_found" if cert is None else "certificate_found",
            "subthreshold_clean_certificate_diagnostic": subthreshold_diagnostic,
        },
        "calibration_counts": calibration_counts,
        "validation_counts": validation_counts,
        "heldout_counts": heldout_counts,
        "full_counts": full_counts,
        "i2pnet_counts": i2pnet_counts,
        "checks": checks,
        "leakage_checks": {
            "execution_feature_names": execution_feature_names,
            "forbidden_execution_fields": sorted(FORBIDDEN_EXECUTION_FIELDS),
            "forbidden_execution_fields_used": forbidden_used,
            "labels_or_buckets_in_execution_features": False,
            "labels_used_for_training_targets": True,
            "labels_used_for_policy_execution": False,
        },
        "claim_boundary": {
            "methodization_audit": True,
            "stage10_policy_changed": False,
            "policy_changed": False,
            "threshold_retuned": False,
            "stage10_main_table_unchanged": True,
            "stage21b_accept_merged_into_stage10_main_table": False,
            "labels_used_for_training": True,
            "labels_used_for_policy_execution": False,
            "full_pool_used_for_training": False,
            "full_pool_used_for_threshold_selection": False,
            "heldout_used_for_training": False,
            "heldout_used_for_threshold_selection": False,
            "i2pnet_used_for_training": False,
            "i2pnet_used_for_threshold_selection": False,
            "stage21a_remains_boundary_evidence": stage21a_report.get("result_level") == "Fail",
            "main_method_candidate_only_if_a_level": level == "A-level",
        },
        "inputs": {rel(path): sha256_file(path) for path in required},
        "outputs": {
            "report": rel(paths.report),
            "manifest": rel(paths.manifest),
            "training_split_audit": rel(paths.split_audit),
            "calibration_curve": rel(paths.calibration_curve),
            "full_policy_audit": rel(paths.full_audit),
            "i2pnet_transfer_audit": rel(paths.i2pnet_audit),
            "case_panel": rel(paths.case_panel),
            "audit_md": rel(paths.audit_md),
        },
        "failures": failures,
    }
    write_json(paths.report, report)
    paths.audit_md.parent.mkdir(parents=True, exist_ok=True)
    paths.audit_md.write_text(markdown_report(report), encoding="utf-8")


if __name__ == "__main__":
    main()
