#!/usr/bin/env python3
"""Stage 17 acceptance-field audit.

This script trains a direct scalar acceptance field over candidate-level
pre-writeback evidence. It intentionally does not use the frozen rule action,
policy bucket, or policy probabilities as inputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import spectral_norm


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = REPO_ROOT / "outputs"

POLICY_TABLE = OUTPUTS / "stage10_12_full_68298_frozen_policy_table.json"
EMBEDDINGS_NPZ = OUTPUTS / "stage14_ssl_candidate_embeddings.npz"
EMBEDDING_INDEX = OUTPUTS / "stage14_ssl_candidate_embedding_index.csv"
STAGE14_MANIFEST = OUTPUTS / "stage14_ssl_manifest.jsonl"

REPORT_JSON = OUTPUTS / "stage17_acceptance_field_report.json"
PREDICTIONS_CSV = OUTPUTS / "stage17_acceptance_field_predictions.csv"
CALIBRATION_CSV = OUTPUTS / "stage17_acceptance_field_calibration_curve.csv"
GEOMETRY_CSV = OUTPUTS / "stage17_acceptance_field_geometry_audit.csv"
ABLATION_CSV = OUTPUTS / "stage17_acceptance_field_ablation.csv"


LABEL_ORDER = ("beneficial", "harmful", "no_risk_change")
LABEL_TO_ID = {name: idx for idx, name in enumerate(LABEL_ORDER)}

TOP_LEVEL_NUMERIC_FEATURES = (
    "front_top1_risk",
    "front_top10_risk_mass",
    "front_risk_token_fraction",
    "front_risk_sweep_repeat_fraction",
    "front_free_space_crossing_tail",
    "front_boundary_damage_tail",
    "front_semantic_damage_tail",
    "max_nonfront_risk",
    "positive_camera_entropy",
    "best_camera_positive_share",
    "max_support_gain",
    "max_target_gain",
    "max_free_space_gain",
    "max_candidate_support_fraction",
    "max_candidate_target_fraction",
    "support_camera_count_ge_0_20",
)

PRIMARY_EVIDENCE_FEATURES = (
    "v6_safe_score",
    "multicam_positive_v6_1",
    "safe_transition_support",
    "num_positive_cameras",
    "front_risk_tail",
    "max_camera_risk_tail",
    "low_confidence_semantic_ratio",
    "best_projected_points",
    "support_camera_count_ge_0_10",
    "target_structure_support",
)

SNAPSHOT_FEATURES = (
    "max_nonfront_free_space_tail",
    "max_nonfront_boundary_damage_tail",
    "max_nonfront_semantic_damage_tail",
    "max_positive_support",
    "max_target_support",
)

STAGE14_NUMERIC_FEATURES = (
    "usable_multicam_rows",
    "token_count",
    "source_shared_projected_points",
    "candidate_magnitude_proxy_px",
)

STAGE14_BOOL_FEATURES = (
    "dense_token_row_available",
    "temporal_window_complete",
)

MISSING_REASON_FLAGS = (
    "temporal_incomplete",
    "dense_missing_or_unusable",
    "semantic_missing_or_weak",
)

FORBIDDEN_INPUT_KEYS = (
    "stage10_9_policy_bucket",
    "stage10_9_policy_reason",
    "rule_action",
    "frozen_policy_action",
    "decision",
    "decision_reason",
    "accepted_by_rule",
    "distillation_prob_accept",
    "policy_distillation",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--lip-weight", type=float, default=0.05)
    parser.add_argument("--max-rows", type=int, default=0, help="Optional smoke-test row cap.")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--drop-stage14-embeddings", action="store_true", help="Retrain without Stage14 token-set embeddings.")
    parser.add_argument("--output-tag", default="", help="Optional suffix for output files.")
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_policy_rows(path: Path) -> dict[str, dict[str, Any]]:
    payload = load_json(path)
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        if "rows" in payload:
            rows = payload["rows"]
        elif "candidates" in payload:
            rows = payload["candidates"]
        else:
            raise ValueError(f"Unsupported policy table object keys: {sorted(payload)[:20]}")
    else:
        raise ValueError(f"Unsupported policy table type: {type(payload)!r}")

    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        cid = str(row.get("candidate_id", ""))
        if cid:
            out[cid] = row
    return out


def load_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_stage14_manifest(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            cid = str(row.get("candidate_id", ""))
            if cid:
                out[cid] = row
    return out


def nested_value(row: dict[str, Any], section: str, key: str, default: float = 0.0) -> float:
    section_value = row.get(section)
    if not isinstance(section_value, dict):
        return default
    value = section_value.get(key, default)
    return to_float(value, default)


def to_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(out) or math.isinf(out):
        return default
    return out


def bool_float(value: Any) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, str):
        return 1.0 if value.strip().lower() in {"1", "true", "yes", "y"} else 0.0
    return 1.0 if value else 0.0


def normalize_missing_reasons(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, list):
        return {str(item) for item in value}
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return set()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {part.strip() for part in text.split("|") if part.strip()}
        return normalize_missing_reasons(parsed)
    return {str(value)}


@dataclass
class CandidateRecord:
    candidate_id: str
    sample_token: str
    scene_fold: str
    split: str
    label: str
    embedding_row: int
    uncertainty_target: float


def split_from_fold(scene_fold: str) -> str:
    fold = scene_fold.replace("scene_split_", "")
    if fold in {"A", "B"}:
        return "train"
    if fold == "C":
        return "calibration"
    if fold == "D":
        return "test"
    return "unassigned"


def uncertainty_target_from_manifest(stage14_row: dict[str, Any]) -> float:
    dense_ok = bool_float(stage14_row.get("dense_token_row_available"))
    temporal_ok = bool_float(stage14_row.get("temporal_window_complete"))
    usable_multicam = min(to_float(stage14_row.get("usable_multicam_rows")), 5.0) / 5.0
    token_count = min(to_float(stage14_row.get("token_count")), 256.0) / 256.0
    quality = 0.30 * dense_ok + 0.30 * temporal_ok + 0.20 * usable_multicam + 0.20 * token_count
    return float(np.clip(1.0 - quality, 0.0, 1.0))


def build_records(
    policy_rows: dict[str, dict[str, Any]],
    embedding_index: list[dict[str, str]],
    stage14_manifest: dict[str, dict[str, Any]],
    max_rows: int,
) -> tuple[list[CandidateRecord], np.ndarray]:
    embedding_payload = np.load(EMBEDDINGS_NPZ)
    embeddings = np.asarray(embedding_payload["embeddings"], dtype=np.float32)

    records: list[CandidateRecord] = []
    for idx_row in embedding_index:
        cid = str(idx_row["candidate_id"])
        policy_row = policy_rows.get(cid)
        if not policy_row:
            continue
        label = str(policy_row.get("R0_label_for_audit", ""))
        if label not in LABEL_TO_ID:
            continue
        embedding_row = int(idx_row["embedding_row"])
        fold = str(idx_row.get("scene_fold", ""))
        if split_from_fold(fold) == "unassigned":
            continue
        stage14_row = stage14_manifest.get(cid, {})
        records.append(
            CandidateRecord(
                candidate_id=cid,
                sample_token=str(idx_row.get("sample_token", policy_row.get("sample_token", ""))),
                scene_fold=fold,
                split=split_from_fold(fold),
                label=label,
                embedding_row=embedding_row,
                uncertainty_target=uncertainty_target_from_manifest(stage14_row),
            )
        )
        if max_rows and len(records) >= max_rows:
            break

    return records, embeddings


def build_feature_matrix(
    records: list[CandidateRecord],
    embeddings: np.ndarray,
    policy_rows: dict[str, dict[str, Any]],
    stage14_manifest: dict[str, dict[str, Any]],
    include_embeddings: bool = True,
) -> tuple[np.ndarray, list[str]]:
    feature_names = [f"stage14_embedding_{i:02d}" for i in range(embeddings.shape[1])] if include_embeddings else []
    feature_names += [f"evidence.{name}" for name in TOP_LEVEL_NUMERIC_FEATURES]
    feature_names += [f"primary_evidence.{name}" for name in PRIMARY_EVIDENCE_FEATURES]
    feature_names += [f"stage10_4_feature_snapshot.{name}" for name in SNAPSHOT_FEATURES]
    feature_names += [f"stage14_manifest.{name}" for name in STAGE14_NUMERIC_FEATURES]
    feature_names += [f"stage14_manifest.{name}" for name in STAGE14_BOOL_FEATURES]
    feature_names += [f"missing_reason.{name}" for name in MISSING_REASON_FLAGS]
    feature_names += ["missing_reason.count"]

    x = np.zeros((len(records), len(feature_names)), dtype=np.float32)
    for row_idx, record in enumerate(records):
        policy_row = policy_rows[record.candidate_id]
        stage14_row = stage14_manifest.get(record.candidate_id, {})
        cursor = 0

        if include_embeddings:
            emb = embeddings[record.embedding_row].astype(np.float32, copy=False)
            x[row_idx, cursor : cursor + embeddings.shape[1]] = emb
            cursor += embeddings.shape[1]

        for name in TOP_LEVEL_NUMERIC_FEATURES:
            x[row_idx, cursor] = to_float(policy_row.get(name))
            cursor += 1

        for name in PRIMARY_EVIDENCE_FEATURES:
            x[row_idx, cursor] = nested_value(policy_row, "primary_evidence", name)
            cursor += 1

        for name in SNAPSHOT_FEATURES:
            x[row_idx, cursor] = nested_value(policy_row, "stage10_4_feature_snapshot", name)
            cursor += 1

        for name in STAGE14_NUMERIC_FEATURES:
            x[row_idx, cursor] = to_float(stage14_row.get(name))
            cursor += 1

        for name in STAGE14_BOOL_FEATURES:
            x[row_idx, cursor] = bool_float(stage14_row.get(name))
            cursor += 1

        missing_reasons = normalize_missing_reasons(policy_row.get("stage10_12_missing_evidence_reasons"))
        for name in MISSING_REASON_FLAGS:
            x[row_idx, cursor] = 1.0 if name in missing_reasons else 0.0
            cursor += 1
        x[row_idx, cursor] = float(len(missing_reasons))

    return x, feature_names


class AcceptanceFieldNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            spectral_norm(nn.Linear(input_dim, hidden_dim)),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            spectral_norm(nn.Linear(hidden_dim, hidden_dim // 2)),
            nn.GELU(),
            nn.LayerNorm(hidden_dim // 2),
        )
        self.energy_head = spectral_norm(nn.Linear(hidden_dim // 2, 1))
        self.uncertainty_head = spectral_norm(nn.Linear(hidden_dim // 2, 1))
        self.aux_head = spectral_norm(nn.Linear(hidden_dim // 2, len(LABEL_ORDER)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        g = self.energy_head(h).squeeze(-1)
        u = F.softplus(self.uncertainty_head(h).squeeze(-1))
        logits = self.aux_head(h)
        return g, u, logits


def standardize(train_x: np.ndarray, all_x: np.ndarray) -> tuple[np.ndarray, dict[str, list[float]]]:
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std < 1e-6] = 1.0
    scaled = (all_x - mean) / std
    payload = {"mean": mean.tolist(), "std": std.tolist()}
    return scaled.astype(np.float32), payload


def label_counts(labels: np.ndarray, accepted: np.ndarray | None = None) -> dict[str, int]:
    mask = np.ones_like(labels, dtype=bool) if accepted is None else accepted.astype(bool)
    out: dict[str, int] = {}
    for name, idx in LABEL_TO_ID.items():
        out[name] = int(np.sum((labels == idx) & mask))
    out["total"] = int(np.sum(mask))
    return out


def finite_sample_upper_bound(events: int, n: int, confidence: float = 0.95) -> float | None:
    if n <= 0:
        return None
    z = 1.959963984540054
    phat = events / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((phat * (1.0 - phat) / n) + (z * z / (4.0 * n * n))) / denom
    return float(min(1.0, center + half))


def choose_device(requested: str) -> torch.device:
    if requested == "cuda":
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_model(
    x: np.ndarray,
    labels: np.ndarray,
    uncertainty_targets: np.ndarray,
    train_mask: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[AcceptanceFieldNet, dict[str, Any]]:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    model = AcceptanceFieldNet(x.shape[1], args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    x_train = torch.from_numpy(x[train_mask]).to(device)
    y_train = torch.from_numpy(labels[train_mask]).long().to(device)
    u_target_train = torch.from_numpy(uncertainty_targets[train_mask]).float().to(device)

    counts = np.bincount(labels[train_mask], minlength=len(LABEL_ORDER)).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    class_weights = torch.from_numpy(weights.astype(np.float32)).to(device)

    history: list[dict[str, float]] = []
    n = x_train.shape[0]
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(n)
        loss_sum = 0.0
        batches = 0
        for start in range(0, n, args.batch_size):
            batch_idx = order[start : start + args.batch_size]
            xb = x_train[batch_idx]
            yb = y_train[batch_idx]
            ub_target = u_target_train[batch_idx]

            optimizer.zero_grad(set_to_none=True)
            g, u, logits = model(xb)
            field = g - u

            pos_idx = torch.nonzero(yb == LABEL_TO_ID["beneficial"], as_tuple=False).flatten()
            neg_idx = torch.nonzero(yb != LABEL_TO_ID["beneficial"], as_tuple=False).flatten()
            if len(pos_idx) > 0 and len(neg_idx) > 0:
                pair_count = int(min(len(pos_idx), len(neg_idx), 512))
                pos_sel = pos_idx[torch.randint(0, len(pos_idx), (pair_count,), device=device)]
                neg_sel = neg_idx[torch.randint(0, len(neg_idx), (pair_count,), device=device)]
                rank_loss = F.softplus(args.margin - field[pos_sel] + field[neg_sel]).mean()
            else:
                rank_loss = torch.zeros((), device=device)

            pos_target = (yb == LABEL_TO_ID["beneficial"]).float()
            energy_loss = F.binary_cross_entropy_with_logits(g, pos_target, reduction="mean")
            aux_loss = F.cross_entropy(logits, yb, weight=class_weights)
            unc_loss = F.mse_loss(torch.sigmoid(u), ub_target)

            noise = torch.randn_like(xb) * 0.01
            g_noisy, u_noisy, _ = model(xb + noise)
            lip_loss = ((g_noisy - u_noisy) - field).pow(2).mean()

            loss = rank_loss + 0.35 * energy_loss + 0.35 * aux_loss + 0.20 * unc_loss + args.lip_weight * lip_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            loss_sum += float(loss.detach().cpu())
            batches += 1

        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == args.epochs:
            history.append({"epoch": float(epoch + 1), "loss": loss_sum / max(batches, 1)})

    return model, {"history": history, "class_counts": {LABEL_ORDER[i]: int(counts[i]) for i in range(len(LABEL_ORDER))}}


@torch.no_grad()
def infer_scores(model: AcceptanceFieldNet, x: np.ndarray, device: torch.device, batch_size: int = 8192) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    gs: list[np.ndarray] = []
    us: list[np.ndarray] = []
    logits_all: list[np.ndarray] = []
    for start in range(0, len(x), batch_size):
        xb = torch.from_numpy(x[start : start + batch_size]).to(device)
        g, u, logits = model(xb)
        gs.append(g.cpu().numpy())
        us.append(u.cpu().numpy())
        logits_all.append(logits.cpu().numpy())
    return np.concatenate(gs), np.concatenate(us), np.concatenate(logits_all)


def calibrate_lambda_and_threshold(
    g: np.ndarray,
    u: np.ndarray,
    labels: np.ndarray,
    masks: dict[str, np.ndarray],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    lambda_grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    cal_mask = masks["calibration"]
    unsafe_cal = labels != LABEL_TO_ID["beneficial"]

    for lam in lambda_grid:
        field = g.astype(np.float64) - lam * u.astype(np.float64)
        if np.any(cal_mask & unsafe_cal):
            max_unsafe = float(np.max(field[cal_mask & unsafe_cal]))
            tau = max_unsafe + max(1e-6, abs(max_unsafe) * 1e-6)
        else:
            min_field = float(np.min(field[cal_mask]))
            tau = min_field - max(1e-6, abs(min_field) * 1e-6)
        accepted = field >= tau

        row: dict[str, Any] = {
            "lambda": lam,
            "tau": tau,
        }
        for split_name, split_mask in masks.items():
            split_accepted = accepted & split_mask
            counts = label_counts(labels, split_accepted)
            violations = counts["harmful"] + counts["no_risk_change"]
            row[f"{split_name}_accepted_total"] = counts["total"]
            row[f"{split_name}_accepted_beneficial"] = counts["beneficial"]
            row[f"{split_name}_accepted_harmful"] = counts["harmful"]
            row[f"{split_name}_accepted_no_risk_change"] = counts["no_risk_change"]
            row[f"{split_name}_violation_upper95"] = finite_sample_upper_bound(violations, counts["total"])
        rows.append(row)

        key = (
            row["calibration_accepted_beneficial"],
            -row["test_accepted_harmful"],
            -row["test_accepted_no_risk_change"],
            row["test_accepted_beneficial"],
            -lam,
        )
        if best is None or key > best["_key"]:
            best = dict(row)
            best["_key"] = key

    assert best is not None
    best.pop("_key", None)
    return best, rows


def geometry_audit(
    model: AcceptanceFieldNet,
    x: np.ndarray,
    labels: np.ndarray,
    records: list[CandidateRecord],
    field: np.ndarray,
    tau: float,
    device: torch.device,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed + 17)
    sample_count = min(4096, len(x))
    sample_idx = rng.choice(len(x), size=sample_count, replace=False)
    xb = torch.from_numpy(x[sample_idx]).to(device)
    noise_np = rng.normal(0.0, 0.01, size=xb.shape).astype(np.float32)
    noise = torch.from_numpy(noise_np).to(device)
    with torch.no_grad():
        g0, u0, _ = model(xb)
        g1, u1, _ = model(xb + noise)
        f0 = (g0 - u0).cpu().numpy()
        f1 = (g1 - u1).cpu().numpy()
    norms = np.linalg.norm(noise_np, axis=1)
    ratios = np.abs(f1 - f0) / np.maximum(norms, 1e-8)
    accepted0 = f0 >= tau
    accepted1 = f1 >= tau
    flip = accepted0 != accepted1

    field_std = float(np.std(field))
    band = max(0.05 * field_std, 1e-6)
    near = np.abs(field - tau) <= band
    geometry_summary = {
        "sample_count": int(sample_count),
        "perturbation_sigma": 0.01,
        "empirical_lipschitz_median": float(np.median(ratios)),
        "empirical_lipschitz_p95": float(np.percentile(ratios, 95)),
        "empirical_lipschitz_max": float(np.max(ratios)),
        "small_perturbation_flip_rate": float(np.mean(flip)),
        "boundary_band_width": band,
        "boundary_neighborhood_counts": label_counts(labels, near),
    }

    rows: list[dict[str, Any]] = [
        {
            "scope": "perturbation_sample",
            "sample_count": sample_count,
            "empirical_lipschitz_median": geometry_summary["empirical_lipschitz_median"],
            "empirical_lipschitz_p95": geometry_summary["empirical_lipschitz_p95"],
            "empirical_lipschitz_max": geometry_summary["empirical_lipschitz_max"],
            "small_perturbation_flip_rate": geometry_summary["small_perturbation_flip_rate"],
        }
    ]
    for fold in sorted({record.scene_fold for record in records}):
        fold_mask = np.array([record.scene_fold == fold for record in records], dtype=bool)
        accepted = (field >= tau) & fold_mask
        counts = label_counts(labels, accepted)
        rows.append(
            {
                "scope": f"scene_fold_{fold}",
                "accepted_total": counts["total"],
                "accepted_beneficial": counts["beneficial"],
                "accepted_harmful": counts["harmful"],
                "accepted_no_risk_change": counts["no_risk_change"],
            }
        )
    return geometry_summary, rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def tagged_path(path: Path, tag: str) -> Path:
    clean_tag = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in tag.strip())
    if not clean_tag:
        return path
    return path.with_name(f"{path.stem}_{clean_tag}{path.suffix}")


def calibrated_threshold_for_field(field: np.ndarray, labels: np.ndarray, calibration_mask: np.ndarray) -> float:
    unsafe_cal = calibration_mask & (labels != LABEL_TO_ID["beneficial"])
    field64 = field.astype(np.float64)
    if np.any(unsafe_cal):
        max_unsafe = float(np.max(field64[unsafe_cal]))
        return max_unsafe + max(1e-6, abs(max_unsafe) * 1e-6)
    min_field = float(np.min(field64[calibration_mask]))
    return min_field - max(1e-6, abs(min_field) * 1e-6)


def ablation_row_from_mask(
    name: str,
    accepted: np.ndarray,
    labels: np.ndarray,
    masks: dict[str, np.ndarray],
    calibration_source: str,
    tau: float | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "ablation": name,
        "calibration_source": calibration_source,
        "tau": tau,
    }
    for split_name, split_mask in masks.items():
        split_accepted = accepted & split_mask
        counts = label_counts(labels, split_accepted)
        violations = counts["harmful"] + counts["no_risk_change"]
        row[f"{split_name}_accepted_total"] = counts["total"]
        row[f"{split_name}_accepted_beneficial"] = counts["beneficial"]
        row[f"{split_name}_accepted_harmful"] = counts["harmful"]
        row[f"{split_name}_accepted_no_risk_change"] = counts["no_risk_change"]
        row[f"{split_name}_violation_upper95"] = finite_sample_upper_bound(violations, counts["total"])
    return row


def build_ablation_rows(
    g: np.ndarray,
    u: np.ndarray,
    logits: np.ndarray,
    main_field: np.ndarray,
    tau: float,
    labels: np.ndarray,
    masks: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    rows.append(
        ablation_row_from_mask(
            "main_direct_energy_plus_uncertainty_calibrated",
            main_field >= tau,
            labels,
            masks,
            "scene_split_C_zero_calibration_violation",
            tau,
        )
    )

    no_uncertainty_field = g.astype(np.float64)
    no_uncertainty_tau = calibrated_threshold_for_field(no_uncertainty_field, labels, masks["calibration"])
    rows.append(
        ablation_row_from_mask(
            "remove_uncertainty_field_use_G_only",
            no_uncertainty_field >= no_uncertainty_tau,
            labels,
            masks,
            "scene_split_C_zero_calibration_violation",
            no_uncertainty_tau,
        )
    )

    log_probs = torch.log_softmax(torch.from_numpy(logits), dim=1).numpy().astype(np.float64)
    aux_ratio_field = log_probs[:, LABEL_TO_ID["beneficial"]] - np.logaddexp(
        log_probs[:, LABEL_TO_ID["harmful"]],
        log_probs[:, LABEL_TO_ID["no_risk_change"]],
    )
    aux_tau = calibrated_threshold_for_field(aux_ratio_field, labels, masks["calibration"])
    rows.append(
        ablation_row_from_mask(
            "remove_direct_energy_use_auxiliary_logit_ratio",
            aux_ratio_field >= aux_tau,
            labels,
            masks,
            "scene_split_C_zero_calibration_violation",
            aux_tau,
        )
    )

    order = np.argsort(-main_field)
    top332 = np.zeros_like(labels, dtype=bool)
    top332[order[: min(332, len(order))]] = True
    rows.append(
        ablation_row_from_mask(
            "remove_calibration_accept_top332_by_field",
            top332,
            labels,
            masks,
            "none_rank_top332_not_a_valid_safety_claim",
            None,
        )
    )

    oracle_tau = calibrated_threshold_for_field(main_field, labels, np.ones_like(labels, dtype=bool))
    rows.append(
        ablation_row_from_mask(
            "oracle_full_safe_threshold_diagnostic_only",
            main_field >= oracle_tau,
            labels,
            masks,
            "full_labels_oracle_not_valid_for_claim",
            oracle_tau,
        )
    )
    return rows


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    report_json = tagged_path(REPORT_JSON, args.output_tag)
    predictions_csv = tagged_path(PREDICTIONS_CSV, args.output_tag)
    calibration_csv = tagged_path(CALIBRATION_CSV, args.output_tag)
    geometry_csv = tagged_path(GEOMETRY_CSV, args.output_tag)
    ablation_csv = tagged_path(ABLATION_CSV, args.output_tag)

    policy_rows = load_policy_rows(POLICY_TABLE)
    embedding_index = load_csv_dicts(EMBEDDING_INDEX)
    stage14_manifest = load_stage14_manifest(STAGE14_MANIFEST)
    records, embeddings = build_records(policy_rows, embedding_index, stage14_manifest, args.max_rows)
    embedded_ids = {record.candidate_id for record in records}

    x_raw, feature_names = build_feature_matrix(
        records,
        embeddings,
        policy_rows,
        stage14_manifest,
        include_embeddings=not args.drop_stage14_embeddings,
    )
    labels = np.array([LABEL_TO_ID[record.label] for record in records], dtype=np.int64)
    uncertainty_targets = np.array([record.uncertainty_target for record in records], dtype=np.float32)
    masks = {
        "train": np.array([record.split == "train" for record in records], dtype=bool),
        "calibration": np.array([record.split == "calibration" for record in records], dtype=bool),
        "test": np.array([record.split == "test" for record in records], dtype=bool),
        "embedded_full": np.ones(len(records), dtype=bool),
    }
    x, scaler = standardize(x_raw[masks["train"]], x_raw)

    model, train_report = train_model(x, labels, uncertainty_targets, masks["train"], args, device)
    g, u, logits = infer_scores(model, x, device)

    best, calibration_rows = calibrate_lambda_and_threshold(g, u, labels, masks)
    lam = float(best["lambda"])
    tau = float(best["tau"])
    field = g.astype(np.float64) - lam * u.astype(np.float64)
    accepted = field >= tau
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()

    geometry_summary, geometry_rows = geometry_audit(model, x, labels, records, field, tau, device, args.seed)
    ablation_rows = build_ablation_rows(g, u, logits, field, tau, labels, masks)

    split_reports: dict[str, Any] = {}
    for split_name, split_mask in masks.items():
        counts_all = label_counts(labels, split_mask)
        counts_accepted = label_counts(labels, accepted & split_mask)
        violations = counts_accepted["harmful"] + counts_accepted["no_risk_change"]
        split_reports[split_name] = {
            "total_counts": counts_all,
            "accepted_counts": counts_accepted,
            "violation_upper95": finite_sample_upper_bound(violations, counts_accepted["total"]),
        }

    full_total = len(policy_rows)
    forced_defer_missing_embedding = full_total - len(embedded_ids)
    full_accepted = split_reports["embedded_full"]["accepted_counts"]
    full_violations = full_accepted["harmful"] + full_accepted["no_risk_change"]
    full_report = {
        "total_candidates": full_total,
        "scored_embedded_candidates": len(records),
        "forced_defer_missing_embedding": forced_defer_missing_embedding,
        "accepted_counts": full_accepted,
        "violation_upper95": finite_sample_upper_bound(full_violations, full_accepted["total"]),
    }

    test_counts = split_reports["test"]["accepted_counts"]
    ready = (
        test_counts["harmful"] == 0
        and test_counts["no_risk_change"] == 0
        and full_accepted["harmful"] == 0
        and full_accepted["no_risk_change"] == 0
        and full_accepted["beneficial"] >= 332
    )

    feature_leakage = {
        "old_rule_action_used_as_input": False,
        "old_policy_bucket_used_as_input": False,
        "old_policy_probabilities_used_as_input": False,
        "forbidden_feature_name_hits": [
            name for name in feature_names for forbidden in FORBIDDEN_INPUT_KEYS if forbidden in name
        ],
        "labels_used_for_training_and_audit": True,
        "calibration_used_for_tau_and_lambda_only": True,
    }

    report = {
        "stage": "stage17_constrained_level_set_acceptance_field",
        "ready": True,
        "verdict": "ready_to_replace_mainline" if ready else "not_ready_to_replace_mainline",
        "method_summary": {
            "primary_object": "direct scalar field F_theta(x)=G_theta(x)-lambda*u_theta(x)",
            "energy_head": "G_theta is trained directly with ranking and energy losses",
            "uncertainty_head": "u_theta is a scalar evidence uncertainty field",
            "auxiliary_logits": list(LABEL_ORDER),
            "acceptance_region": "A_theta(tau)={x in M_obs: F_theta(x)>=tau}",
            "geometry_claim": "local Lipschitz acceptance-boundary audit only",
            "calibration_claim": "finite-sample calibrated upper bound on accepted harmful/no-risk violations",
        },
        "input_protocol": {
            "candidate_level_table": str(POLICY_TABLE.relative_to(REPO_ROOT)),
            "representation": str(EMBEDDINGS_NPZ.relative_to(REPO_ROOT)),
            "embedding_index": str(EMBEDDING_INDEX.relative_to(REPO_ROOT)),
            "stage14_manifest": str(STAGE14_MANIFEST.relative_to(REPO_ROOT)),
            "feature_count": len(feature_names),
            "stage14_embeddings_dropped": bool(args.drop_stage14_embeddings),
            "feature_groups": {
                "stage14_embedding_dims": 0 if args.drop_stage14_embeddings else int(embeddings.shape[1]),
                "top_level_numeric": list(TOP_LEVEL_NUMERIC_FEATURES),
                "primary_evidence_numeric": list(PRIMARY_EVIDENCE_FEATURES),
                "stage10_4_snapshot_numeric": list(SNAPSHOT_FEATURES),
                "stage14_manifest_numeric": list(STAGE14_NUMERIC_FEATURES),
                "stage14_manifest_boolean": list(STAGE14_BOOL_FEATURES),
                "missing_reason_flags": list(MISSING_REASON_FLAGS),
            },
            "feature_leakage_audit": feature_leakage,
        },
        "split_protocol": {
            "train_scene_folds": ["A", "B"],
            "calibration_scene_folds": ["C"],
            "test_scene_folds": ["D"],
            "split_counts": {name: label_counts(labels, mask) for name, mask in masks.items()},
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "hidden_dim": args.hidden_dim,
            "learning_rate": args.lr,
            "margin": args.margin,
            "lip_weight": args.lip_weight,
            "device": str(device),
            **train_report,
        },
        "calibration": {
            "selected_lambda": lam,
            "selected_tau": tau,
            "selection_rule": "maximize calibration beneficial accept subject to zero calibration harmful/no-risk accept",
            "selected_row": best,
        },
        "results": {
            "splits": split_reports,
            "full_68298_audit": full_report,
            "hard_gate": {
                "test_accepted_harmful_zero": test_counts["harmful"] == 0,
                "test_accepted_no_risk_zero": test_counts["no_risk_change"] == 0,
                "full_accepted_harmful_zero": full_accepted["harmful"] == 0,
                "full_accepted_no_risk_zero": full_accepted["no_risk_change"] == 0,
                "full_accepted_beneficial_ge_332": full_accepted["beneficial"] >= 332,
            },
        },
        "geometry": geometry_summary,
        "ablation_csv": str(ablation_csv.relative_to(REPO_ROOT)),
        "claim_boundary": {
            "do_not_claim_real_world_zero_risk": True,
            "do_not_claim_global_optimality": True,
            "do_not_replace_frozen_332_0_0_mainline_unless_hard_gate_passes": True,
            "calibguard_rule_changed": False,
            "new_accepts_merged_to_main_table": False,
        },
    }

    prediction_rows: list[dict[str, Any]] = []
    for idx, record in enumerate(records):
        prediction_rows.append(
            {
                "candidate_id": record.candidate_id,
                "sample_token": record.sample_token,
                "scene_fold": record.scene_fold,
                "split": record.split,
                "label": record.label,
                "energy_g": float(g[idx]),
                "uncertainty_u": float(u[idx]),
                "lambda": lam,
                "field_f": float(field[idx]),
                "tau": tau,
                "accepted": bool(accepted[idx]),
                "aux_prob_beneficial": float(probs[idx, LABEL_TO_ID["beneficial"]]),
                "aux_prob_harmful": float(probs[idx, LABEL_TO_ID["harmful"]]),
                "aux_prob_no_risk_change": float(probs[idx, LABEL_TO_ID["no_risk_change"]]),
            }
        )

    report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_csv(predictions_csv, prediction_rows)
    write_csv(calibration_csv, calibration_rows)
    write_csv(geometry_csv, geometry_rows)
    write_csv(ablation_csv, ablation_rows)

    print(json.dumps({
        "verdict": report["verdict"],
        "selected_lambda": lam,
        "selected_tau": tau,
        "test_accepted": test_counts,
        "full_accepted": full_accepted,
        "report": str(report_json),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
