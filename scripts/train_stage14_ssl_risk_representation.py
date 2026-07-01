#!/usr/bin/env python3
"""Train a small Stage 14 self-supervised token-set encoder."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

MANIFEST = OUTPUTS / "stage14_ssl_manifest.jsonl"
MANIFEST_REPORT = OUTPUTS / "stage14_ssl_manifest_report.json"
LEAKAGE_AUDIT = OUTPUTS / "stage14_ssl_leakage_audit.json"
DENSE_TOKEN_SET = OUTPUTS / "stage10_12_full_68298_v5_3_dense_token_set_dataset.jsonl"

TRAINING_REPORT = OUTPUTS / "stage14_ssl_training_report.json"
EMBEDDINGS = OUTPUTS / "stage14_ssl_candidate_embeddings.npz"
EMBEDDING_INDEX = OUTPUTS / "stage14_ssl_candidate_embedding_index.csv"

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


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield line_number, json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{rel(path)}:{line_number} is not valid JSONL") from exc


def safe_float(value: Any, scale: float = 1.0, default: float = 0.0) -> float:
    try:
        result = float(value) / scale
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return float(max(min(result, 10.0), -10.0))


def load_manifest(max_candidates: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for _, row in iter_jsonl(MANIFEST):
        rows.append(
            {
                "candidate_id": str(row.get("candidate_id") or ""),
                "sample_token": str(row.get("sample_token") or ""),
                "scene_fold": str(row.get("scene_fold") or "scene_unknown"),
            }
        )
        if max_candidates > 0 and len(rows) >= max_candidates:
            break
    return rows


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


def load_dense_rows(manifest_rows: list[dict[str, str]], max_tokens: int) -> tuple[np.ndarray, np.ndarray, list[dict[str, str]]]:
    requested = {row["candidate_id"] for row in manifest_rows}
    ordered_meta = {row["candidate_id"]: row for row in manifest_rows}
    loaded: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    feature_dim = 18 + len(REASONS)

    for _, row in iter_jsonl(DENSE_TOKEN_SET):
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id not in requested or candidate_id in loaded:
            continue
        token_set = row.get("dense_token_set") or {}
        tokens = token_set.get("tokens") or []
        arr = np.zeros((max_tokens, feature_dim), dtype=np.float32)
        mask = np.zeros((max_tokens,), dtype=np.float32)
        for idx, token in enumerate(tokens[:max_tokens]):
            arr[idx] = np.asarray(token_features(token), dtype=np.float32)
            mask[idx] = 1.0
        if mask.sum() > 0:
            loaded[candidate_id] = arr
            masks[candidate_id] = mask
        if len(loaded) == len(requested):
            break

    metas: list[dict[str, str]] = []
    arrays: list[np.ndarray] = []
    mask_arrays: list[np.ndarray] = []
    for row in manifest_rows:
        candidate_id = row["candidate_id"]
        if candidate_id not in loaded:
            continue
        metas.append(ordered_meta[candidate_id])
        arrays.append(loaded[candidate_id])
        mask_arrays.append(masks[candidate_id])
    if not arrays:
        return (
            np.zeros((0, max_tokens, feature_dim), dtype=np.float32),
            np.zeros((0, max_tokens), dtype=np.float32),
            [],
        )
    return np.stack(arrays), np.stack(mask_arrays), metas


class TokenSetDataset(Dataset):
    def __init__(self, x: np.ndarray, mask: np.ndarray) -> None:
        self.x = torch.from_numpy(x)
        self.mask = torch.from_numpy(mask)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.mask[idx]


class SSLTokenSetEncoder(nn.Module):
    def __init__(self, input_dim: int, embedding_dim: int) -> None:
        super().__init__()
        self.token_encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, embedding_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Linear(embedding_dim, input_dim)
        self.order_head = nn.Sequential(nn.Linear(embedding_dim, 32), nn.ReLU(), nn.Linear(32, 1))

    def encode_tokens(self, x: torch.Tensor) -> torch.Tensor:
        return self.token_encoder(x)

    def pool(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.unsqueeze(-1)
        denom = weights.sum(dim=1).clamp_min(1.0)
        return (h * weights).sum(dim=1) / denom

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encode_tokens(x)
        emb = self.pool(h, mask)
        recon = self.decoder(h)
        order = self.order_head(emb).squeeze(-1)
        return emb, recon, h


def temporal_loss(model: SSLTokenSetEncoder, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    h = model.encode_tokens(x)
    early_mask = mask * (x[:, :, 0] <= 0.45).float()
    late_mask = mask * (x[:, :, 0] > 0.45).float()
    early_empty = early_mask.sum(dim=1) <= 0
    late_empty = late_mask.sum(dim=1) <= 0
    early_mask[early_empty] = mask[early_empty]
    late_mask[late_empty] = mask[late_empty]
    early = model.pool(h, early_mask)
    late = model.pool(h, late_mask)
    neg_late = late.roll(shifts=1, dims=0)
    pos_logits = (early * late).sum(dim=1)
    neg_logits = (early * neg_late).sum(dim=1)
    logits = torch.cat([pos_logits, neg_logits], dim=0)
    labels = torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)], dim=0)
    return nn.functional.binary_cross_entropy_with_logits(logits, labels)


def train(args: argparse.Namespace) -> tuple[dict[str, Any], np.ndarray, list[dict[str, str]]]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    manifest_rows = load_manifest(args.max_candidates)
    x_np, mask_np, metas = load_dense_rows(manifest_rows, args.max_tokens)
    if len(metas) == 0:
        return {"failures": ["no dense token rows loaded from manifest"]}, np.zeros((0, args.embedding_dim)), []

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    dataset = TokenSetDataset(x_np, mask_np)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    model = SSLTokenSetEncoder(x_np.shape[-1], args.embedding_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    history: list[dict[str, float]] = []
    for epoch in range(args.epochs):
        model.train()
        totals = {"temporal": 0.0, "ordering": 0.0, "masked_reconstruction": 0.0, "total": 0.0}
        batches = 0
        for x, mask in loader:
            x = x.to(device)
            mask = mask.to(device)
            feature_mask = ((torch.rand_like(x) < args.mask_rate) * mask.unsqueeze(-1)).bool()
            x_masked = x.clone()
            x_masked[feature_mask] = 0.0
            emb, recon, _ = model(x_masked, mask)
            if feature_mask.any():
                recon_loss = nn.functional.mse_loss(recon[feature_mask], x[feature_mask])
            else:
                recon_loss = torch.tensor(0.0, device=device)
            target_order = ((x[:, :, 3] * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)).detach()
            order = model.order_head(emb).squeeze(-1)
            ordering_loss = nn.functional.mse_loss(order, target_order)
            temp_loss = temporal_loss(model, x, mask)
            loss = temp_loss + ordering_loss + recon_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            totals["temporal"] += float(temp_loss.detach().cpu())
            totals["ordering"] += float(ordering_loss.detach().cpu())
            totals["masked_reconstruction"] += float(recon_loss.detach().cpu())
            totals["total"] += float(loss.detach().cpu())
            batches += 1
        history.append({key: round(value / max(batches, 1), 6) for key, value in totals.items()} | {"epoch": epoch + 1})

    model.eval()
    embeddings: list[np.ndarray] = []
    with torch.no_grad():
        eval_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)
        for x, mask in eval_loader:
            x = x.to(device)
            mask = mask.to(device)
            emb, _, _ = model(x, mask)
            embeddings.append(emb.detach().cpu().numpy())
    embedding_array = np.concatenate(embeddings, axis=0) if embeddings else np.zeros((0, args.embedding_dim))

    report = {
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "embedding_dim": args.embedding_dim,
        "max_tokens": args.max_tokens,
        "manifest_rows_requested": len(manifest_rows),
        "training_rows": len(metas),
        "loss_history": history,
        "final_losses": history[-1] if history else {},
        "self_supervised_objectives": [
            "temporal_consistency_discrimination",
            "candidate_perturbation_ordering",
            "masked_token_reconstruction",
        ],
        "failures": [],
    }
    return report, embedding_array, metas


def write_embedding_index(metas: list[dict[str, str]]) -> None:
    EMBEDDING_INDEX.parent.mkdir(parents=True, exist_ok=True)
    with EMBEDDING_INDEX.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["embedding_row", "candidate_id", "sample_token", "scene_fold"],
        )
        writer.writeheader()
        for idx, row in enumerate(metas):
            writer.writerow(
                {
                    "embedding_row": idx,
                    "candidate_id": row["candidate_id"],
                    "sample_token": row["sample_token"],
                    "scene_fold": row["scene_fold"],
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-candidates", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--mask-rate", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=14)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    failures: list[str] = []
    manifest_report = read_json(MANIFEST_REPORT)
    leakage_audit = read_json(LEAKAGE_AUDIT)
    if not bool(manifest_report.get("ready")):
        failures.append("Stage 14 manifest report is not ready")
    if not bool(leakage_audit.get("ready")):
        failures.append("Stage 14 leakage audit is not ready")
    if not MANIFEST.exists():
        failures.append(f"missing manifest: {rel(MANIFEST)}")

    training, embeddings, metas = ({"failures": failures}, np.zeros((0, args.embedding_dim)), [])
    if not failures:
        training, embeddings, metas = train(args)
        failures.extend(training.get("failures", []))

    if embeddings.shape[0] > 0:
        EMBEDDINGS.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            EMBEDDINGS,
            embeddings=embeddings.astype(np.float32),
            candidate_ids=np.asarray([row["candidate_id"] for row in metas]),
            sample_tokens=np.asarray([row["sample_token"] for row in metas]),
            scene_folds=np.asarray([row["scene_fold"] for row in metas]),
        )
        write_embedding_index(metas)

    report = {
        "schema_version": "calibguard.stage14_ssl_training.v1",
        "stage": "stage14_ssl_risk_representation_training",
        "ready": not failures and embeddings.shape[0] > 0,
        "inputs": {
            "manifest": rel(MANIFEST),
            "manifest_report": rel(MANIFEST_REPORT),
            "leakage_audit": rel(LEAKAGE_AUDIT),
            "dense_token_set": rel(DENSE_TOKEN_SET),
        },
        "outputs": {
            "embeddings": rel(EMBEDDINGS),
            "embedding_index": rel(EMBEDDING_INDEX),
        },
        "training": training,
        "claim_boundary": {
            "trained_action_policy": False,
            "labels_used_for_training": False,
            "policy_action_used_for_training": False,
            "downstream_outputs_used_for_training": False,
            "ssl_training_scope": "full" if args.max_candidates <= 0 else f"smoke_{args.max_candidates}",
            "does_not_change_calibguard_rule": True,
        },
        "research_judgment": (
            "Stage 14 produced SSL candidate embeddings from pre-writeback token evidence only. "
            "The output is a representation artifact, not an accept/defer policy."
        ),
        "status_note": "audit_stage14_representation_then_stage15_offline_extension",
        "failures": failures,
    }
    write_json(TRAINING_REPORT, report)


if __name__ == "__main__":
    main()
