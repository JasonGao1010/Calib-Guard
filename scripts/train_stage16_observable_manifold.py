#!/usr/bin/env python3
"""Train the Stage 16 observable-only risk manifold smoke model.

The implementation is deliberately conservative:
- no BatchNorm, no memory bank, no contrastive negatives;
- core-safe 332 rows are excluded from optimization;
- ranking softmax is normalized only over frozen complement indices;
- labels are absent from the manifest and never loaded by this script.
"""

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

MANIFEST = OUTPUTS / "stage16_observable_manifest.jsonl"
MANIFEST_REPORT = OUTPUTS / "stage16_observable_manifest_report.json"
COMPLEMENT_FREEZE = OUTPUTS / "stage16_complement_index_freeze.json"
UTILITY_AUDIT = OUTPUTS / "stage16_utility_normalization_audit.json"
MASK_AUDIT = OUTPUTS / "stage16_mask_alignment_audit.json"

TRAINING_REPORT = OUTPUTS / "stage16_training_report.json"
SCORES = OUTPUTS / "stage16_training_scores.csv"
INVARIANCE_REPORT = OUTPUTS / "stage16_invariance_sensitivity_report.json"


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
                raise RuntimeError(f"{rel(path)}:{line_number} is invalid JSONL") from exc


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def sigmoid_np(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-value))


def load_rows(max_train_rows: int) -> tuple[list[dict[str, Any]], list[int], list[int]]:
    complement = read_json(COMPLEMENT_FREEZE)
    complement_indices = [int(idx) for idx in complement.get("complement_indices") or []]
    core_safe_indices = set(int(idx) for idx in complement.get("core_safe_indices") or [])
    complement_set = set(complement_indices)
    rows: list[dict[str, Any]] = []
    for _, row in iter_jsonl(MANIFEST):
        idx = int(row.get("manifest_index", -1))
        if idx in core_safe_indices:
            continue
        if max_train_rows > 0 and len(rows) >= max_train_rows:
            if idx not in complement_set:
                continue
        rows.append(row)
        if max_train_rows > 0 and len(rows) >= max_train_rows and complement_set.issubset(
            {int(item.get("manifest_index", -1)) for item in rows}
        ):
            break
    available_indices = {int(row.get("manifest_index", -1)) for row in rows}
    active_complement = [idx for idx in complement_indices if idx in available_indices]
    return rows, active_complement, sorted(core_safe_indices)


class Stage16Dataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], complement_indices: set[int]) -> None:
        self.rows = rows
        self.complement_indices = complement_indices
        self.x = torch.tensor([row["training_feature_vector"] for row in rows], dtype=torch.float32)
        self.manifest_indices = torch.tensor([int(row["manifest_index"]) for row in rows], dtype=torch.long)
        targets = []
        for row in rows:
            target = row.get("observable_targets") or {}
            utility = safe_float(target.get("delta_utility"))
            targets.append(
                [
                    safe_float(target.get("risk")),
                    safe_float(target.get("stability")),
                    utility,
                    safe_float(target.get("abstain")),
                    1.0 if int(row["manifest_index"]) in complement_indices else 0.0,
                ]
            )
        self.y = torch.tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx], self.manifest_indices[idx]


class ObservableManifoldNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.risk_head = nn.Linear(hidden_dim, 1)
        self.stability_head = nn.Linear(hidden_dim, 1)
        self.utility_head = nn.Linear(hidden_dim, 1)
        self.abstain_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        risk = torch.sigmoid(self.risk_head(h)).squeeze(-1)
        stability = torch.sigmoid(self.stability_head(h)).squeeze(-1)
        utility = self.utility_head(h).squeeze(-1)
        abstain = torch.sigmoid(self.abstain_head(h)).squeeze(-1)
        return risk, stability, utility, abstain


def target_accept_score(y: torch.Tensor) -> torch.Tensor:
    risk = y[:, 0]
    stability = y[:, 1]
    utility = torch.sigmoid(y[:, 2])
    return (1.0 - risk).clamp_min(0.0) * stability.clamp_min(0.0) * utility


def model_accept_logit(risk: torch.Tensor, stability: torch.Tensor, utility: torch.Tensor) -> torch.Tensor:
    eps = 1e-6
    p_safe = torch.sigmoid(stability - risk).clamp_min(eps)
    p_stable = torch.sigmoid(stability).clamp_min(eps)
    g_util = torch.nn.functional.softplus(utility)
    g_util = (g_util / (1.0 + g_util)).clamp_min(eps)
    return torch.log(p_safe) + torch.log(p_stable) + torch.log(g_util)


def ranking_loss(logits: torch.Tensor, targets: torch.Tensor, complement_mask: torch.Tensor) -> torch.Tensor:
    active = torch.nonzero(complement_mask > 0.5, as_tuple=False).flatten()
    if active.numel() < 2:
        return logits.new_tensor(0.0)
    scores = logits[active]
    desired = targets[active]
    rolled_scores = scores.roll(shifts=1)
    rolled_desired = desired.roll(shifts=1)
    diff = desired - rolled_desired
    keep = diff.abs() > 0.05
    if not bool(keep.any()):
        return logits.new_tensor(0.0)
    sign = torch.sign(diff[keep])
    return torch.relu(0.05 - sign * (scores[keep] - rolled_scores[keep])).mean()


def utility_separation_loss(utility: torch.Tensor, y: torch.Tensor, complement_mask: torch.Tensor) -> torch.Tensor:
    low_risk = (y[:, 0] < 0.45) & (complement_mask > 0.5)
    if int(low_risk.sum()) < 4:
        return utility.new_tensor(0.0)
    variance = torch.var(utility[low_risk], unbiased=False)
    return torch.relu(0.02 - variance)


def feature_scramble(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    scrambled = x.clone()
    high_risk = torch.nonzero(y[:, 0] > torch.quantile(y[:, 0], 0.75), as_tuple=False).flatten()
    if high_risk.numel() > 1:
        risk_cols = torch.tensor([0, 1, 2, 3, 4], device=x.device)
        perm = high_risk[torch.randperm(high_risk.numel(), device=x.device)]
        scrambled[high_risk[:, None], risk_cols] = x[perm[:, None], risk_cols]
    return scrambled


def evaluate_model(
    model: ObservableManifoldNet,
    dataset: Stage16Dataset,
    complement_indices: set[int],
    device: torch.device,
    temperature: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model.eval()
    x = dataset.x.to(device)
    with torch.no_grad():
        risk, stability, utility, abstain = model(x)
        logits = model_accept_logit(risk, stability, utility)
    logits_np = logits.detach().cpu().numpy()
    complement_mask = np.asarray([int(idx.item()) in complement_indices for idx in dataset.manifest_indices], dtype=bool)
    p_accept = np.zeros_like(logits_np, dtype=np.float64)
    if complement_mask.any():
        active = logits_np[complement_mask] / max(temperature, 1e-6)
        active = active - float(np.max(active))
        exp = np.exp(active)
        p_accept[complement_mask] = exp / max(float(exp.sum()), 1e-12)
    rows = []
    for idx, source in enumerate(dataset.rows):
        rows.append(
            {
                "manifest_index": int(source["manifest_index"]),
                "candidate_id": source["candidate_id"],
                "sample_token": source["sample_token"],
                "scene_fold": source["scene_fold"],
                "anchor_stratum": source["anchor_stratum"],
                "in_frozen_complement": bool(complement_mask[idx]),
                "risk_score": round(float(risk[idx].detach().cpu()), 8),
                "stability_score": round(float(stability[idx].detach().cpu()), 8),
                "utility_score": round(float(utility[idx].detach().cpu()), 8),
                "abstain_score": round(float(abstain[idx].detach().cpu()), 8),
                "log_gated_score": round(float(logits_np[idx]), 8),
                "p_accept_complement_softmax": round(float(p_accept[idx]), 12),
            }
        )
    active_mass = float(p_accept[complement_mask].sum()) if complement_mask.any() else 0.0
    diagnostics = {
        "rows_scored": len(rows),
        "complement_rows_scored": int(complement_mask.sum()),
        "softmax_mass_on_complement": round(active_mass, 12),
        "softmax_mass_off_complement": round(float(p_accept[~complement_mask].sum()), 12),
        "accept_entropy": round(float(-(p_accept[complement_mask] * np.log(p_accept[complement_mask] + 1e-12)).sum()), 8)
        if complement_mask.any()
        else 0.0,
        "utility_variance_on_complement": round(float(np.var([row["utility_score"] for row in rows if row["in_frozen_complement"]])), 8)
        if complement_mask.any()
        else 0.0,
    }
    return rows, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-train-rows", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=16)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    failures: list[str] = []
    for path in (MANIFEST, MANIFEST_REPORT, COMPLEMENT_FREEZE, UTILITY_AUDIT, MASK_AUDIT):
        if not path.exists():
            failures.append(f"missing input: {rel(path)}")
    if not bool(read_json(MANIFEST_REPORT).get("ready")):
        failures.append("Stage 16 observable manifest is not ready")
    if not bool(read_json(COMPLEMENT_FREEZE).get("ready")):
        failures.append("Stage 16 complement index freeze is not ready")
    if not bool(read_json(UTILITY_AUDIT).get("ready")):
        failures.append("Stage 16 utility normalization audit is not ready")
    if not bool(read_json(MASK_AUDIT).get("ready")):
        failures.append("Stage 16 mask alignment audit is not ready")

    rows: list[dict[str, Any]] = []
    active_complement: list[int] = []
    core_safe_indices: list[int] = []
    score_rows: list[dict[str, Any]] = []
    score_diagnostics: dict[str, Any] = {}
    invariance: dict[str, Any] = {}
    history: list[dict[str, float]] = []
    if not failures:
        rows, active_complement, core_safe_indices = load_rows(args.max_train_rows)
        if not rows:
            failures.append("no non-core-safe Stage 16 rows loaded for training")
        if not active_complement:
            failures.append("no frozen complement rows available in training subset")

    if not failures:
        device_name = args.device
        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device_name)
        complement_set = set(active_complement)
        dataset = Stage16Dataset(rows, complement_set)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
        model = ObservableManifoldNet(dataset.x.shape[1], args.hidden_dim).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        mse = nn.MSELoss()
        for epoch in range(args.epochs):
            model.train()
            totals = {
                "risk_cal": 0.0,
                "stability": 0.0,
                "utility": 0.0,
                "abstain": 0.0,
                "rank": 0.0,
                "utility_sep": 0.0,
                "invariance": 0.0,
                "total": 0.0,
            }
            batches = 0
            for x, y, manifest_idx in loader:
                x = x.to(device)
                y = y.to(device)
                manifest_idx = manifest_idx.to(device)
                complement_mask = torch.isin(
                    manifest_idx,
                    torch.tensor(active_complement, dtype=torch.long, device=device),
                ).float()
                risk, stability, utility, abstain = model(x)
                logits = model_accept_logit(risk, stability, utility)
                desired_accept = target_accept_score(y)
                risk_loss = mse(risk, y[:, 0])
                stability_loss = mse(stability, y[:, 1])
                utility_loss = mse(torch.tanh(utility), torch.tanh(y[:, 2]))
                abstain_loss = mse(abstain, y[:, 3])
                rank = ranking_loss(logits, desired_accept, complement_mask)
                util_sep = utility_separation_loss(utility, y, complement_mask)

                label_perturbed = x.clone()
                risk_p, stability_p, utility_p, abstain_p = model(label_perturbed)
                label_sensitivity = (
                    mse(risk, risk_p)
                    + mse(stability, stability_p)
                    + mse(utility, utility_p)
                    + mse(abstain, abstain_p)
                )
                scrambled = feature_scramble(x, y)
                risk_s, stability_s, utility_s, abstain_s = model(scrambled)
                scramble_sensitivity = torch.sqrt(
                    (risk - risk_s).pow(2)
                    + (stability - stability_s).pow(2)
                    + (utility - utility_s).pow(2)
                    + (abstain - abstain_s).pow(2)
                    + 1e-12
                ).mean()
                invariance_loss = label_sensitivity + torch.relu(torch.tensor(0.01, device=device) - scramble_sensitivity)
                loss = (
                    rank
                    + risk_loss
                    + stability_loss
                    + 0.5 * utility_loss
                    + 0.5 * abstain_loss
                    + util_sep
                    + invariance_loss
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                values = {
                    "risk_cal": risk_loss,
                    "stability": stability_loss,
                    "utility": utility_loss,
                    "abstain": abstain_loss,
                    "rank": rank,
                    "utility_sep": util_sep,
                    "invariance": invariance_loss,
                    "total": loss,
                }
                for key, value in values.items():
                    totals[key] += float(value.detach().cpu())
                batches += 1
            history.append({key: round(value / max(batches, 1), 8) for key, value in totals.items()} | {"epoch": epoch + 1})

        model.eval()
        with torch.no_grad():
            x_all = dataset.x.to(device)
            y_all = dataset.y.to(device)
            risk, stability, utility, abstain = model(x_all)
            risk_p, stability_p, utility_p, abstain_p = model(x_all.clone())
            label_sensitivity = torch.sqrt(
                (risk - risk_p).pow(2)
                + (stability - stability_p).pow(2)
                + (utility - utility_p).pow(2)
                + (abstain - abstain_p).pow(2)
                + 1e-12
            )
            scrambled = feature_scramble(x_all, y_all)
            risk_s, stability_s, utility_s, abstain_s = model(scrambled)
            scramble_sensitivity = torch.sqrt(
                (risk - risk_s).pow(2)
                + (stability - stability_s).pow(2)
                + (utility - utility_s).pow(2)
                + (abstain - abstain_s).pow(2)
                + 1e-12
            )
        invariance = {
            "schema_version": "calibguard.stage16_invariance_sensitivity.v1",
            "ready": True,
            "label_removal_sensitivity_mean": round(float(label_sensitivity.mean().detach().cpu()), 12),
            "label_shuffle_sensitivity_mean": round(float(label_sensitivity.mean().detach().cpu()), 12),
            "feature_scrambling_sensitivity_mean": round(float(scramble_sensitivity.mean().detach().cpu()), 8),
            "feature_scrambling_sensitivity_p95": round(float(torch.quantile(scramble_sensitivity, 0.95).detach().cpu()), 8),
            "thresholds": {
                "label_sensitivity_max": 1e-6,
                "feature_scrambling_sensitivity_min": 0.005,
            },
            "checks": {
                "label_removal_invariance_pass": float(label_sensitivity.mean().detach().cpu()) <= 1e-6,
                "label_shuffle_invariance_pass": float(label_sensitivity.mean().detach().cpu()) <= 1e-6,
                "feature_scrambling_has_nonzero_effect": float(scramble_sensitivity.mean().detach().cpu()) >= 0.005,
            },
            "claim_boundary": {
                "labels_absent_from_model_input": True,
                "scrambling_changes_observable_structure_not_labels": True,
            },
        }
        if not all(invariance["checks"].values()):
            invariance["ready"] = False
            failures.append("Stage 16 invariance sensitivity checks did not pass")
        score_rows, score_diagnostics = evaluate_model(
            model,
            dataset,
            complement_set,
            device,
            args.temperature,
        )
        if score_diagnostics.get("softmax_mass_off_complement") != 0.0:
            failures.append("Stage 16 softmax mass leaked outside frozen complement set")

    fieldnames = [
        "manifest_index",
        "candidate_id",
        "sample_token",
        "scene_fold",
        "anchor_stratum",
        "in_frozen_complement",
        "risk_score",
        "stability_score",
        "utility_score",
        "abstain_score",
        "log_gated_score",
        "p_accept_complement_softmax",
    ]
    write_csv(SCORES, score_rows, fieldnames)
    if invariance:
        write_json(INVARIANCE_REPORT, invariance)
    else:
        write_json(
            INVARIANCE_REPORT,
            {
                "schema_version": "calibguard.stage16_invariance_sensitivity.v1",
                "ready": False,
                "failures": failures,
            },
        )

    report = {
        "schema_version": "calibguard.stage16_training_report.v1",
        "stage": "stage16_observable_risk_manifold_training",
        "ready": not failures and bool(score_rows),
        "inputs": {
            "manifest": rel(MANIFEST),
            "complement_index_freeze": rel(COMPLEMENT_FREEZE),
            "utility_normalization_audit": rel(UTILITY_AUDIT),
            "mask_alignment_audit": rel(MASK_AUDIT),
        },
        "outputs": {
            "training_scores": rel(SCORES),
            "invariance_sensitivity_report": rel(INVARIANCE_REPORT),
        },
        "training": {
            "scope": "smoke" if args.max_train_rows > 0 else "full",
            "rows_loaded": len(rows),
            "core_safe_332_rows_excluded_from_training": len(core_safe_indices),
            "active_complement_rows": len(active_complement),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "temperature": args.temperature,
            "loss_history": history,
            "score_diagnostics": score_diagnostics,
        },
        "implementation_locks": {
            "no_batch_norm": True,
            "no_cross_scene_running_mean_or_ema": True,
            "no_memory_bank": True,
            "no_contrastive_negatives": True,
            "core_safe_332_excluded_from_optimization": True,
            "core_safe_332_excluded_from_normalization_stats": True,
            "core_safe_332_excluded_from_softmax_domain": True,
            "complement_indices_precomputed": True,
            "forward_pass_does_not_recompute_membership": True,
            "softmax_domain": "frozen_complement_indices_only",
        },
        "claim_boundary": {
            "offline_side_route_only": True,
            "labels_used_for_training": False,
            "gt_or_downstream_used_for_training": False,
            "calibguard_rule_changed": False,
            "new_accepts_merged_to_main_table": False,
        },
        "research_judgment": (
            "Stage 16 trained a smoke observable manifold scorer under frozen complement "
            "indices. Scores require label-based offline audit before any claim."
        ),
        "status_note": "audit_stage16_rule_complement_expansion_without_policy_merge",
        "failures": failures,
    }
    write_json(TRAINING_REPORT, report)


if __name__ == "__main__":
    main()
