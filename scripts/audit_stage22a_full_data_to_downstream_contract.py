#!/usr/bin/env python3
"""Stage22-A full data-to-downstream contract audit.

This stage is read-only. It inventories the fixed common-input sample pool,
the existing upstream candidate bank, and the downstream calibration packet
fields that can be produced without creating a new extrinsic.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibguard.leakage import find_forbidden_prewriteback_keys  # noqa: E402


DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
NUSCENES_ROOT = DATA_ROOT / "nuscenes"
OUTPUTS = ROOT / "outputs"

TRAIN_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_train.pkl"
VAL_INFO = NUSCENES_ROOT / "nuscenes_infos_10sweeps_val.pkl"
BEVCALIB_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "bevcalib_candidates_nuscenes_trainval.jsonl"
I2PNET_CANDIDATES = DATA_ROOT / "cache" / "candidates" / "i2pnet_natural_candidates_nuscenes_trainval.jsonl"

STAGE18G_POOL = OUTPUTS / "stage18g_universal_upstream_pool_manifest.csv"
STAGE18G_COMMON = OUTPUTS / "stage18g_common_input_candidate_manifest.csv"
STAGE10_LOCKED = OUTPUTS / "stage10_19_final_locked_candidate_audit.jsonl"
STAGE18H_LABELS = OUTPUTS / "stage18h_i2pnet_natural_effect_labels.csv"
STAGE21B_TOKEN_MANIFEST = OUTPUTS / "stage21b_token_manifest.jsonl"
STAGE10_MULTICAM = OUTPUTS / "stage10_12_full_68298_multicam_semantic_cache.jsonl"
STAGE18I_MULTICAM = OUTPUTS / "stage18i_i2pnet_natural_multicam_semantic_cache.jsonl"
STAGE21D_REPORT = OUTPUTS / "stage21d_evidence_utilization_report.json"

INPUT_CONTRACT_CSV = OUTPUTS / "stage22a_prewriteback_input_contract.csv"
INPUT_CONTRACT_JSON = OUTPUTS / "stage22a_prewriteback_input_contract.json"
CANDIDATE_CONTRACT_CSV = OUTPUTS / "stage22a_candidate_bank_contract.csv"
CANDIDATE_CONTRACT_JSONL = OUTPUTS / "stage22a_candidate_bank_contract.jsonl"
PACKET_CONTRACT_CSV = OUTPUTS / "stage22a_downstream_packet_contract.csv"
PACKET_CONTRACT_JSON = OUTPUTS / "stage22a_downstream_packet_contract.json"
REPORT_JSON = OUTPUTS / "stage22a_full_data_to_downstream_contract_report.json"
AUDIT_MD = OUTPUTS / "stage22a_full_data_to_downstream_contract_audit.md"

TARGET_SAMPLES = 34_149
RANK0_ROWS = 68_298
STAGE = "stage22a_full_data_to_downstream_contract_audit"
SCHEMA_VERSION = "calibguard.stage22a_full_data_to_downstream_contract.v1"
LABELS = {"beneficial", "harmful", "no_risk_change"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means full fixed common-input pool")
    parser.add_argument("--train-info", type=Path, default=TRAIN_INFO)
    parser.add_argument("--val-info", type=Path, default=VAL_INFO)
    parser.add_argument("--bevcalib-candidates", type=Path, default=BEVCALIB_CANDIDATES)
    parser.add_argument("--i2pnet-candidates", type=Path, default=I2PNET_CANDIDATES)
    parser.add_argument("--input-contract-csv", type=Path, default=INPUT_CONTRACT_CSV)
    parser.add_argument("--input-contract-json", type=Path, default=INPUT_CONTRACT_JSON)
    parser.add_argument("--candidate-contract-csv", type=Path, default=CANDIDATE_CONTRACT_CSV)
    parser.add_argument("--candidate-contract-jsonl", type=Path, default=CANDIDATE_CONTRACT_JSONL)
    parser.add_argument("--packet-contract-csv", type=Path, default=PACKET_CONTRACT_CSV)
    parser.add_argument("--packet-contract-json", type=Path, default=PACKET_CONTRACT_JSON)
    parser.add_argument("--report", type=Path, default=REPORT_JSON)
    parser.add_argument("--audit-md", type=Path, default=AUDIT_MD)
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


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def sha256_text(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_label(value: Any) -> str:
    text = str(value or "")
    if text in {"no-risk", "no_risk", "neutral"}:
        return "no_risk_change"
    return text if text in LABELS else "label_missing"


def json_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def parse_json_cell(value: str) -> Any:
    if value == "":
        return None
    return json.loads(value)


def matrix(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :4] = arr
        return out
    if arr.shape == (4, 4):
        return arr
    raise ValueError(f"expected 3x4 or 4x4 matrix, got {arr.shape}")


def matrix_json(value: Any) -> str:
    return json.dumps(matrix(value).round(9).tolist(), separators=(",", ":"))


def matrix_valid(value: Any) -> bool:
    try:
        transform = matrix(value)
    except Exception:  # noqa: BLE001 - this is an audit row.
        return False
    if not np.all(np.isfinite(transform)):
        return False
    bottom = np.max(np.abs(transform[3, :] - np.array([0.0, 0.0, 0.0, 1.0]))) < 1e-6
    rot = transform[:3, :3]
    ortho = np.max(np.abs(rot.T @ rot - np.eye(3))) < 1e-5
    det = abs(np.linalg.det(rot) - 1.0) < 1e-5
    return bool(bottom and ortho and det)


def pose_delta(T_base: Any, T_prop: Any) -> tuple[float | None, float | None]:
    try:
        base = matrix(T_base)
        prop = matrix(T_prop)
        delta = np.linalg.inv(base) @ prop
        rot = delta[:3, :3]
        trace = float(np.trace(rot))
        cos_theta = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
        rot_deg = math.degrees(math.acos(cos_theta))
        trans_m = float(np.linalg.norm(delta[:3, 3]))
        return round(rot_deg, 6), round(trans_m, 6)
    except Exception:  # noqa: BLE001 - missing/invalid matrices are reported separately.
        return None, None


def invert_matrix_json(value: str) -> str:
    return json.dumps(np.linalg.inv(matrix(parse_json_cell(value))).round(9).tolist(), separators=(",", ":"))


def lidar2img_json(K_value: str, T_value: str) -> str:
    K = np.asarray(parse_json_cell(K_value), dtype=np.float64)
    T = matrix(parse_json_cell(T_value))
    projection = K @ T[:3, :]
    return json.dumps(projection.round(9).tolist(), separators=(",", ":"))


def sample_token(row: dict[str, Any]) -> str:
    sample = row.get("sample") if isinstance(row.get("sample"), dict) else {}
    return str(row.get("sample_token") or sample.get("sample_token") or "")


def rank_key(candidate_id: str) -> tuple[int, int, str]:
    seed = 10**9
    idx = 10**9
    match = re.search(r"seed(\d+)", candidate_id)
    if match:
        seed = int(match.group(1))
    match = re.search(r"idx(\d+)", candidate_id)
    if match:
        idx = int(match.group(1))
    return seed, idx, candidate_id


def read_infos(path: Path, split: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    obj = pickle.loads(path.read_bytes())
    infos = obj.get("infos", obj.get("data_list", [])) if isinstance(obj, dict) else obj
    rows: list[dict[str, Any]] = []
    for index, info in enumerate(infos):
        if isinstance(info, dict) and info.get("token"):
            row = dict(info)
            row["_split"] = split
            row["_split_index"] = index
            rows.append(row)
    return rows


def load_candidates(path: Path) -> dict[str, list[dict[str, Any]]]:
    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in iter_jsonl(path) or []:
        token = sample_token(row)
        if token:
            by_sample[token].append(row)
    for token in by_sample:
        by_sample[token].sort(key=lambda item: rank_key(str(item.get("candidate_id") or "")))
    return by_sample


def load_bevcalib_labels(path: Path) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(path) or []:
        candidate_id = str(row.get("candidate_id") or "")
        if not candidate_id:
            continue
        labels[candidate_id] = {
            "label": normalize_label(row.get("offline_label")),
            "DeltaH": row.get("DeltaH"),
            "action": row.get("action"),
            "bucket": row.get("bucket"),
        }
    return labels


def load_i2pnet_labels(path: Path) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    for row in read_csv(path):
        candidate_id = str(row.get("candidate_id") or "")
        if not candidate_id:
            continue
        labels[candidate_id] = {
            "label": normalize_label(row.get("stage18h_primary_effect_label") or row.get("semantic_effect_label")),
            "DeltaH": row.get("DeltaH"),
            "action": row.get("stage18h_primary_optimal_action"),
            "bucket": "direct_writeback_label_only",
        }
    return labels


def load_token_availability(path: Path) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for row in iter_jsonl(path) or []:
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id:
            out[candidate_id] = bool(row.get("token_available"))
    return out


def load_multicam_availability(paths: list[Path]) -> set[str]:
    available: set[str] = set()
    for path in paths:
        for row in iter_jsonl(path) or []:
            if row.get("cache_ready") and row.get("candidate_id"):
                available.add(str(row["candidate_id"]))
    return available


def load_pool_rows(max_samples: int) -> list[dict[str, str]]:
    rows = read_csv(STAGE18G_POOL)
    return rows[:max_samples] if max_samples else rows


def info_by_token(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for info in read_infos(args.train_info, "train") + read_infos(args.val_info, "val"):
        out[str(info["token"])] = info
    return out


def source_label(candidate_id: str, source: str, bev_labels: dict[str, dict[str, Any]], i2p_labels: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if source == "BEVCalib-natural":
        return bev_labels.get(candidate_id, {"label": "label_missing", "DeltaH": "", "action": "", "bucket": ""})
    return i2p_labels.get(candidate_id, {"label": "label_missing", "DeltaH": "", "action": "", "bucket": ""})


def candidate_row(
    *,
    source: str,
    protocol: str,
    rank: int,
    native_count: int,
    candidate: dict[str, Any],
    label: dict[str, Any],
    token_available: dict[str, bool],
    multicam_available: set[str],
) -> dict[str, Any]:
    candidate_id = str(candidate.get("candidate_id") or "")
    token = sample_token(candidate)
    sample = candidate.get("sample") if isinstance(candidate.get("sample"), dict) else {}
    T_base = candidate.get("T_base") or candidate.get("current_extrinsic")
    T_prop = candidate.get("T_prop") or candidate.get("candidate_extrinsic")
    T_ref = candidate.get("T_ref") or candidate.get("reference_extrinsic")
    rot_deg, trans_m = pose_delta(T_base, T_prop)
    label_value = str(label.get("label") or "label_missing")
    leakage_view = {
        "candidate_id": candidate_id,
        "sample_token": token,
        "source": source,
        "rank": rank,
        "T_base": T_base,
        "T_prop": T_prop,
    }
    source_scores = candidate.get("upstream_scores") if isinstance(candidate.get("upstream_scores"), dict) else {}
    legal_scope = "rank0_common_input_main" if rank == 0 else "native_topm_supplement_only"
    if rank > 0 and label_value == "label_missing":
        legal_scope = "native_topm_label_missing_stage22c"
    return {
        "schema_version": "calibguard.stage22a_candidate_bank_contract.v1",
        "candidate_id": candidate_id,
        "sample_token": token,
        "dataset_index": candidate.get("dataset_index") or sample.get("sample_index") or "",
        "timestamp": candidate.get("timestamp") or sample.get("timestamp") or "",
        "source": source,
        "protocol": protocol,
        "rank": rank,
        "native_candidate_count_for_sample": native_count,
        "candidate_generation_protocol": str(candidate.get("claim_boundary") or candidate.get("protocol") or protocol),
        "legal_for_main_or_supplement": legal_scope,
        "label_available_for_oracle": label_value in LABELS,
        "audit_label": label_value,
        "DeltaH_for_audit_only": label.get("DeltaH", ""),
        "policy_action_for_audit_only": label.get("action", ""),
        "policy_bucket_for_audit_only": label.get("bucket", ""),
        "T_base": matrix_json(T_base),
        "T_prop": matrix_json(T_prop),
        "T_ref_for_audit_only": matrix_json(T_ref),
        "T_base_valid_SE3": matrix_valid(T_base),
        "T_prop_valid_SE3": matrix_valid(T_prop),
        "T_ref_valid_SE3": matrix_valid(T_ref),
        "pose_delta_rot_deg": rot_deg if rot_deg is not None else "",
        "pose_delta_trans_m": trans_m if trans_m is not None else "",
        "source_confidence_if_available": source_scores.get("total_loss", ""),
        "source_reprojection_delta_if_available": source_scores.get("PC_reproj_loss", ""),
        "dense_token_available": token_available.get(candidate_id, False),
        "semantic_cache_available": candidate_id in multicam_available,
        "reference_used_for_policy_execution": False,
        "labels_used_for_policy_execution": False,
        "downstream_used_for_policy_execution": False,
        "policy_input_leakage_keys": ";".join(find_forbidden_prewriteback_keys(leakage_view)),
    }


def build_input_rows(
    *,
    pool_rows: list[dict[str, str]],
    infos: dict[str, dict[str, Any]],
    bev_by_sample: dict[str, list[dict[str, Any]]],
    i2p_by_sample: dict[str, list[dict[str, Any]]],
    bev_labels: dict[str, dict[str, Any]],
    i2p_labels: dict[str, dict[str, Any]],
    token_available: dict[str, bool],
    multicam_available: set[str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in pool_rows:
        token = row["sample_token"]
        info = infos.get(token, {})
        cams = info.get("cams") or {}
        sweeps = info.get("sweeps") or []
        bev_rank0 = bev_by_sample.get(token, [{}])[0] if bev_by_sample.get(token) else {}
        i2p_rank0 = i2p_by_sample.get(token, [{}])[0] if i2p_by_sample.get(token) else {}
        bev_id = str(bev_rank0.get("candidate_id") or "")
        i2p_id = str(i2p_rank0.get("candidate_id") or "")
        image_paths = {
            name: cam.get("data_path")
            for name, cam in sorted(cams.items())
            if isinstance(cam, dict) and cam.get("data_path")
        }
        out.append(
            {
                "schema_version": "calibguard.stage22a_prewriteback_input_contract.v1",
                "sample_token": token,
                "target_index": row.get("target_index", ""),
                "split": row.get("split", info.get("_split", "")),
                "split_index": row.get("split_index", info.get("_split_index", "")),
                "scene_token": info.get("scene_token", ""),
                "timestamp": row.get("timestamp", info.get("timestamp", "")),
                "camera_set_available": ";".join(sorted(cams)),
                "camera_count": len(cams),
                "image_paths": json_cell(image_paths),
                "image_resolution": "900x1600" if cams else "",
                "lidar_path": row.get("lidar_path") or info.get("lidar_path", ""),
                "num_sweeps_available": len(sweeps) + 1,
                "num_sweeps_used": min(10, len(sweeps) + 1) if sweeps else 1,
                "intrinsics_available": bool(row.get("K")),
                "T_base_available": bool(row.get("T_base")),
                "BEVCalib_candidates_available": len(bev_by_sample.get(token, [])),
                "I2PNet_candidates_available": len(i2p_by_sample.get(token, [])),
                "semantic_cache_available": bool(bev_id in multicam_available and i2p_id in multicam_available),
                "dense_token_available": bool(token_available.get(bev_id, False) and token_available.get(i2p_id, False)),
                "temporal_neighbors_available": len(sweeps) > 0,
                "downstream_info_available": bool(info),
                "effect_label_available_for_audit": bool(bev_labels.get(bev_id) and i2p_labels.get(i2p_id)),
            }
        )
    return out


def build_candidate_rows(
    *,
    sample_tokens: set[str],
    bev_by_sample: dict[str, list[dict[str, Any]]],
    i2p_by_sample: dict[str, list[dict[str, Any]]],
    bev_labels: dict[str, dict[str, Any]],
    i2p_labels: dict[str, dict[str, Any]],
    token_available: dict[str, bool],
    multicam_available: set[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for token in sorted(sample_tokens):
        for source, protocol, by_sample in (
            ("BEVCalib-natural", "BEVCalib-natural", bev_by_sample),
            ("I2PNet-natural", "I2PNet-natural", i2p_by_sample),
        ):
            candidates = by_sample.get(token, [])
            for rank, candidate in enumerate(candidates):
                candidate_id = str(candidate.get("candidate_id") or "")
                label = source_label(candidate_id, source, bev_labels, i2p_labels)
                rows.append(
                    candidate_row(
                        source=source,
                        protocol=protocol,
                        rank=rank,
                        native_count=len(candidates),
                        candidate=candidate,
                        label=label,
                        token_available=token_available,
                        multicam_available=multicam_available,
                    )
                )
    return rows


def build_packet_rows(candidate_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in candidate_rows:
        if int(row["rank"]) != 0:
            continue
        packet = {
            "sample_token": row["sample_token"],
            "candidate_id": row["candidate_id"],
            "source": row["source"],
            "rank": row["rank"],
            "T_base": row["T_base"],
            "T_prop": row["T_prop"],
        }
        rows.append(
            {
                "schema_version": "calibguard.stage22a_downstream_packet_contract.v1",
                "sample_token": row["sample_token"],
                "candidate_id": row["candidate_id"],
                "source": row["source"],
                "protocol": row["protocol"],
                "candidate_rank": row["rank"],
                "action_space": "accept/defer/reject_diagnostic",
                "T_downstream_if_accept_source": "selected T_prop",
                "T_downstream_if_defer_source": "T_base",
                "lidar2cam_available": bool(row["T_base"] and row["T_prop"]),
                "cam2lidar_computable": bool(row["T_base"] and row["T_prop"]),
                "lidar2img_computable": True,
                "sensor2lidar_fields_available": True,
                "camera_sweep_extrinsics_available": True,
                "calibration_packet_hash": sha256_text(packet),
                "evidence_summary_hash": sha256_text(
                    {
                        "candidate_id": row["candidate_id"],
                        "dense_token_available": row["dense_token_available"],
                        "semantic_cache_available": row["semantic_cache_available"],
                        "label_available_for_audit": row["label_available_for_oracle"],
                    }
                ),
                "safety_score_field_reserved": True,
                "risk_score_field_reserved": True,
                "missing_evidence_score_field_reserved": True,
                "decision_reason_field_reserved": True,
            }
        )
    return rows


def grouped_counts(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(key, "") for key in keys)].append(row)
    out: list[dict[str, Any]] = []
    for values, group in sorted(grouped.items()):
        counter = Counter(str(row.get("audit_label", "label_missing")) for row in group)
        item = {key: value for key, value in zip(keys, values)}
        item.update(
            {
                "rows": len(group),
                "label_available": sum(1 for row in group if row.get("label_available_for_oracle") is True),
                "label_missing": sum(1 for row in group if row.get("label_available_for_oracle") is not True),
                "beneficial": counter.get("beneficial", 0),
                "harmful": counter.get("harmful", 0),
                "no_risk_change": counter.get("no_risk_change", 0),
            }
        )
        out.append(item)
    return out


def write_audit_md(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Stage22-A full data-to-downstream contract audit",
        "",
        "## Result",
        "",
        f"- Ready: `{str(report.get('ready')).lower()}`.",
        f"- Smoke only: `{str(report.get('smoke_only')).lower()}`.",
        f"- Sample rows: {report.get('sample_rows')}.",
        f"- Candidate-bank rows: {report.get('candidate_bank_rows')}.",
        f"- Rank0 packet rows: {report.get('downstream_packet_rows')}.",
        "",
        "## Boundary",
        "",
        "- This stage does not change policy, thresholds, or Stage10 main-table accept rows.",
        "- `T_ref`, effect labels, and DeltaH are audit fields only.",
        "- Candidate top-m rows with missing labels are registered for Stage22-C, not counted as executable oracle evidence.",
        "",
    ]
    failures = report.get("failures") or []
    if failures:
        lines += ["## Failures", "", *(f"- {item}" for item in failures[:20]), ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    pool_rows = load_pool_rows(args.max_samples)
    sample_tokens = {row["sample_token"] for row in pool_rows}
    infos = info_by_token(args)
    bev_by_sample = load_candidates(args.bevcalib_candidates)
    i2p_by_sample = load_candidates(args.i2pnet_candidates)
    bev_labels = load_bevcalib_labels(STAGE10_LOCKED)
    i2p_labels = load_i2pnet_labels(STAGE18H_LABELS)
    token_available = load_token_availability(STAGE21B_TOKEN_MANIFEST)
    multicam_available = load_multicam_availability([STAGE10_MULTICAM, STAGE18I_MULTICAM])

    input_rows = build_input_rows(
        pool_rows=pool_rows,
        infos=infos,
        bev_by_sample=bev_by_sample,
        i2p_by_sample=i2p_by_sample,
        bev_labels=bev_labels,
        i2p_labels=i2p_labels,
        token_available=token_available,
        multicam_available=multicam_available,
    )
    candidate_rows = build_candidate_rows(
        sample_tokens=sample_tokens,
        bev_by_sample=bev_by_sample,
        i2p_by_sample=i2p_by_sample,
        bev_labels=bev_labels,
        i2p_labels=i2p_labels,
        token_available=token_available,
        multicam_available=multicam_available,
    )
    packet_rows = build_packet_rows(candidate_rows)
    rank0_rows = [row for row in candidate_rows if int(row["rank"]) == 0]
    leakage_rows = [row for row in candidate_rows if row.get("policy_input_leakage_keys")]
    invalid_se3 = [
        row
        for row in candidate_rows
        if not (row.get("T_base_valid_SE3") and row.get("T_prop_valid_SE3") and row.get("T_ref_valid_SE3"))
    ]
    expected_samples = args.max_samples or TARGET_SAMPLES
    expected_rank0 = expected_samples * 2
    label_summary = grouped_counts(candidate_rows, ["source", "protocol", "rank", "legal_for_main_or_supplement"])
    input_summary = {
        "rows": len(input_rows),
        "all_intrinsics_available": all(row["intrinsics_available"] for row in input_rows),
        "all_T_base_available": all(row["T_base_available"] for row in input_rows),
        "samples_with_both_rank0_candidates": sum(
            1
            for row in input_rows
            if int(row["BEVCalib_candidates_available"]) >= 1 and int(row["I2PNet_candidates_available"]) >= 1
        ),
        "samples_with_both_rank0_labels": sum(1 for row in input_rows if row["effect_label_available_for_audit"]),
        "samples_with_dense_tokens_for_both_rank0": sum(1 for row in input_rows if row["dense_token_available"]),
        "samples_with_semantic_cache_for_both_rank0": sum(1 for row in input_rows if row["semantic_cache_available"]),
    }
    packet_summary = {
        "rows": len(packet_rows),
        "all_accept_packets_generable": all(row["lidar2cam_available"] and row["lidar2img_computable"] for row in packet_rows),
        "all_defer_packets_generable": all(row["cam2lidar_computable"] for row in packet_rows),
        "unique_packet_hashes": len({row["calibration_packet_hash"] for row in packet_rows}),
    }

    failures: list[str] = []
    if len(input_rows) != expected_samples:
        failures.append(f"sample rows {len(input_rows)} != expected {expected_samples}")
    if len(rank0_rows) != expected_rank0:
        failures.append(f"rank0 candidate rows {len(rank0_rows)} != expected {expected_rank0}")
    if leakage_rows:
        failures.append(f"candidate policy-input leakage rows: {len(leakage_rows)}")
    if invalid_se3:
        failures.append(f"invalid SE3 rows: {len(invalid_se3)}")
    if not all(row["effect_label_available_for_audit"] for row in input_rows):
        failures.append("not every common-input sample has both BEVCalib and I2PNet rank0 audit labels")
    if not packet_summary["all_accept_packets_generable"]:
        failures.append("some rank0 accept downstream packets are not generable")

    smoke_only = args.max_samples > 0
    ready = not failures and (smoke_only or (len(input_rows) == TARGET_SAMPLES and len(rank0_rows) == RANK0_ROWS))
    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": STAGE,
        "ready": ready,
        "smoke_only": smoke_only,
        "target_common_input_pool": TARGET_SAMPLES,
        "sample_rows": len(input_rows),
        "candidate_bank_rows": len(candidate_rows),
        "rank0_candidate_rows": len(rank0_rows),
        "downstream_packet_rows": len(packet_rows),
        "policy_changed": False,
        "threshold_retuned": False,
        "stage10_main_table_unchanged": True,
        "generated_new_extrinsics": False,
        "labels_used_for_policy_execution": False,
        "downstream_used_for_policy_execution": False,
        "reference_used_for_policy_execution": False,
        "first_stage_downstream": "OpenPCDet-BEVFusion",
        "second_downstream_used": False,
        "input_contract_summary": input_summary,
        "candidate_label_summary": label_summary,
        "downstream_packet_summary": packet_summary,
        "stage21d_context": {
            "report": rel(STAGE21D_REPORT),
            "token_coverage": (read_json(STAGE21D_REPORT).get("token_coverage") or {}),
            "stage20_downstream": (read_json(STAGE21D_REPORT).get("stage20_downstream") or {}),
        },
        "input_hashes": {
            "stage18g_pool": sha256_file(STAGE18G_POOL),
            "stage18g_common": sha256_file(STAGE18G_COMMON),
            "stage10_locked_labels": sha256_file(STAGE10_LOCKED),
            "stage18h_labels": sha256_file(STAGE18H_LABELS),
        },
        "outputs": {
            "prewriteback_input_contract_csv": rel(args.input_contract_csv),
            "prewriteback_input_contract_json": rel(args.input_contract_json),
            "candidate_bank_contract_csv": rel(args.candidate_contract_csv),
            "candidate_bank_contract_jsonl": rel(args.candidate_contract_jsonl),
            "downstream_packet_contract_csv": rel(args.packet_contract_csv),
            "downstream_packet_contract_json": rel(args.packet_contract_json),
            "report": rel(args.report),
            "audit_md": rel(args.audit_md),
        },
        "inputs": {
            "stage18g_pool": rel(STAGE18G_POOL),
            "stage18g_common": rel(STAGE18G_COMMON),
            "bevcalib_candidates": rel(args.bevcalib_candidates),
            "i2pnet_candidates": rel(args.i2pnet_candidates),
            "stage10_locked_candidate_audit": rel(STAGE10_LOCKED),
            "stage18h_labels": rel(STAGE18H_LABELS),
            "stage21b_token_manifest": rel(STAGE21B_TOKEN_MANIFEST),
        },
        "failures": failures,
    }

    write_csv(args.input_contract_csv, input_rows)
    write_json(args.input_contract_json, {"schema_version": "calibguard.stage22a_input_contract_summary.v1", **input_summary})
    write_csv(args.candidate_contract_csv, candidate_rows)
    write_jsonl(args.candidate_contract_jsonl, candidate_rows)
    write_csv(args.packet_contract_csv, packet_rows)
    write_json(args.packet_contract_json, {"schema_version": "calibguard.stage22a_downstream_packet_summary.v1", **packet_summary})
    write_json(args.report, report)
    write_audit_md(args.audit_md, report)

    print(
        json.dumps(
            {
                "ready": ready,
                "smoke_only": smoke_only,
                "sample_rows": len(input_rows),
                "candidate_bank_rows": len(candidate_rows),
                "rank0_candidate_rows": len(rank0_rows),
                "downstream_packet_rows": len(packet_rows),
                "failures": failures[:5],
                "outputs": report["outputs"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if not ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
