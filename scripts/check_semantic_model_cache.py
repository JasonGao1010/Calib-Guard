#!/usr/bin/env python3
"""Check the frozen semantic model cache for current Stage 9 evidence."""

from __future__ import annotations

import argparse
import json
import os
import socket
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/jasongao/Data/CalibGuard")
DEFAULT_MODEL = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
DEFAULT_LOCAL_MODEL_DIR = DATA_ROOT / "models" / "segformer_cityscapes_b0"
DEFAULT_OUTPUT = ROOT / "outputs" / "semantic_model_cache_readiness.json"
DEFAULT_HOSTS = ("huggingface.co", "hf-mirror.com")
REQUIRED_CONFIG_FILES = ("preprocessor_config.json", "config.json")
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--local-model-dir", type=Path, default=DEFAULT_LOCAL_MODEL_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--probe-tcp", action="store_true")
    parser.add_argument("--tcp-timeout-s", type=float, default=3.0)
    return parser.parse_args()


def is_fake_ip(ip: str) -> bool:
    return ip.startswith("198.18.") or ip.startswith("198.19.")


def probe_hosts(hosts: tuple[str, ...], *, probe_tcp: bool, timeout_s: float) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for host in hosts:
        entry: dict[str, Any] = {"resolved_ips": [], "fake_ip_detected": False}
        try:
            infos = socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)
            ips = sorted({info[4][0] for info in infos})
            entry["resolved_ips"] = ips
            entry["fake_ip_detected"] = any(is_fake_ip(ip) for ip in ips)
            if probe_tcp and ips:
                tcp_results = {}
                for ip in ips[:3]:
                    try:
                        with socket.create_connection((ip, 443), timeout=timeout_s):
                            tcp_results[ip] = "connect_ok"
                    except OSError as exc:
                        tcp_results[ip] = f"{type(exc).__name__}: {exc}"
                entry["tcp_443"] = tcp_results
        except OSError as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
        result[host] = entry
    return result


def inspect_local_model_dir(path: Path) -> dict[str, Any]:
    files = {name: (path / name).exists() for name in REQUIRED_CONFIG_FILES}
    weight_files = {name: (path / name).exists() for name in WEIGHT_FILES}
    missing = [name for name, exists in files.items() if not exists]
    has_weight = any(weight_files.values())
    if not has_weight:
        missing.append("model.safetensors_or_pytorch_model.bin")
    return {
        "path": str(path),
        "exists": path.exists(),
        "required_files": files,
        "weight_files": weight_files,
        "ready": path.exists() and not missing,
        "missing": missing,
    }


def main() -> None:
    args = parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    local_model_dir = inspect_local_model_dir(args.local_model_dir)
    model_source = str(args.local_model_dir) if local_model_dir["ready"] else args.model
    result: dict[str, Any] = {
        "schema_version": "calibguard.semantic_model_cache_readiness.v1",
        "ready": False,
        "model": args.model,
        "model_source": model_source,
        "local_model_dir": local_model_dir,
        "status": "unknown",
        "claim_boundary": (
            "cache preflight only; no evaluation labels, GT boxes, or downstream detector outputs are loaded"
        ),
        "network_probe": probe_hosts(DEFAULT_HOSTS, probe_tcp=args.probe_tcp, timeout_s=args.tcp_timeout_s),
        "state_marker": "restore_frozen_model_files_before_stage9_semantic_cache_checks",
    }

    try:
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
    except Exception as exc:  # noqa: BLE001
        result["status"] = "missing_transformers_dependency"
        result["failure"] = f"{type(exc).__name__}: {exc}"
    else:
        try:
            AutoImageProcessor.from_pretrained(model_source, local_files_only=True, use_fast=False)
            model = AutoModelForSemanticSegmentation.from_pretrained(model_source, local_files_only=True)
            result["ready"] = True
            result["status"] = "local_cache_ready"
            result["class_count"] = len(getattr(model.config, "id2label", {}) or {})
            result["state_marker"] = "use_frozen_semantic_model_for_multicam_cache_verification_then_stage9_v6_probe"
        except Exception as exc:  # noqa: BLE001
            result["status"] = "missing_local_model_dir_or_hf_cache"
            result["failure"] = f"{type(exc).__name__}: {exc}"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ready": result["ready"], "status": result["status"], "output": str(args.output.relative_to(ROOT))}, indent=2, ensure_ascii=False))
    if not result["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
