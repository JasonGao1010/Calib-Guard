#!/usr/bin/env python3
"""Report what is and is not reproducible for the AAAI paper.

The checker is read-only unless ``--output`` is supplied. It separates the
analysis/derived-statistics chain from the perception/candidate-generation
chain so that a valid downstream report is not confused with end-to-end
reproducibility.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ANALYSIS_VERSIONS = {
    "numpy": "2.4.6",
    "pandas": "3.0.3",
    "scikit-learn": "1.8.0",
    "scipy": "1.17.1",
    "matplotlib": "3.10.9",
    "seaborn": "0.13.2",
    "pyarrow": "24.0.0",
    "joblib": "1.5.3",
}
FROZEN_ARTIFACTS = {
    ROOT / "recovery/p1_stage5_raw/stage5_risk_optimal_effect_labels.rebuilt.jsonl": (
        "26579132bdb4db2fa996a5f40a8b4ebf6fe3df147f88e132f63c7dc0dfb6e310"
    ),
    ROOT / "outputs/stage23b_prewriteback_evidence_table.csv": (
        "1da140a660fcad30c0a1a9e0b28b90b55f08ab628742b5710ca86bf87e559a8c"
    ),
    ROOT / "outputs/stage23b_sample_relation_table.csv": (
        "dd3c0f1fd689b6797083534e66a59dc53491fb8bf0a384a970c9242bad64d741"
    ),
    ROOT / "outputs/aaai_p3_oof_scores.csv": (
        "a88a17bb302edaa227d23032f06ea539c86c1c8b809616db5e731ff1e313aa02"
    ),
}
EXTERNAL_REPOS = ("BEVCalib", "BEVFusion", "MV2D", "OpenPCDet")
PRIMARY_CANDIDATE_FILES = (
    "bevcalib_candidates_nuscenes_trainval.jsonl",
    "i2pnet_candidates_nuscenes_trainval.jsonl",
    "i2pnet_natural_candidates_nuscenes_trainval.jsonl",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Check AAAI reproducibility readiness")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--nuscenes-root", type=Path)
    parser.add_argument("--bevfusion-checkpoint", type=Path)
    parser.add_argument("--candidate-cache-root", type=Path)
    parser.add_argument("--external-repo-root", type=Path)
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary.chmod(0o644)
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def git(*args: str, cwd: Path = ROOT) -> tuple[int, str, str]:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
    )
    return result.returncode, result.stdout.strip(), result.stderr.strip()


def config_values(args: argparse.Namespace) -> dict[str, Path | None]:
    loaded: dict[str, Any] = {}
    if args.config is not None:
        with args.config.open("rb") as handle:
            loaded = tomllib.load(handle)

    def choose(argument: Path | None, key: str, environment: str) -> Path | None:
        if argument is not None:
            return argument.expanduser().resolve()
        if environment in os.environ:
            return Path(os.environ[environment]).expanduser().resolve()
        value = loaded.get(key)
        return Path(value).expanduser().resolve() if value else None

    return {
        "nuscenes_root": choose(args.nuscenes_root, "nuscenes_root", "CALIBGUARD_NUSCENES_ROOT"),
        "bevfusion_checkpoint": choose(
            args.bevfusion_checkpoint,
            "bevfusion_checkpoint",
            "CALIBGUARD_BEVFUSION_CHECKPOINT",
        ),
        "candidate_cache_root": choose(
            args.candidate_cache_root,
            "candidate_cache_root",
            "CALIBGUARD_CANDIDATE_CACHE_ROOT",
        ),
        "external_repo_root": choose(
            args.external_repo_root,
            "external_repo_root",
            "CALIBGUARD_EXTERNAL_REPO_ROOT",
        )
        or (ROOT / "external"),
    }


def package_status() -> tuple[list[dict[str, Any]], bool]:
    rows: list[dict[str, Any]] = []
    ready = True
    for name, expected in EXPECTED_ANALYSIS_VERSIONS.items():
        try:
            observed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            observed = None
        match = observed == expected
        ready = ready and match
        rows.append(
            {
                "package": name,
                "expected": expected,
                "observed": observed,
                "match": match,
            }
        )
    return rows, ready


def frozen_artifact_status() -> tuple[list[dict[str, Any]], bool]:
    rows: list[dict[str, Any]] = []
    ready = True
    for path, expected in FROZEN_ARTIFACTS.items():
        exists = path.exists() and path.stat().st_size > 0
        observed = sha256_file(path) if exists else None
        match = observed == expected
        ready = ready and match
        rows.append(
            {
                "path": str(path.relative_to(ROOT)),
                "exists": exists,
                "bytes": path.stat().st_size if exists else 0,
                "expected_sha256": expected,
                "observed_sha256": observed,
                "match": match,
            }
        )
    return rows, ready


def nuscenes_status(root: Path | None) -> dict[str, Any]:
    required = ("v1.0-trainval", "samples", "sweeps", "maps")
    if root is None:
        return {"configured": False, "ready": False, "missing": list(required)}
    missing = [name for name in required if not (root / name).exists()]
    return {
        "configured": True,
        "path": str(root),
        "exists": root.exists(),
        "required_entries": list(required),
        "missing": missing,
        "ready": root.exists() and not missing,
    }


def checkpoint_status(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {"configured": False, "ready": False}
    exists = path.exists() and path.is_file() and path.stat().st_size > 0
    return {
        "configured": True,
        "path": str(path),
        "exists": exists,
        "bytes": path.stat().st_size if exists else 0,
        "sha256": sha256_file(path) if exists else None,
        "ready": exists,
    }


def candidate_status(root: Path | None) -> dict[str, Any]:
    if root is None:
        return {
            "configured": False,
            "ready": False,
            "files": [{"name": name, "exists": False} for name in PRIMARY_CANDIDATE_FILES],
        }
    files = []
    for name in PRIMARY_CANDIDATE_FILES:
        path = root / name
        files.append(
            {
                "name": name,
                "path": str(path),
                "exists": path.exists() and path.stat().st_size > 0,
                "bytes": path.stat().st_size if path.exists() else 0,
            }
        )
    return {
        "configured": True,
        "root": str(root),
        "files": files,
        "ready": all(item["exists"] for item in files),
    }


def external_repo_status(root: Path) -> tuple[list[dict[str, Any]], bool]:
    rows: list[dict[str, Any]] = []
    ready = True
    for name in EXTERNAL_REPOS:
        path = root / name
        is_repo = (path / ".git").exists()
        commit = None
        dirty_rows: list[str] = []
        if is_repo:
            code, commit, _ = git("rev-parse", "HEAD", cwd=path)
            if code != 0:
                commit = None
            _, status, _ = git("status", "--porcelain", cwd=path)
            dirty_rows = [line for line in status.splitlines() if line]
        row_ready = is_repo and commit is not None and not dirty_rows
        ready = ready and row_ready
        rows.append(
            {
                "repo": name,
                "path": str(path),
                "exists": path.exists(),
                "is_git_repo": is_repo,
                "commit": commit,
                "dirty": bool(dirty_rows),
                "dirty_entry_count": len(dirty_rows),
                "ready_for_exact_reproduction": row_ready,
            }
        )
    return rows, ready


def hardcoded_legacy_paths() -> dict[str, Any]:
    hits: list[dict[str, Any]] = []
    marker = "/home/jasongao/Data/CalibGuard"
    for base in (ROOT / "scripts", ROOT / "calibguard", ROOT / "configs"):
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            line_numbers = [
                index
                for index, line in enumerate(text.splitlines(), start=1)
                if marker in line
            ]
            if line_numbers:
                hits.append(
                    {
                        "path": str(path.relative_to(ROOT)),
                        "line_count": len(line_numbers),
                        "first_line": line_numbers[0],
                    }
                )
    return {
        "marker": marker,
        "files": len(hits),
        "occurrences": sum(item["line_count"] for item in hits),
        "sample": hits[:20],
        "ready": not hits,
    }


def disk_status() -> dict[str, Any]:
    candidates = [Path("/mnt/e"), ROOT]
    rows = []
    for path in candidates:
        if not path.exists():
            continue
        usage = shutil.disk_usage(path)
        rows.append(
            {
                "path": str(path),
                "total_gib": usage.total / 1024**3,
                "used_gib": usage.used / 1024**3,
                "free_gib": usage.free / 1024**3,
            }
        )
    return {"filesystems": rows}


def main() -> None:
    args = parse_args()
    paths = config_values(args)
    packages, packages_ready = package_status()
    artifacts, artifacts_ready = frozen_artifact_status()
    nuscenes = nuscenes_status(paths["nuscenes_root"])
    checkpoint = checkpoint_status(paths["bevfusion_checkpoint"])
    candidates = candidate_status(paths["candidate_cache_root"])
    external, external_clean = external_repo_status(paths["external_repo_root"] or ROOT / "external")
    legacy_paths = hardcoded_legacy_paths()
    code, commit, _ = git("rev-parse", "HEAD")
    report = {
        "schema_version": "calibguard.aaai_reproducibility_readiness.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "workspace": str(ROOT),
        "git_commit": commit if code == 0 else None,
        "runtime": {
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "platform": platform.platform(),
        },
        "analysis_environment": {
            "ready": packages_ready,
            "packages": packages,
            "lock_files": [
                "requirements-aaai-analysis.txt",
                "requirements-aaai-analysis-lock.txt",
                "environment-aaai-analysis.yml",
            ],
            "boundary": "This environment reproduces P1/P2/P3 analysis and figures, not CUDA perception inference.",
        },
        "frozen_analysis_artifacts": {
            "ready": artifacts_ready,
            "artifacts": artifacts,
        },
        "perception_assets": {
            "nuscenes": nuscenes,
            "bevfusion_checkpoint": checkpoint,
            "candidate_caches": candidates,
            "external_repositories": external,
        },
        "path_portability": legacy_paths,
        "disk": disk_status(),
        "readiness": {
            "derived_statistical_reproduction_ready": packages_ready and artifacts_ready,
            "paper_analysis_ready": packages_ready and artifacts_ready,
            "perception_asset_preflight_ready": (
                bool(nuscenes["ready"])
                and bool(checkpoint["ready"])
                and bool(candidates["ready"])
            ),
            "external_code_exact_reproduction_ready": external_clean,
            "end_to_end_perception_reproduction_ready": (
                bool(nuscenes["ready"])
                and bool(checkpoint["ready"])
                and bool(candidates["ready"])
                and external_clean
                and legacy_paths["ready"]
            ),
        },
        "claim_boundary": {
            "p1_p2_p3_can_be_recomputed_from_frozen_derived_inputs": (
                packages_ready and artifacts_ready
            ),
            "candidate_generation_can_be_rebuilt_from_current_workspace": (
                bool(candidates["ready"]) and external_clean
            ),
            "full_workspace_is_end_to_end_reproducible": False,
        },
    }
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        atomic_write_json(args.output, report)
    print(text, end="")


if __name__ == "__main__":
    main()
