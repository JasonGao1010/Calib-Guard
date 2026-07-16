#!/usr/bin/env python3
"""Report what is and is not reproducible for the AAAI paper.

The checker is read-only unless ``--output`` is supplied. It separates the
analysis/derived-statistics chain from the perception/candidate-generation
chain so that a valid downstream report is not confused with end-to-end
reproducibility.
"""

from __future__ import annotations

import argparse
import csv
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
CLEAN_P3_FEATURE_SCHEMA_SHA256 = (
    "626d324b3001bfe5f306dca076709409b8aebf283de5feee0253882761ec5034"
)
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
}
CANONICAL_P3_INPUTS = (
    "outputs/aaai_p3_oof_scores.csv",
    "outputs/aaai_p3_feature_manifest.csv",
    "outputs/aaai_p3_fold_manifest.csv",
    "outputs/aaai_p3_observability_report.json",
    "outputs/aaai_p3_model_metrics.csv",
)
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


def frozen_artifact_status(root: Path = ROOT) -> tuple[list[dict[str, Any]], bool]:
    rows: list[dict[str, Any]] = []
    ready = True
    for original_path, expected in FROZEN_ARTIFACTS.items():
        path = root / original_path.relative_to(ROOT)
        exists = path.exists() and path.stat().st_size > 0
        observed = sha256_file(path) if exists else None
        match = observed == expected
        ready = ready and match
        rows.append(
            {
                "path": str(path.relative_to(root)),
                "exists": exists,
                "bytes": path.stat().st_size if exists else 0,
                "expected_sha256": expected,
                "observed_sha256": observed,
                "match": match,
            }
        )
    return rows, ready


def read_json_object(path: Path) -> tuple[dict[str, Any], str | None]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}, f"missing file: {path}"
    except (OSError, json.JSONDecodeError) as exc:
        return {}, f"cannot read JSON {path}: {exc}"
    if not isinstance(value, dict):
        return {}, f"top-level JSON value must be an object: {path}"
    return value, None


def workspace_path(root: Path, raw_path: str) -> Path | None:
    try:
        path = Path(raw_path).expanduser()
    except (OSError, TypeError, ValueError):
        return None
    candidate = path if path.is_absolute() else root / path
    try:
        resolved = candidate.resolve()
        resolved.relative_to(root.resolve())
    except (OSError, ValueError):
        return None
    return resolved


def workspace_relative(root: Path, path: Path) -> str | None:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except (OSError, ValueError):
        return None


def verify_recorded_hashes(
    root: Path,
    entries: Any,
) -> tuple[bool, list[dict[str, Any]], dict[str, str]]:
    if not isinstance(entries, dict):
        return False, [], {}
    rows: list[dict[str, Any]] = []
    verified: dict[str, str] = {}
    ready = bool(entries)
    for raw_path, expected in entries.items():
        path = workspace_path(root, raw_path) if isinstance(raw_path, str) else None
        relative = workspace_relative(root, path) if path is not None else None
        exists = bool(path is not None and path.is_file() and path.stat().st_size > 0)
        try:
            observed = sha256_file(path) if exists and path is not None else None
        except OSError:
            observed = None
        expected_valid = (
            isinstance(expected, str)
            and len(expected) == 64
            and all(character in "0123456789abcdef" for character in expected)
        )
        match = bool(expected_valid and observed == expected)
        ready = ready and match and relative is not None
        rows.append(
            {
                "path": raw_path,
                "workspace_relative_path": relative,
                "exists": exists,
                "expected_sha256": expected,
                "observed_sha256": observed,
                "match": match,
            }
        )
        if match and relative is not None:
            verified[relative] = expected
    return ready, rows, verified


def incident_status(root: Path = ROOT) -> dict[str, Any]:
    path = root / "outputs/aaai_p3_label_leakage_incident.json"
    report, error = read_json_object(path)
    repair_checks = report.get("repair_checks", {})
    ready = (
        error is None
        and report.get("schema_version")
        == "calibguard.aaai27.p3_label_leakage_incident.v1"
        and report.get("leakage_confirmed") is True
        and report.get("old_p3_results_valid") is False
        and report.get("repair_code_ready_for_clean_rerun") is True
        and isinstance(repair_checks, dict)
        and repair_checks.get("coverage_category_removed_from_p3_features") is True
        and repair_checks.get("coverage_category_registered_as_forbidden") is True
        and repair_checks.get("clean_feature_schema_matches") is True
    )
    return {
        "ready": ready,
        "path": str(path),
        "error": error,
        "schema_version": report.get("schema_version"),
        "leakage_confirmed": report.get("leakage_confirmed"),
        "old_p3_results_valid": report.get("old_p3_results_valid"),
        "repair_code_ready_for_clean_rerun": report.get(
            "repair_code_ready_for_clean_rerun"
        ),
        "repair_checks": repair_checks,
    }


def p3_feature_manifest_status(root: Path = ROOT) -> dict[str, Any]:
    path = root / "outputs/aaai_p3_feature_manifest.csv"
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except (FileNotFoundError, OSError, csv.Error) as exc:
        return {"ready": False, "path": str(path), "error": str(exc)}
    names = [row.get("feature", "") for row in rows]
    types = [row.get("feature_type", "") for row in rows]
    payload = [
        {"feature": feature, "feature_type": feature_type}
        for feature, feature_type in zip(names, types, strict=True)
    ]
    schema_hash = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    ready = (
        len(rows) == 43
        and len(set(names)) == 43
        and "coverage_category" not in names
        and types.count("numeric") == 30
        and types.count("categorical") == 13
        and schema_hash == CLEAN_P3_FEATURE_SCHEMA_SHA256
    )
    return {
        "ready": ready,
        "path": str(path),
        "feature_count": len(rows),
        "numeric_count": types.count("numeric"),
        "categorical_count": types.count("categorical"),
        "coverage_category_present": "coverage_category" in names,
        "feature_schema_sha256": schema_hash,
    }


def canonical_p3_status(root: Path = ROOT) -> dict[str, Any]:
    path = root / "outputs/aaai_p3_observability_report.json"
    report, error = read_json_object(path)
    scope = report.get("scope", {})
    integrity = report.get("integrity", {})
    provenance = report.get("provenance", {})
    feature_manifest = p3_feature_manifest_status(root)
    ready = (
        error is None
        and report.get("schema_version")
        == "calibguard.aaai27.p3_scene_observability.v3"
        and report.get("ready") is True
        and report.get("smoke") is False
        and isinstance(scope, dict)
        and scope.get("scenes") == 850
        and scope.get("feature_count") == 43
        and scope.get("numeric_feature_count") == 30
        and scope.get("categorical_feature_count") == 13
        and scope.get("feature_schema_sha256") == CLEAN_P3_FEATURE_SCHEMA_SHA256
        and isinstance(integrity, dict)
        and integrity.get("feature_leakage_keys") == []
        and integrity.get("known_label_derived_columns_excluded")
        == ["coverage_category"]
        and integrity.get("linear_margin_score") == "raw_decision_function"
        and integrity.get("mlp_internal_row_validation") is False
        and isinstance(provenance, dict)
        and provenance.get("publish_mode") == "canonical_explicit"
        and feature_manifest["ready"] is True
    )
    return {
        "ready": ready,
        "path": str(path),
        "error": error,
        "schema_version": report.get("schema_version"),
        "smoke": report.get("smoke"),
        "scope": scope,
        "integrity": integrity,
        "publish_mode": provenance.get("publish_mode")
        if isinstance(provenance, dict)
        else None,
        "feature_manifest": feature_manifest,
    }


def feature_lineage_checker_status(root: Path = ROOT) -> dict[str, Any]:
    script = root / "scripts/check_aaai_feature_lineage.py"
    if not script.is_file():
        return {
            "ready": False,
            "path": str(script),
            "error": "feature-lineage checker is missing",
        }
    try:
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=root,
            text=True,
            capture_output=True,
            check=False,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ready": False, "path": str(script), "error": str(exc)}
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        return {
            "ready": False,
            "path": str(script),
            "returncode": result.returncode,
            "error": f"checker did not emit JSON: {exc}",
            "stderr": result.stderr.strip(),
        }
    if not isinstance(report, dict):
        return {
            "ready": False,
            "path": str(script),
            "returncode": result.returncode,
            "error": "checker JSON is not an object",
        }
    ready = (
        result.returncode == 0
        and report.get("schema_version")
        == "calibguard.aaai27.feature_lineage_gate.v1"
        and report.get("ready") is True
        and report.get("failures") == []
    )
    return {
        "ready": ready,
        "path": str(script),
        "returncode": result.returncode,
        "schema_version": report.get("schema_version"),
        "failures": report.get("failures"),
        "stderr": result.stderr.strip(),
    }


def p3_v2_status(root: Path = ROOT) -> dict[str, Any]:
    path = root / "outputs/aaai_p3_v2_stats/aaai_p3_v2_statistics_report.json"
    report, error = read_json_object(path)
    provenance = report.get("provenance", {})
    scope = report.get("scope", {})
    inputs = provenance.get("input_sha256", {}) if isinstance(provenance, dict) else {}
    input_hashes_ready, input_rows, verified_inputs = verify_recorded_hashes(
        root, inputs
    )
    required_inputs_present = all(
        required in verified_inputs for required in CANONICAL_P3_INPUTS
    )
    output_paths = report.get("outputs", {})
    output_hashes = (
        provenance.get("output_sha256", {}) if isinstance(provenance, dict) else {}
    )
    output_entries: dict[str, str] = {}
    if isinstance(output_paths, dict) and isinstance(output_hashes, dict):
        for name, expected in output_hashes.items():
            raw_path = output_paths.get(name)
            if isinstance(raw_path, str) and isinstance(expected, str):
                output_entries[raw_path] = expected
    output_hashes_ready, output_rows, verified_outputs = verify_recorded_hashes(
        root, output_entries
    )
    ready = (
        error is None
        and report.get("schema_version") == "calibguard.aaai27.p3_statistics.v3"
        and report.get("ready") is True
        and isinstance(scope, dict)
        and scope.get("scenes") == 850
        and isinstance(provenance, dict)
        and provenance.get("feature_schema_sha256")
        == CLEAN_P3_FEATURE_SCHEMA_SHA256
        and provenance.get("known_label_derived_columns_excluded")
        == ["coverage_category"]
        and provenance.get("source_p3_schema_version")
        == "calibguard.aaai27.p3_scene_observability.v3"
        and input_hashes_ready
        and required_inputs_present
        and output_hashes_ready
        and bool(verified_outputs)
    )
    return {
        "ready": ready,
        "path": str(path),
        "error": error,
        "schema_version": report.get("schema_version"),
        "scope": scope,
        "feature_schema_sha256": provenance.get("feature_schema_sha256")
        if isinstance(provenance, dict)
        else None,
        "known_label_derived_columns_excluded": provenance.get(
            "known_label_derived_columns_excluded"
        )
        if isinstance(provenance, dict)
        else None,
        "source_p3_schema_version": provenance.get("source_p3_schema_version")
        if isinstance(provenance, dict)
        else None,
        "required_canonical_inputs": list(CANONICAL_P3_INPUTS),
        "required_inputs_present": required_inputs_present,
        "input_hashes_ready": input_hashes_ready,
        "input_hashes": input_rows,
        "output_hashes_ready": output_hashes_ready,
        "output_hashes": output_rows,
        "verified_input_sha256": verified_inputs,
        "verified_output_sha256": verified_outputs,
    }


def is_p3_artifact(relative_path: str) -> bool:
    return relative_path.startswith("outputs/aaai_p3_")


def figure_manifest_status(
    root: Path,
    *,
    incident: dict[str, Any],
    p3_v2: dict[str, Any],
) -> dict[str, Any]:
    path = root / "paper/aaai2027/figure_manifest.json"
    manifest, error = read_json_object(path)
    input_hashes_ready, input_rows, verified_inputs = verify_recorded_hashes(
        root, manifest.get("inputs", {})
    )
    output_hashes_ready, output_rows, _ = verify_recorded_hashes(
        root, manifest.get("outputs", {})
    )
    approved_p3: dict[str, str] = {}
    if p3_v2.get("ready") is True:
        approved_p3.update(p3_v2.get("verified_input_sha256", {}))
        approved_p3.update(p3_v2.get("verified_output_sha256", {}))
    incident_relative = "outputs/aaai_p3_label_leakage_incident.json"
    incident_path = root / incident_relative
    if incident.get("ready") is True and incident_path.is_file():
        approved_p3[incident_relative] = sha256_file(incident_path)
    invalid_p3_inputs = [
        {
            "path": relative,
            "manifest_sha256": expected,
            "approved_clean_sha256": approved_p3.get(relative),
        }
        for relative, expected in verified_inputs.items()
        if is_p3_artifact(relative) and approved_p3.get(relative) != expected
    ]
    ready = (
        error is None
        and manifest.get("schema_version") == "calibguard.aaai27.figures.v2"
        and input_hashes_ready
        and output_hashes_ready
        and bool(verified_inputs)
        and not invalid_p3_inputs
    )
    return {
        "ready": ready,
        "path": str(path),
        "error": error,
        "schema_version": manifest.get("schema_version"),
        "input_hashes_ready": input_hashes_ready,
        "input_hashes": input_rows,
        "output_hashes_ready": output_hashes_ready,
        "output_hashes": output_rows,
        "invalid_or_unlinked_p3_inputs": invalid_p3_inputs,
    }


def paper_evidence_status(
    root: Path = ROOT,
    *,
    feature_lineage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    incident = incident_status(root)
    canonical_p3 = canonical_p3_status(root)
    lineage = (
        feature_lineage
        if feature_lineage is not None
        else feature_lineage_checker_status(root)
    )
    p3_v2 = p3_v2_status(root)
    figures = figure_manifest_status(root, incident=incident, p3_v2=p3_v2)
    ready = all(
        item.get("ready") is True
        for item in (incident, canonical_p3, lineage, p3_v2, figures)
    )
    return {
        "ready": ready,
        "incident": incident,
        "canonical_p3": canonical_p3,
        "feature_lineage": lineage,
        "p3_v2": p3_v2,
        "figures": figures,
    }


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
    paper_evidence = paper_evidence_status()
    paper_analysis_ready = (
        packages_ready and artifacts_ready and paper_evidence["ready"]
    )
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
        "paper_evidence_semantic_gate": paper_evidence,
        "perception_assets": {
            "nuscenes": nuscenes,
            "bevfusion_checkpoint": checkpoint,
            "candidate_caches": candidates,
            "external_repositories": external,
        },
        "path_portability": legacy_paths,
        "disk": disk_status(),
        "readiness": {
            "derived_statistical_reproduction_ready": paper_analysis_ready,
            "paper_analysis_ready": paper_analysis_ready,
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
            "p1_p2_can_be_recomputed_from_frozen_derived_inputs": (
                packages_ready and artifacts_ready
            ),
            "leakage_repaired_p3_can_be_recomputed_from_frozen_derived_inputs": (
                paper_analysis_ready
            ),
            "p1_p2_p3_can_be_recomputed_from_frozen_derived_inputs": (
                paper_analysis_ready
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
