from __future__ import annotations

import copy
import json
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from candidate import frozen_scene_split, i2pnet_candidates, matrix3x4  # noqa: E402
from data import (  # noqa: E402
    Candidate,
    apply_scene_split,
    atomic_write_jsonl,
    file_sha256,
    load_scene_split,
    read_jsonl,
    split_scenes,
    validate_candidates,
)
from decide import (  # noqa: E402
    action_metrics,
    apply_policy,
    choose_threshold,
    confirm_policy,
    evidence_rows,
    fit_policy,
    joined_rows,
)
from effect import (  # noqa: E402
    SUPPORTED_BOX_FRAME,
    adapt_predictions,
    annotation_paths,
    build_effects,
    clean_openpcdet_info,
    detection_quality,
    effect_label,
    prepare_replay_infos,
    repeated_inference_noise,
    replay_token,
)
from evidence import (  # noqa: E402
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    POINT_FRAME,
    RawObservation,
    candidate_features,
    evidence_rows as extract_evidence,
    load_observations,
    validate_feature_schema,
)
from geometry import (  # noqa: E402
    MATRIX_CONVENTION,
    TRANSFORM_SEMANTICS,
    as_se3,
    invert,
    openpcdet_camera_to_ego,
    openpcdet_lidar_to_camera,
    patch_openpcdet_camera,
    project_points,
    transform_sha256,
    update_magnitude,
)


IDENTITY = np.eye(4, dtype=np.float64)
CONFIG_HASH = "a" * 64
CHECKPOINT_HASH = "b" * 64
SPLIT_HASH = "c" * 64
SAMPLE_HASH = "d" * 64
POLICY_HASH = "e" * 64
POINT_TIMESTAMP_US = 1_500_000_000_000_000
IMAGE_TIMESTAMP_US = POINT_TIMESTAMP_US + 1_000
FEATURE_CONFIG = {
    "schema_version": FEATURE_SCHEMA_VERSION,
    "cell_size_px": 8,
    "point_frame": POINT_FRAME,
    "transform_semantics": TRANSFORM_SEMANTICS,
}
EFFECT_PROTOCOL = {
    "quality_definition": "classwise_optimal_center_match_proxy_v1",
    "max_distance_m": 2.0,
    "score_threshold": 0.1,
    "false_positive_weight": 0.25,
    "detector_id": "detector-a",
    "detector_config_sha256": CONFIG_HASH,
    "detector_checkpoint_sha256": CHECKPOINT_HASH,
    "class_map_id": "nuscenes-10",
    "prediction_box_frame": SUPPORTED_BOX_FRAME,
    "ground_truth_box_frame": SUPPORTED_BOX_FRAME,
}


def transform(*, tx: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
    yaw = np.deg2rad(yaw_deg)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = [
        [np.cos(yaw), -np.sin(yaw), 0.0],
        [np.sin(yaw), np.cos(yaw), 0.0],
        [0.0, 0.0, 1.0],
    ]
    matrix[0, 3] = tx
    return matrix


def candidate_row(
    *,
    candidate_id: str = "candidate-1",
    sample_token: str = "sample-1",
    scene_id: str = "scene-1",
    split: str | None = "train",
    current: np.ndarray = IDENTITY,
    proposed: np.ndarray = IDENTITY,
    reference: np.ndarray | None = IDENTITY,
    sample_manifest_sha256: str = SAMPLE_HASH,
    point_timestamp_us: int = POINT_TIMESTAMP_US,
    image_timestamp_us: int = IMAGE_TIMESTAMP_US,
) -> dict:
    row = {
        "candidate_id": candidate_id,
        "sample_token": sample_token,
        "scene_id": scene_id,
        "camera": "CAM_FRONT",
        "backend": "backend-a",
        "split": split,
        "sample_manifest_sha256": sample_manifest_sha256,
        "lidar_sample_data_token": f"{sample_token}-lidar",
        "camera_sample_data_token": f"{sample_token}-cam-front",
        "point_timestamp_us": point_timestamp_us,
        "image_timestamp_us": image_timestamp_us,
        "matrix_convention": MATRIX_CONVENTION,
        "transform_semantics": TRANSFORM_SEMANTICS,
        "T_current": current.tolist(),
        "T_candidate": proposed.tolist(),
        "backend_confidence": 0.7,
    }
    if split is not None:
        row["split_manifest_sha256"] = SPLIT_HASH
    if reference is not None:
        row["T_reference_offline"] = reference.tolist()
    return row


def openpcdet_info(*, token: str = "sample-1") -> dict:
    intrinsic = np.array([[10.0, 0.0, 5.0], [0.0, 10.0, 5.0], [0.0, 0.0, 1.0]])
    return {
        "token": token,
        "lidar_path": f"samples/LIDAR_TOP/{token}.bin",
        "timestamp": POINT_TIMESTAMP_US / 1_000_000.0,
        "sweeps": [],
        "gt_boxes": [[0.0] * 7],
        "annos": {"name": ["car"]},
        "instances": [{"bbox_3d": [0.0] * 7, "bbox_label_3d": 0}],
        "cams": {
            "CAM_FRONT": {
                "data_path": f"samples/CAM_FRONT/{token}.jpg",
                "sample_data_token": f"{token}-cam-front",
                "timestamp": IMAGE_TIMESTAMP_US,
                "sensor2ego_rotation": [1.0, 0.0, 0.0, 0.0],
                "sensor2ego_translation": np.zeros(3),
                "sensor2lidar_rotation": np.eye(3),
                "sensor2lidar_translation": np.zeros(3),
                "camera_intrinsics": intrinsic,
            },
            "CAM_BACK": {
                "data_path": f"samples/CAM_BACK/{token}.jpg",
                "sample_data_token": f"{token}-cam-back",
                "timestamp": IMAGE_TIMESTAMP_US,
                "sensor2ego_rotation": [1.0, 0.0, 0.0, 0.0],
                "sensor2ego_translation": np.ones(3),
                "sensor2lidar_rotation": np.eye(3),
                "sensor2lidar_translation": np.ones(3),
                "camera_intrinsics": intrinsic,
            },
        },
    }


def adapted_prediction(
    candidate: Candidate,
    *,
    action: str,
    center: float = 0.0,
    run_id: str = "run-a",
) -> dict:
    raw = {
        "metadata": {"token": replay_token(candidate, action)},
        "boxes_lidar": [[center, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]],
        "name": ["car"],
        "score": [0.9],
    }
    return adapt_predictions(
        [candidate],
        [raw],
        action=action,
        detector_id="detector-a",
        detector_config_sha256=CONFIG_HASH,
        detector_checkpoint_sha256=CHECKPOINT_HASH,
        class_map_id="nuscenes-10",
        box_frame=SUPPORTED_BOX_FRAME,
        run_id=run_id,
    )[0]


def ground_truth(candidate: Candidate) -> dict:
    return {
        "sample_token": candidate.sample_token,
        "class_map_id": "nuscenes-10",
        "box_frame": SUPPORTED_BOX_FRAME,
        "gt_boxes": [[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]],
        "gt_names": ["car"],
    }


def decision_identity(index: int, split: str) -> dict:
    sample = f"sample-{split}-{index}"
    return {
        "candidate_id": f"candidate-{split}-{index}",
        "sample_token": sample,
        "scene_id": f"scene-{split}-{index // 2}",
        "camera": "CAM_FRONT",
        "backend": "backend-a",
        "split": split,
        "split_manifest_sha256": SPLIT_HASH,
        "sample_manifest_sha256": SAMPLE_HASH,
        "lidar_sample_data_token": f"{sample}-lidar",
        "camera_sample_data_token": f"{sample}-cam-front",
        "point_timestamp_us": POINT_TIMESTAMP_US + index,
        "image_timestamp_us": IMAGE_TIMESTAMP_US + index,
        "transform_semantics": TRANSFORM_SEMANTICS,
        "current_transform_sha256": transform_sha256(IDENTITY),
        "candidate_transform_sha256": transform_sha256(transform(tx=0.1)),
    }


def evidence_record(
    index: int, split: str, signal: float, *, confidence: float | None = 0.5
) -> dict:
    features = {name: 0.0 for name in FEATURE_NAMES}
    features["edge_score_delta"] = signal
    features["update_translation_m"] = abs(signal)
    return {
        **decision_identity(index, split),
        "features": features,
        "feature_config": FEATURE_CONFIG,
        "baselines": {"backend_confidence": confidence},
    }


def effect_record(index: int, split: str, raw_effect: float) -> dict:
    margin = 0.01
    identity = decision_identity(index, split)
    return {
        **identity,
        "action": "write_candidate",
        "transform_sha256": identity["candidate_transform_sha256"],
        "raw_effect": raw_effect,
        "practical_effect": 0.0 if abs(raw_effect) <= margin else raw_effect,
        "effect_label": effect_label(raw_effect, margin),
        "effect_margin": margin,
        "effect_protocol": EFFECT_PROTOCOL,
    }


def raw_observation(candidate: Candidate, tmp_path: Path) -> RawObservation:
    image_path = tmp_path / f"{candidate.sample_token}.png"
    Image.fromarray(np.zeros((12, 12), dtype=np.uint8)).save(image_path)
    point_path = tmp_path / f"{candidate.sample_token}.npy"
    np.save(point_path, np.array([[0.0, 0.0, 5.0], [0.1, 0.0, 5.0]]))
    return RawObservation(
        sample_token=candidate.sample_token,
        camera=candidate.camera,
        sample_manifest_sha256=candidate.sample_manifest_sha256,
        lidar_sample_data_token=candidate.lidar_sample_data_token,
        camera_sample_data_token=candidate.camera_sample_data_token,
        point_timestamp_us=candidate.point_timestamp_us,
        image_timestamp_us=candidate.image_timestamp_us,
        image_path=image_path,
        point_path=point_path,
        intrinsic=np.array([[5.0, 0.0, 6.0], [0.0, 5.0, 6.0], [0.0, 0.0, 1.0]]),
        point_frame=POINT_FRAME,
        intrinsic_size=(12, 12),
        point_width=5,
    )


def test_se3_and_candidate_schema_fail_closed() -> None:
    reflected = IDENTITY.copy()
    reflected[0, 0] = -1.0
    with pytest.raises(ValueError, match="determinant"):
        as_se3(reflected)
    nonfinite = IDENTITY.copy()
    nonfinite[0, 3] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        as_se3(nonfinite)
    row = candidate_row()
    row.pop("transform_semantics")
    with pytest.raises(ValueError, match="transform_semantics"):
        Candidate.from_dict(row)
    row = candidate_row()
    row["point_timestamp_us"] = 1.5
    with pytest.raises(ValueError, match="point_timestamp_us"):
        Candidate.from_dict(row)


def test_candidate_manifest_has_one_candidate_per_sample_and_one_provenance() -> None:
    first = Candidate.from_dict(candidate_row(candidate_id="a"))
    second = Candidate.from_dict(candidate_row(candidate_id="b", scene_id="scene-2"))
    with pytest.raises(ValueError, match="one candidate per sample_token"):
        validate_candidates([first, second])
    other = Candidate.from_dict(
        candidate_row(
            candidate_id="c",
            sample_token="sample-2",
            sample_manifest_sha256="f" * 64,
        )
    )
    with pytest.raises(ValueError, match="different sample manifests"):
        validate_candidates([first, other])


def test_scene_split_is_frozen_before_candidate_assignment(tmp_path: Path) -> None:
    scenes = [f"scene-{index}" for index in range(8)]
    universe = tmp_path / "scenes.jsonl"
    universe.write_text(
        "".join(json.dumps({"scene_id": scene}) + "\n" for scene in scenes),
        encoding="utf-8",
    )
    split_path = tmp_path / "split.json"
    initial = [
        Candidate.from_dict(
            candidate_row(
                candidate_id=f"candidate-{index}",
                sample_token=f"sample-{index}",
                scene_id=scenes[index],
                split=None,
            )
        )
        for index in range(3)
    ]
    assigned = frozen_scene_split(
        initial, split_path, create=True, seed=17, scene_universe=universe
    )
    frozen = load_scene_split(split_path)
    assert frozen == split_scenes(reversed(scenes), seed=17)
    assert [row.split for row in assigned] == [frozen[row.scene_id] for row in initial]
    assert all(row.split_manifest_sha256 == file_sha256(split_path) for row in assigned)
    outside = Candidate.from_dict(
        candidate_row(
            candidate_id="outside",
            sample_token="outside",
            scene_id="not-declared",
            split=None,
        )
    )
    new_split = tmp_path / "must-not-exist.json"
    with pytest.raises(ValueError, match="missing candidate scenes"):
        frozen_scene_split(
            [outside], new_split, create=True, seed=17, scene_universe=universe
        )
    assert not new_split.exists()
    with pytest.raises(ValueError, match="missing scenes"):
        apply_scene_split([outside], frozen, file_sha256(split_path))


def _write_i2p_case(tmp_path: Path) -> tuple[Path, Path, Path]:
    def line(matrix: np.ndarray) -> str:
        return " ".join(str(float(value)) for value in matrix[:3].reshape(-1))

    prediction = tmp_path / "prediction.txt"
    prediction.write_text(
        "\n".join(
            [
                "[section sign] selected",
                "7",
                line(transform(tx=0.5)),
                line(transform(tx=0.1)),
                line(IDENTITY),
                "8",
                line(transform(tx=0.5)),
                line(transform(tx=0.1)),
                line(IDENTITY),
            ]
        ),
        encoding="utf-8",
    )
    samples = tmp_path / "samples.jsonl"
    rows = []
    for backend_index in (7, 8):
        sample = f"sample-{backend_index}"
        rows.append(
            {
                "backend_index": backend_index,
                "sample_token": sample,
                "scene_id": f"scene-{backend_index}",
                "camera": "CAM_FRONT",
                "lidar_sample_data_token": f"{sample}-lidar",
                "camera_sample_data_token": f"{sample}-cam-front",
                "point_timestamp_us": POINT_TIMESTAMP_US,
                "image_timestamp_us": IMAGE_TIMESTAMP_US,
            }
        )
    samples.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    info = tmp_path / "infos.pkl"
    info.write_bytes(
        pickle.dumps([openpcdet_info(token=f"sample-{index}") for index in (7, 8)])
    )
    return prediction, samples, info


def test_i2pnet_adapter_uses_natural_current_and_loader_identity(
    tmp_path: Path,
) -> None:
    prediction, samples, info = _write_i2p_case(tmp_path)
    candidates = i2pnet_candidates(
        prediction,
        samples,
        info,
        section=0,
        input_convention=MATRIX_CONVENTION,
        transform_semantics=TRANSFORM_SEMANTICS,
    )
    assert [candidate.sample_token for candidate in candidates] == [
        "sample-7",
        "sample-8",
    ]
    np.testing.assert_allclose(candidates[0].T_current, IDENTITY)
    np.testing.assert_allclose(candidates[0].T_candidate, transform(tx=0.1))
    assert candidates[0].metadata["artificial_init_excluded"] is True
    assert candidates[0].sample_manifest_sha256 == file_sha256(samples)
    np.testing.assert_allclose(matrix3x4("1 0 0 0 0 1 0 0 0 0 1 0", name="T"), IDENTITY)


def test_i2pnet_adapter_rejects_ambiguous_inputs(tmp_path: Path) -> None:
    prediction, samples, info = _write_i2p_case(tmp_path)
    with pytest.raises(ValueError, match="non-negative"):
        i2pnet_candidates(
            prediction,
            samples,
            info,
            section=-1,
            input_convention=MATRIX_CONVENTION,
            transform_semantics=TRANSFORM_SEMANTICS,
        )
    rows = [json.loads(line) for line in samples.read_text().splitlines()]
    rows[0]["backend_index"] = 7.0
    samples.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="backend_index"):
        i2pnet_candidates(
            prediction,
            samples,
            info,
            section=0,
            input_convention=MATRIX_CONVENTION,
            transform_semantics=TRANSFORM_SEMANTICS,
        )

    prediction, samples, info = _write_i2p_case(tmp_path)
    lines = prediction.read_text(encoding="utf-8").splitlines()
    lines[4] = "1 0 0 0.2 0 1 0 0 0 0 1 0"
    prediction.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match="reference differs"):
        i2pnet_candidates(
            prediction,
            samples,
            info,
            section=0,
            input_convention=MATRIX_CONVENTION,
            transform_semantics=TRANSFORM_SEMANTICS,
        )


def test_openpcdet_patch_updates_both_extrinsic_representations() -> None:
    info = clean_openpcdet_info(openpcdet_info())
    requested = transform(tx=0.25, yaw_deg=12.0)
    patched = patch_openpcdet_camera(info, requested, camera="CAM_FRONT")
    np.testing.assert_allclose(
        openpcdet_lidar_to_camera(patched["cams"]["CAM_FRONT"]), requested
    )
    np.testing.assert_allclose(
        openpcdet_camera_to_ego(patched["cams"]["CAM_FRONT"]), invert(requested)
    )
    np.testing.assert_allclose(
        patched["cams"]["CAM_BACK"]["sensor2lidar_translation"], np.ones(3)
    )


def test_openpcdet_allowlist_and_numeric_validation() -> None:
    raw = openpcdet_info()
    assert annotation_paths(raw)
    clean = clean_openpcdet_info(raw)
    assert annotation_paths(clean) == []
    assert not ({"gt_boxes", "annos", "instances"} & set(clean))
    malformed = openpcdet_info()
    malformed["sweeps"] = [
        {"lidar_path": "sweep.bin", "transform_matrix": np.eye(3), "time_lag": 0.1}
    ]
    with pytest.raises(ValueError, match="transform_matrix"):
        clean_openpcdet_info(malformed)
    malformed = openpcdet_info()
    malformed["sweeps"] = [
        {
            "lidar_path": "sweep.bin",
            "transform_matrix": np.eye(4),
            "time_lag": -0.1,
        }
    ]
    with pytest.raises(ValueError, match="time_lag"):
        clean_openpcdet_info(malformed)
    malformed = openpcdet_info()
    malformed["cams"]["CAM_FRONT"]["camera_intrinsics"][0, 0] = 0.0
    with pytest.raises(ValueError, match="intrinsics"):
        clean_openpcdet_info(malformed)


def test_replay_pair_is_identity_bound_and_sensor_checked() -> None:
    candidate = Candidate.from_dict(candidate_row(proposed=transform(tx=0.1)))
    current, proposed = prepare_replay_infos(
        [candidate], {candidate.sample_token: openpcdet_info()}
    )
    assert current[0]["action"] == "keep_current"
    assert proposed[0]["action"] == "write_candidate"
    assert current[0]["token"] == replay_token(candidate, "keep_current")
    assert proposed[0]["token"] == replay_token(candidate, "write_candidate")
    assert current[0]["camera_sample_data_token"] == candidate.camera_sample_data_token
    assert annotation_paths(current[0]) == []
    other_sample = Candidate.from_dict(
        candidate_row(
            sample_token="sample-2",
            scene_id="scene-2",
            proposed=transform(tx=0.1),
            point_timestamp_us=POINT_TIMESTAMP_US + 1,
            image_timestamp_us=IMAGE_TIMESTAMP_US + 1,
        )
    )
    assert replay_token(candidate, "keep_current") != replay_token(
        other_sample, "keep_current"
    )
    wrong = openpcdet_info()
    wrong["cams"]["CAM_FRONT"]["sample_data_token"] = "wrong"
    with pytest.raises(ValueError, match="sample-data token"):
        prepare_replay_infos([candidate], {candidate.sample_token: wrong})


def test_native_prediction_adapter_rejects_wrong_arm_and_boxes() -> None:
    candidate = Candidate.from_dict(candidate_row(proposed=transform(tx=0.1)))
    adapted = adapted_prediction(candidate, action="keep_current", center=0.2)
    assert adapted["candidate_id"] == candidate.candidate_id
    assert adapted["boxes"][0][0] == pytest.approx(0.2)
    assert adapted["run_id"] == "run-a"
    wrong_arm = {
        "metadata": {"token": replay_token(candidate, "write_candidate")},
        "boxes_lidar": [],
        "name": [],
        "score": [],
    }
    with pytest.raises(ValueError, match="replay identities"):
        adapt_predictions(
            [candidate],
            [wrong_arm],
            action="keep_current",
            detector_id="detector-a",
            detector_config_sha256=CONFIG_HASH,
            detector_checkpoint_sha256=CHECKPOINT_HASH,
            class_map_id="nuscenes-10",
            box_frame=SUPPORTED_BOX_FRAME,
            run_id="run-a",
        )
    malformed = {
        "metadata": {"token": replay_token(candidate, "keep_current")},
        "boxes_lidar": [],
        "name": [],
    }
    with pytest.raises(ValueError, match="must contain exactly"):
        adapt_predictions(
            [candidate],
            [malformed],
            action="keep_current",
            detector_id="detector-a",
            detector_config_sha256=CONFIG_HASH,
            detector_checkpoint_sha256=CHECKPOINT_HASH,
            class_map_id="nuscenes-10",
            box_frame=SUPPORTED_BOX_FRAME,
            run_id="run-a",
        )
    malformed_empty = {
        "metadata": {"token": replay_token(candidate, "keep_current")},
        "boxes_lidar": [[], []],
        "name": [],
        "score": [],
    }
    with pytest.raises(ValueError, match="invalid empty shape"):
        adapt_predictions(
            [candidate],
            [malformed_empty],
            action="keep_current",
            detector_id="detector-a",
            detector_config_sha256=CONFIG_HASH,
            detector_checkpoint_sha256=CHECKPOINT_HASH,
            class_map_id="nuscenes-10",
            box_frame=SUPPORTED_BOX_FRAME,
            run_id="run-a",
        )


def test_effect_requires_correct_arms_and_records_practical_effect() -> None:
    candidate = Candidate.from_dict(candidate_row(proposed=transform(tx=0.1)))
    current = adapted_prediction(candidate, action="keep_current", center=1.0)
    proposed = adapted_prediction(candidate, action="write_candidate", center=0.0)
    with pytest.raises(ValueError, match="action mismatch"):
        build_effects(
            [candidate],
            [proposed],
            [current],
            [ground_truth(candidate)],
            margin=0.1,
            max_distance_m=2.0,
            score_threshold=0.1,
            false_positive_weight=0.25,
        )
    effect = build_effects(
        [candidate],
        [current],
        [proposed],
        [ground_truth(candidate)],
        margin=0.1,
        max_distance_m=2.0,
        score_threshold=0.1,
        false_positive_weight=0.25,
    )[0]
    assert effect["raw_effect"] == pytest.approx(0.5)
    assert effect["practical_effect"] == pytest.approx(0.5)
    assert effect["effect_label"] == "beneficial"
    assert effect["transform_sha256"] == transform_sha256(candidate.T_candidate)


def test_detection_proxy_is_order_invariant_and_finite_only() -> None:
    truth = {
        "boxes": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        "names": ["car", "car"],
    }
    prediction = {
        "boxes": [[0.1, 0.0, 0.0], [2.1, 0.0, 0.0]],
        "names": ["car", "car"],
        "scores": [0.9, 0.8],
    }
    reversed_prediction = {
        key: list(reversed(value)) for key, value in prediction.items()
    }
    kwargs = {
        "max_distance_m": 1.0,
        "score_threshold": 0.0,
        "false_positive_weight": 0.25,
    }
    assert detection_quality(truth, prediction, **kwargs) == detection_quality(
        truth, reversed_prediction, **kwargs
    )
    with pytest.raises(ValueError, match="finite"):
        detection_quality(truth, prediction, **(kwargs | {"score_threshold": np.nan}))

    cardinality_case = detection_quality(
        {
            "boxes": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            "names": ["car", "car"],
        },
        {
            "boxes": [[0.1, 0.0, 0.0], [-2.0, 0.0, 0.0]],
            "names": ["car", "car"],
            "scores": [0.9, 0.9],
        },
        max_distance_m=2.0,
        score_threshold=0.0,
        false_positive_weight=0.25,
    )
    assert cardinality_case["matched"] == 2


def test_noise_uses_two_distinct_paired_effect_runs() -> None:
    candidate = Candidate.from_dict(
        candidate_row(split="train", proposed=transform(tx=0.1))
    )
    current_a = adapted_prediction(
        candidate, action="keep_current", center=1.0, run_id="run-a"
    )
    proposed_a = adapted_prediction(
        candidate, action="write_candidate", center=0.0, run_id="run-a"
    )
    current_b = adapted_prediction(
        candidate, action="keep_current", center=0.8, run_id="run-b"
    )
    proposed_b = adapted_prediction(
        candidate, action="write_candidate", center=0.2, run_id="run-b"
    )
    report = repeated_inference_noise(
        [candidate],
        [ground_truth(candidate)],
        [current_a],
        [proposed_a],
        [current_b],
        [proposed_b],
        quantile=0.95,
        max_distance_m=2.0,
        score_threshold=0.1,
        false_positive_weight=0.25,
    )
    assert report["absolute_paired_effect_difference_quantile"] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="distinct paired run_id"):
        repeated_inference_noise(
            [candidate],
            [ground_truth(candidate)],
            [current_a],
            [proposed_a],
            [current_a],
            [proposed_a],
            quantile=0.95,
            max_distance_m=2.0,
            score_threshold=0.1,
            false_positive_weight=0.25,
        )
    confirmation = Candidate.from_dict(candidate_row(split="confirmation"))
    with pytest.raises(ValueError, match="train or development"):
        repeated_inference_noise(
            [confirmation],
            [ground_truth(confirmation)],
            [],
            [],
            [],
            [],
            quantile=0.95,
            max_distance_m=2.0,
            score_threshold=0.1,
            false_positive_weight=0.25,
        )


def test_evidence_checks_sensor_identity_and_corrupt_data(tmp_path: Path) -> None:
    candidate = Candidate.from_dict(candidate_row(proposed=transform(tx=0.1)))
    observation = raw_observation(candidate, tmp_path)
    online = candidate.online()
    assert tuple(candidate_features(online, observation)) == FEATURE_NAMES
    with pytest.raises(ValueError, match="image_timestamp_us differ"):
        candidate_features(
            online,
            replace(observation, image_timestamp_us=observation.image_timestamp_us + 1),
        )
    np.save(observation.point_path, np.empty((0, 3)))
    with pytest.raises(ValueError, match="empty"):
        candidate_features(online, observation)
    with pytest.raises(ValueError, match="intrinsic"):
        project_points([[0.0, 0.0, 1.0]], IDENTITY, np.zeros((3, 3)), (12, 12))


def test_observation_manifest_rejects_fractional_point_width(tmp_path: Path) -> None:
    manifest = tmp_path / "observations.jsonl"
    row = {
        "sample_token": "sample-1",
        "camera": "CAM_FRONT",
        "sample_manifest_sha256": SAMPLE_HASH,
        "lidar_sample_data_token": "sample-1-lidar",
        "camera_sample_data_token": "sample-1-cam-front",
        "point_timestamp_us": POINT_TIMESTAMP_US,
        "image_timestamp_us": IMAGE_TIMESTAMP_US,
        "image_path": "image.png",
        "point_path": "points.bin",
        "intrinsic": np.eye(3).tolist(),
        "point_frame": POINT_FRAME,
        "intrinsic_size": [12, 12],
        "point_width": 5.5,
    }
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="point_width"):
        load_observations(manifest)


def test_evidence_records_full_identity_and_configuration(tmp_path: Path) -> None:
    complete = Candidate.from_dict(candidate_row())
    candidate = complete.online()
    observation = raw_observation(complete, tmp_path)
    row = extract_evidence(
        [candidate],
        {(candidate.sample_token, candidate.camera): observation},
        cell_size=6,
    )[0]
    assert row["sample_manifest_sha256"] == SAMPLE_HASH
    assert row["camera_sample_data_token"] == "sample-1-cam-front"
    assert row["current_transform_sha256"] == transform_sha256(IDENTITY)
    assert row["feature_config"]["cell_size_px"] == 6
    validate_feature_schema()


def test_join_rejects_feature_leakage_and_inconsistent_effect() -> None:
    evidence = evidence_record(0, "train", 0.1)
    effect = effect_record(0, "train", 0.2)
    leaked = copy.deepcopy(evidence)
    leaked["features"]["effect_label"] = 1.0
    with pytest.raises(ValueError, match="feature schema"):
        joined_rows([leaked], [effect])
    effect["practical_effect"] = 0.0
    with pytest.raises(ValueError, match="practical effect"):
        joined_rows([evidence], [effect])


def test_threshold_and_metrics_use_practical_effect() -> None:
    scores = np.array([0.9, 0.8, 0.1])
    practical = np.array([0.3, -0.2, 0.0])
    selected = choose_threshold(scores, practical)
    assert selected["threshold"] == pytest.approx(0.9)
    metrics = action_metrics(
        ["write_candidate", "keep_current", "keep_current"],
        practical,
        ["beneficial", "harmful", "no_reliable_effect"],
    )
    assert metrics["cumulative_practical_effect"] == pytest.approx(0.3)


def _fit_artifact() -> tuple[dict, dict]:
    evidence = []
    effects = []
    for split in ("train", "development"):
        for index, value in enumerate((-0.25, -0.1, 0.0, 0.15, 0.3, 0.4)):
            evidence.append(evidence_record(index, split, value))
            effects.append(effect_record(index, split, value))
    report, artifact = fit_policy(
        joined_rows(evidence, effects), seed=7, harmful_cost=1.0
    )
    return report, artifact


def test_fit_refuses_confirmation_rows() -> None:
    rows = []
    for split in ("train", "development", "confirmation"):
        rows.extend(
            joined_rows(
                [evidence_record(0, split, 0.1)],
                [effect_record(0, split, 0.2)],
            )
        )
    with pytest.raises(ValueError, match="refuses confirmation"):
        fit_policy(rows, seed=7, harmful_cost=1.0)


def test_fit_apply_confirm_are_structurally_separate() -> None:
    fit_report, artifact = _fit_artifact()
    assert fit_report["confirmation_rows_seen"] == 0
    confirmation_evidence = [
        evidence_record(index, "confirmation", value)
        for index, value in enumerate((-0.2, 0.0, 0.25, 0.35))
    ]
    decisions = apply_policy(
        artifact, evidence_rows(confirmation_evidence), policy_sha256=POLICY_HASH
    )
    assert all("effect" not in json.dumps(decision) for decision in decisions)
    confirmation_effects = [
        effect_record(index, "confirmation", value)
        for index, value in enumerate((-0.2, 0.0, 0.25, 0.35))
    ]
    report = confirm_policy(
        artifact,
        confirmation_evidence,
        decisions,
        confirmation_effects,
        policy_sha256=POLICY_HASH,
        bootstrap_replicates=20,
        seed=7,
    )
    assert report["status"] == "frozen_policy_evaluated_on_confirmation"
    assert report["scene_bootstrap_95_percent"]["scene_count"] == 2
    intervals = report["scene_bootstrap_95_percent"]["intervals"]
    assert all("valid_replicates" in interval for interval in intervals.values())
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    ("target", "mutation", "message"),
    [
        ("decision", "score", "recomputation"),
        ("decision", "baseline", "recomputation"),
        ("effect", "label", "label is inconsistent"),
        ("effect", "action", "wrong replay action"),
    ],
)
def test_confirmation_rejects_tampering(
    target: str, mutation: str, message: str
) -> None:
    _, artifact = _fit_artifact()
    evidence = [evidence_record(0, "confirmation", 0.25)]
    decisions = apply_policy(
        artifact, evidence_rows(evidence), policy_sha256=POLICY_HASH
    )
    effects = [effect_record(0, "confirmation", 0.25)]
    if target == "decision" and mutation == "score":
        decisions[0]["score"] = float(decisions[0]["score"]) + 10.0
        decisions[0]["action"] = "write_candidate"
    elif target == "decision":
        decisions[0]["baselines"]["always_keep"]["action"] = "write_candidate"
    elif mutation == "label":
        effects[0]["effect_label"] = "harmful"
    else:
        effects[0]["action"] = "keep_current"
    with pytest.raises(ValueError, match=message):
        confirm_policy(
            artifact,
            evidence,
            decisions,
            effects,
            policy_sha256=POLICY_HASH,
            bootstrap_replicates=10,
            seed=7,
        )


def test_missing_confirmation_confidence_does_not_block_policy() -> None:
    _, artifact = _fit_artifact()
    evidence = [evidence_record(0, "confirmation", 0.25, confidence=None)]
    decisions = apply_policy(
        artifact, evidence_rows(evidence), policy_sha256=POLICY_HASH
    )
    confidence = decisions[0]["baselines"]["backend_confidence"]
    assert confidence["available"] is False
    assert confidence["action"] is None
    report = confirm_policy(
        artifact,
        evidence,
        decisions,
        [effect_record(0, "confirmation", 0.25)],
        policy_sha256=POLICY_HASH,
        bootstrap_replicates=10,
        seed=7,
    )
    assert report["baseline_practical_metrics"]["backend_confidence"] == {
        "status": "unavailable",
        "available_rows": 0,
        "required_rows": 1,
    }


def test_confirmation_rejects_bad_bootstrap_and_sample_manifest() -> None:
    _, artifact = _fit_artifact()
    evidence = [evidence_record(0, "confirmation", 0.25)]
    decisions = apply_policy(
        artifact, evidence_rows(evidence), policy_sha256=POLICY_HASH
    )
    effects = [effect_record(0, "confirmation", 0.25)]
    with pytest.raises(ValueError, match="bootstrap_replicates"):
        confirm_policy(
            artifact,
            evidence,
            decisions,
            effects,
            policy_sha256=POLICY_HASH,
            bootstrap_replicates=0,
            seed=7,
        )
    wrong = copy.deepcopy(evidence)
    wrong[0]["sample_manifest_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="sample manifest"):
        apply_policy(artifact, evidence_rows(wrong), policy_sha256=POLICY_HASH)


def test_standard_json_rejects_nonfinite_values(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    with pytest.raises(ValueError):
        atomic_write_jsonl(path, [{"value": np.nan}])
    path.write_text('{"value": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON"):
        list(read_jsonl(path))


def test_noop_update_and_projection_preserve_point_identity() -> None:
    rotation_deg, translation_m = update_magnitude(IDENTITY, IDENTITY)
    assert rotation_deg == pytest.approx(0.0)
    assert translation_m == pytest.approx(0.0)
    points = np.array([[0.0, 0.0, 2.0], [5.0, 0.0, -1.0]])
    intrinsic = np.array([[2.0, 0.0, 5.0], [0.0, 2.0, 5.0], [0.0, 0.0, 1.0]])
    projection = project_points(points, IDENTITY, intrinsic, (10, 10))
    assert projection.indices.tolist() == [0]
    np.testing.assert_allclose(projection.pixels, [[5.0, 5.0]])


def test_projection_uses_visible_original_indices_and_half_open_image_bounds():
    # A 4 by 3 image accepts its top-left corner and excludes right and bottom edges.
    xyz = np.array([[np.inf, 0, 1], [0, 0, 1], [4, 0, 1], [0, 3, 1],
                    [2, 1, 1], [0, 0, 0.5], [np.nan, 1, 1], [1, 1, -1]])
    with np.errstate(invalid="raise", divide="raise"):
        projection = project_points(xyz, IDENTITY, np.eye(3), (3, 4), min_depth=0.5)
    assert projection.indices.tolist() == [1, 4]
    np.testing.assert_array_equal(projection.pixels, [[0., 0.], [2., 1.]])
    for invalid in (np.nan, np.inf, -0.1):
        with pytest.raises(ValueError, match="min_depth"):
            project_points(xyz, IDENTITY, np.eye(3), (3, 4), min_depth=invalid)
