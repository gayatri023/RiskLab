"""Regression tests for the parameter-recovery experiment cache."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments.recovery_cache import (
    canonical_metadata,
    inspect_cache,
    quarantine_file,
    save_npy_atomic,
    save_npz_atomic,
    source_fingerprint,
)


def _metadata():
    return {
        "cache_schema_version": 1,
        "agent_index": 0,
        "run": {
            "particles": 5,
            "pops": 2,
            "seed": 17,
            "noise": 0.0,
            "param_names": ["alpha", "forgetting"],
        },
        "target_theta": [0.2, 0.4],
        "observed": [0.1, 0.7],
    }


def _write_valid_result(path: Path, metadata: dict):
    theta = np.tile(np.array([0.25, 0.35]), (5, 1))
    weights = np.full(5, 1.0 / 5.0)
    all_theta = np.stack([theta, theta])
    all_weights = np.stack([weights, weights])
    save_npz_atomic(
        path,
        true=np.asarray(metadata["target_theta"]),
        theta=theta,
        weights=weights,
        distances=np.full(5, 0.05),
        observed=np.asarray(metadata["observed"]),
        epsilons=np.array([np.inf, 0.1]),
        n_sims=np.array(100),
        runtime=np.array(1.0),
        complete=np.array(True),
        termination_reason=np.array("completed"),
        n_populations_completed=np.array(2),
        n_populations_requested=np.array(2),
        incomplete_accepted=np.array(-1),
        acceptance_rates=np.array([1.0, 0.5]),
        ess_history=np.array([5.0, 4.0]),
        ess_final=np.array(4.0),
        acceptance_final=np.array(0.5),
        all_theta=all_theta,
        all_w=all_weights,
        cache_metadata=np.asarray(canonical_metadata(metadata)),
    )


def test_matching_target_configuration_and_result_is_a_cache_hit(tmp_path):
    metadata = _metadata()
    path = tmp_path / "agent_00.npz"
    _write_valid_result(path, metadata)

    valid, reason = inspect_cache(path, metadata)

    assert valid
    assert "matches" in reason


def test_legacy_file_without_cache_fingerprint_is_a_cache_miss(tmp_path):
    path = tmp_path / "agent_00.npz"
    np.savez(path, true=np.array([0.2, 0.4]), observed=np.array([0.1, 0.7]))

    valid, reason = inspect_cache(path, _metadata())

    assert not valid
    assert "missing cache fields" in reason


def test_changed_target_or_run_configuration_invalidates_cache(tmp_path):
    metadata = _metadata()
    path = tmp_path / "agent_00.npz"
    _write_valid_result(path, metadata)

    changed_config = _metadata()
    changed_config["run"]["seed"] = 18
    valid_config, _ = inspect_cache(path, changed_config)

    changed_target = _metadata()
    changed_target["target_theta"][0] = 0.21
    valid_target, _ = inspect_cache(path, changed_target)

    assert not valid_config
    assert not valid_target


def test_cache_rejects_payload_that_disagrees_with_its_metadata(tmp_path):
    metadata = _metadata()
    path = tmp_path / "agent_00.npz"
    _write_valid_result(path, metadata)
    with np.load(path, allow_pickle=False) as archive:
        payload = {name: archive[name] for name in archive.files}
    payload["true"] = np.array([0.3, 0.4])
    np.savez(path, **payload)

    valid, reason = inspect_cache(path, metadata)

    assert not valid
    assert "stored target parameters" in reason


def test_cache_rejects_malformed_npz_without_raising(tmp_path):
    path = tmp_path / "agent_00.npz"
    path.write_bytes(b"not a zip archive")

    valid, reason = inspect_cache(path, _metadata())

    assert not valid
    assert "unreadable cache" in reason


def test_atomic_savers_leave_only_the_final_artifact(tmp_path):
    npz_path = tmp_path / "agent_00.npz"
    npy_path = tmp_path / "true_theta.npy"

    save_npz_atomic(npz_path, values=np.arange(3))
    save_npy_atomic(npy_path, np.arange(2))

    assert np.array_equal(np.load(npz_path)["values"], np.arange(3))
    assert np.array_equal(np.load(npy_path), np.arange(2))
    assert sorted(path.name for path in tmp_path.iterdir()) == ["agent_00.npz", "true_theta.npy"]


def test_quarantine_keeps_old_files_outside_top_level_analyzer_glob(tmp_path):
    output = tmp_path / "parameter_recovery_clean"
    output.mkdir()
    stale = output / "agent_12.npz"
    stale.write_bytes(b"old result")

    archived = quarantine_file(stale, output)

    assert not stale.exists()
    assert archived.is_file()
    assert list(output.glob("agent_*.npz")) == []
    assert ".stale_recovery_cache" in archived.parts


def test_source_fingerprint_changes_when_model_source_changes(tmp_path):
    (tmp_path / "src" / "risklab").mkdir(parents=True)
    (tmp_path / "experiments").mkdir()
    (tmp_path / "src" / "risklab" / "model.py").write_text("VALUE = 1\n")
    for name in ("common.py", "run_recovery.py", "recovery_cache.py"):
        (tmp_path / "experiments" / name).write_text(f"# {name}\n")

    before = source_fingerprint(tmp_path)
    (tmp_path / "src" / "risklab" / "model.py").write_text("VALUE = 2\n")
    after = source_fingerprint(tmp_path)

    assert before != after


def test_incomplete_recovery_result_is_not_a_cache_hit(tmp_path):
    metadata = _metadata()
    path = tmp_path / "agent_00.npz"
    _write_valid_result(path, metadata)

    with np.load(path, allow_pickle=False) as archive:
        payload = {
            name: archive[name]
            for name in archive.files
        }

    payload["complete"] = np.array(False)
    payload["n_populations_completed"] = np.array(1)
    payload["all_theta"] = payload["all_theta"][:1]
    payload["all_w"] = payload["all_w"][:1]
    payload["theta"] = payload["all_theta"][-1]
    payload["weights"] = payload["all_w"][-1]

    np.savez(path, **payload)

    valid, reason = inspect_cache(path, metadata)

    assert not valid
    assert "incomplete" in reason