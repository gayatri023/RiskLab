"""Validated, atomic cache helpers for the synthetic recovery experiment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import time_ns
from typing import Any

import numpy as np


CACHE_SCHEMA_VERSION = 1

_REQUIRED_RESULT_FIELDS = {
    "true",
    "theta",
    "weights",
    "distances",
    "observed",
    "epsilons",
    "n_sims",
    "runtime",
    "complete",
    "termination_reason",
    "n_populations_completed",
    "n_populations_requested",
    "incomplete_accepted",
    "acceptance_rates",
    "ess_history",
    "ess_final",
    "acceptance_final",
    "all_theta",
    "all_w",
    "cache_metadata",
}


def canonical_metadata(metadata: dict[str, Any]) -> str:
    """Return deterministic JSON suitable for an exact cache key."""
    return json.dumps(
        metadata,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def source_fingerprint(project_root: str | Path) -> str:
    """Hash the model and recovery-runner sources that determine a cached fit."""
    root = Path(project_root).resolve()
    source_root = root / "src" / "risklab"

    paths = set(source_root.rglob("*.py"))
    paths.update(
        {
            root / "experiments" / "common.py",
            root / "experiments" / "run_recovery.py",
            root / "experiments" / "recovery_cache.py",
        }
    )

    missing = [path for path in paths if not path.is_file()]
    if missing:
        names = ", ".join(
            str(path.relative_to(root)) for path in sorted(missing)
        )
        raise FileNotFoundError(
            f"Cannot fingerprint missing recovery source files: {names}"
        )

    digest = hashlib.sha256()

    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")

    return digest.hexdigest()


def _integer_scalar(value: Any) -> int | None:
    """Return an integer scalar, or None if the value is invalid."""
    array = np.asarray(value)

    if array.shape != ():
        return None

    item = array.item()

    if isinstance(item, (bool, np.bool_)):
        return None

    try:
        number = float(item)
    except (TypeError, ValueError, OverflowError):
        return None

    if not np.isfinite(number) or not number.is_integer():
        return None

    return int(number)


def _finite_scalar(value: Any) -> float | None:
    """Return a finite numeric scalar, or None if the value is invalid."""
    array = np.asarray(value)

    if array.shape != ():
        return None

    try:
        number = float(array.item())
    except (TypeError, ValueError, OverflowError):
        return None

    if not np.isfinite(number):
        return None

    return number


def inspect_cache(
    path: str | Path,
    expected_metadata: dict[str, Any],
) -> tuple[bool, str]:
    """Validate a saved result against its target, configuration and payload."""
    cache_path = Path(path)

    if not cache_path.is_file():
        return False, "file does not exist"

    try:
        with np.load(cache_path, allow_pickle=False) as data:
            missing = sorted(
                _REQUIRED_RESULT_FIELDS.difference(data.files)
            )
            if missing:
                return False, f"missing cache fields: {', '.join(missing)}"

            # Validate exact metadata, including target, run configuration
            # and source fingerprint.
            stored_metadata = np.asarray(data["cache_metadata"])

            if stored_metadata.shape != ():
                return False, "cache metadata is not a scalar JSON value"

            expected_json = canonical_metadata(expected_metadata)

            if str(stored_metadata.item()) != expected_json:
                return False, (
                    "target/configuration/source fingerprint does not match"
                )

            # Validate target and observations.
            expected_target = np.asarray(
                expected_metadata["target_theta"],
                dtype=float,
            )
            expected_observed = np.asarray(
                expected_metadata["observed"],
                dtype=float,
            )

            stored_target = np.asarray(data["true"], dtype=float)
            stored_observed = np.asarray(data["observed"], dtype=float)

            if not np.array_equal(stored_target, expected_target):
                return False, "stored target parameters do not match"

            if not np.array_equal(stored_observed, expected_observed):
                return False, "stored observations do not match"

            if not np.all(np.isfinite(stored_target)):
                return False, "stored target parameters are non-finite"

            if not np.all(np.isfinite(stored_observed)):
                return False, "stored observations are non-finite"

            # Expected dimensions come from the requested experiment.
            run = expected_metadata["run"]

            n_particles = int(run["particles"])
            n_populations = int(run["pops"])
            n_parameters = len(run["param_names"])

            if n_particles < 1 or n_populations < 1 or n_parameters < 1:
                return False, "invalid expected run dimensions"

            # Validate population counts.
            completed = _integer_scalar(
                data["n_populations_completed"]
            )
            requested = _integer_scalar(
                data["n_populations_requested"]
            )

            if completed is None or requested is None:
                return False, "population counts must be integer scalars"

            if requested != n_populations:
                return False, "requested population count does not match"

            if completed < 1 or completed > requested:
                return False, "completed population count is invalid"

            # The completion field must actually be a Boolean scalar.
            complete_array = np.asarray(data["complete"])

            if (
                complete_array.shape != ()
                or complete_array.dtype.kind != "b"
            ):
                return False, "completion flag must be a Boolean scalar"

            complete = bool(complete_array.item())

            if complete != (completed == requested):
                return False, (
                    "completion flag conflicts with population counts"
                )

            # A partial ABC-SMC run is never a reusable recovery result.
            if not complete:
                return False, (
                    "incomplete recovery runs cannot be reused"
                )

            # Validate the final posterior.
            theta = np.asarray(data["theta"], dtype=float)
            weights = np.asarray(data["weights"], dtype=float)
            distances = np.asarray(data["distances"], dtype=float)

            if theta.shape != (n_particles, n_parameters):
                return False, "posterior particle array has the wrong shape"

            if (
                weights.shape != (n_particles,)
                or distances.shape != (n_particles,)
            ):
                return False, (
                    "posterior weights/distances have the wrong shape"
                )

            if not np.all(np.isfinite(theta)):
                return False, "posterior particles contain non-finite values"

            if not np.all(np.isfinite(weights)):
                return False, "posterior weights contain non-finite values"

            if not np.all(np.isfinite(distances)) or np.any(distances < 0.0):
                return False, "posterior distances are invalid"

            if np.any(weights < 0.0):
                return False, "posterior weights contain negative values"

            if not np.isclose(weights.sum(), 1.0, atol=1e-8):
                return False, "posterior weights are not normalised"

            # Validate all saved populations.
            all_theta = np.asarray(data["all_theta"], dtype=float)
            all_weights = np.asarray(data["all_w"], dtype=float)

            if all_theta.shape != (
                completed,
                n_particles,
                n_parameters,
            ):
                return False, "saved population particles have the wrong shape"

            if all_weights.shape != (completed, n_particles):
                return False, "saved population weights have the wrong shape"

            if not np.all(np.isfinite(all_theta)):
                return False, "saved populations contain non-finite particles"

            if not np.all(np.isfinite(all_weights)):
                return False, "saved populations contain non-finite weights"

            if np.any(all_weights < 0.0):
                return False, "saved populations contain negative weights"

            if not np.allclose(
                all_weights.sum(axis=1),
                1.0,
                atol=1e-8,
            ):
                return False, "saved population weights are not normalised"

            if not np.array_equal(theta, all_theta[-1]):
                return False, (
                    "posterior does not match the last completed population"
                )

            if not np.array_equal(weights, all_weights[-1]):
                return False, (
                    "posterior weights do not match the last completed population"
                )

            # Validate population-level diagnostic histories.
            epsilons = np.asarray(data["epsilons"], dtype=float)
            acceptance_rates = np.asarray(
                data["acceptance_rates"],
                dtype=float,
            )
            ess_history = np.asarray(data["ess_history"], dtype=float)

            if (
                epsilons.shape != (completed,)
                or acceptance_rates.shape != (completed,)
                or ess_history.shape != (completed,)
            ):
                return False, "population diagnostic histories have wrong shapes"

            # The initial epsilon may be +inf. Later values must be finite.
            if (
                np.any(np.isnan(epsilons))
                or np.any(epsilons < 0.0)
                or np.any(np.isinf(epsilons[1:]))
            ):
                return False, "epsilon history contains invalid values"

            if not np.all(np.isfinite(acceptance_rates)):
                return False, "acceptance history contains non-finite values"

            if np.any(acceptance_rates < 0.0) or np.any(
                acceptance_rates > 1.0
            ):
                return False, "acceptance history is outside [0, 1]"

            if not np.all(np.isfinite(ess_history)):
                return False, "ESS history contains non-finite values"

            if np.any(ess_history <= 0.0) or np.any(
                ess_history > n_particles
            ):
                return False, "ESS history is outside valid bounds"

            # Validate run-level diagnostic scalars.
            n_sims = _integer_scalar(data["n_sims"])
            runtime = _finite_scalar(data["runtime"])
            ess_final = _finite_scalar(data["ess_final"])
            acceptance_final = _finite_scalar(data["acceptance_final"])
            incomplete_accepted = _integer_scalar(
                data["incomplete_accepted"]
            )

            if n_sims is None or n_sims < 1:
                return False, "simulation count is invalid"

            if runtime is None or runtime < 0.0:
                return False, "runtime is invalid"

            if ess_final is None or not (
                0.0 < ess_final <= n_particles
            ):
                return False, "final ESS is invalid"

            if acceptance_final is None or not (
                0.0 <= acceptance_final <= 1.0
            ):
                return False, "final acceptance rate is invalid"

            if incomplete_accepted is None or incomplete_accepted < -1:
                return False, "incomplete accepted count is invalid"

            # Termination reason must be a non-empty string scalar.
            reason_array = np.asarray(data["termination_reason"])

            if (
                reason_array.shape != ()
                or reason_array.dtype.kind not in {"U", "S"}
                or not str(reason_array.item()).strip()
            ):
                return False, "termination reason is invalid"

    except Exception as exc:
        # Corrupt, truncated or structurally invalid archives are cache misses.
        return False, f"unreadable cache ({type(exc).__name__}: {exc})"

    return True, (
        "cache matches target, configuration, source fingerprint "
        "and result invariants"
    )


def save_npz_atomic(path: str | Path, **arrays: Any) -> None:
    """Write an NPZ to a temporary sibling and replace the destination atomically."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary = destination.with_name(
        f".{destination.stem}.{time_ns()}.tmp.npz"
    )

    try:
        np.savez(temporary, **arrays)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def save_npy_atomic(path: str | Path, array: np.ndarray) -> None:
    """Write an NPY to a temporary sibling and replace the destination atomically."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary = destination.with_name(
        f".{destination.stem}.{time_ns()}.tmp.npy"
    )

    try:
        np.save(temporary, array)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def quarantine_file(
    path: str | Path,
    output_dir: str | Path,
) -> Path:
    """Move an obsolete/corrupt artifact outside analyzer globs."""
    source = Path(path)
    output = Path(output_dir)

    archive_dir = (
        output.parent
        / ".stale_recovery_cache"
        / output.name
    )
    archive_dir.mkdir(parents=True, exist_ok=True)

    stamp = time_ns()
    destination = archive_dir / f"{source.stem}_{stamp}{source.suffix}"

    counter = 1
    while destination.exists():
        destination = archive_dir / (
            f"{source.stem}_{stamp}_{counter}{source.suffix}"
        )
        counter += 1

    source.replace(destination)
    return destination