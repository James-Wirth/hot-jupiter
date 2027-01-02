from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hj import engine
from hj.cluster import Cluster, Dehnen, Plummer
from hj.config import ExperimentConfig, ModelConfig
from hj.io import allocate_run_dir, runtime_metadata, save_run, write_json_atomic
from hj.sampling import sample_initial_conditions
from hj.types import (
    IAS15_ADAPTIVE_MODE,
    IAS15_MIN_DT,
    STOP_UNSET,
    RunResult,
    State,
)

__all__ = [
    "evolve",
    "simulate",
    "simulate_experiment",
    "run_and_save",
    "run_experiment",
]

logger = logging.getLogger(__name__)
_MAX_STEPS: int = 1_000_000


def evolve(
    state: State,
    cluster: Cluster,
    time_total: float,
    rng: np.random.Generator,
    config: ModelConfig,
    *,
    hybrid_switch: bool = True,
    n_jobs: int = -1,
    phase_rng: np.random.Generator | None = None,
) -> None:
    n = len(state)
    if n == 0 or int(np.count_nonzero(state.stop_code == STOP_UNSET)) == 0:
        return
    if phase_rng is None:
        phase_rng = np.random.default_rng(rng.integers(0, 2**63))

    engine.run_full_simulation(
        state=state,
        cluster=cluster,
        time_total=time_total,
        rng_state=rng.integers(0, 2**64, size=n, dtype=np.uint64),
        phase_rng_state=phase_rng.integers(0, 2**64, size=n, dtype=np.uint64),
        config=config,
        plummer_params=cluster._c_params() if isinstance(cluster, Plummer) else None,
        dehnen_params=cluster._c_params() if isinstance(cluster, Dehnen) else None,
        hybrid_switch=hybrid_switch,
        n_jobs=n_jobs,
        max_steps=_MAX_STEPS,
    )
    n_remaining = int(np.count_nonzero(state.stop_code == STOP_UNSET))
    if n_remaining > 0:
        raise RuntimeError(
            f"Reached {_MAX_STEPS} steps with {n_remaining} active systems"
        )


def _prepare_run(
    cluster: Cluster,
    config: ModelConfig,
    *,
    num_systems: int,
    time_myr: float,
    hybrid_switch: bool,
    seed: int | None,
    n_jobs: int,
) -> tuple[
    np.random.SeedSequence,
    tuple[np.random.Generator, np.random.Generator, np.random.Generator],
    dict[str, Any],
]:
    if not np.isfinite(time_myr) or time_myr < 0.0:
        raise ValueError("time_myr must be >= 0")
    if num_systems <= 0:
        raise ValueError("num_systems must be > 0")

    seed_seq = np.random.SeedSequence(seed)
    streams = seed_seq.spawn(3)
    initial_rng, encounter_rng, phase_rng = (np.random.default_rng(s) for s in streams)
    metadata: dict[str, Any] = {
        **runtime_metadata(),
        "time_myr": float(time_myr),
        "num_systems": num_systems,
        "hybrid_switch": hybrid_switch,
        "seed_entropy": seed_seq.entropy,
        "random_stream_scheme": "initial_encounter_phase_v1",
        "random_stream_spawn_keys": [list(s.spawn_key) for s in streams],
        "bit_generator": type(encounter_rng.bit_generator).__name__,
        "cluster_type": type(cluster).__name__,
        "cluster": cluster.to_dict(),
        "config": config.to_dict(),
        "integrator": "ias15",
        "engine": "c",
        "nbody_backend": "rebound_c",
        "ias15_adaptive_mode": IAS15_ADAPTIVE_MODE,
        "ias15_min_dt": IAS15_MIN_DT,
        "n_jobs": n_jobs,
    }
    return seed_seq, (initial_rng, encounter_rng, phase_rng), metadata


def _execute_prepared(
    cluster: Cluster,
    config: ModelConfig,
    *,
    num_systems: int,
    time_myr: float,
    hybrid_switch: bool,
    n_jobs: int,
    seed_seq: np.random.SeedSequence,
    rngs: tuple[np.random.Generator, np.random.Generator, np.random.Generator],
    metadata: dict[str, Any],
) -> RunResult:
    initial_rng, encounter_rng, phase_rng = rngs
    state = sample_initial_conditions(num_systems, cluster, initial_rng, config)
    evolve(
        state,
        cluster,
        float(time_myr),
        encounter_rng,
        config,
        hybrid_switch=hybrid_switch,
        n_jobs=n_jobs,
        phase_rng=phase_rng,
    )
    df = pd.DataFrame(
        {
            "system_id": np.arange(num_systems, dtype=np.int64),
            "replicate_id": [str(seed_seq.entropy)] * num_systems,
            "r": np.asarray(
                cluster.radius(state.lagrange_final, float(time_myr)), dtype=np.float64
            ),
            "e_init": state.e_init,
            "a_init": state.a_init,
            "m1": state.m1,
            "m1_final": state.m1_final,
            "m2": state.m2,
            "m2_final": state.m2_final,
            "lagrange": state.lagrange,
            "lagrange_final": state.lagrange_final,
            "e": state.e,
            "a": state.a,
            "r_p": state.r_p,
            "obliquity": state.obliquity,
            "omega_star": state.omega_star,
            "n_exchanges": state.n_exchanges,
            "companion_survived": state.comp_active.astype(np.int32),
            "n_scatterings": state.n_scatterings,
            "escaped": state.escaped.astype(np.int32),
            "escape_time": state.escape_time,
            "stop_code": state.stop_code.astype(np.int32),
            "stop_time": state.stop_time,
        }
    )
    return RunResult(df=df, metadata={**metadata, "status": "complete"})


def simulate(
    cluster: Cluster,
    config: ModelConfig,
    *,
    num_systems: int,
    time_myr: float,
    hybrid_switch: bool = True,
    seed: int | None = None,
    n_jobs: int = -1,
) -> RunResult:
    seed_seq, rngs, metadata = _prepare_run(
        cluster,
        config,
        num_systems=num_systems,
        time_myr=time_myr,
        hybrid_switch=hybrid_switch,
        seed=seed,
        n_jobs=n_jobs,
    )
    return _execute_prepared(
        cluster,
        config,
        num_systems=num_systems,
        time_myr=time_myr,
        hybrid_switch=hybrid_switch,
        n_jobs=n_jobs,
        seed_seq=seed_seq,
        rngs=rngs,
        metadata=metadata,
    )


def simulate_experiment(experiment: ExperimentConfig) -> RunResult:
    return simulate(
        experiment.cluster,
        experiment.model,
        num_systems=experiment.num_systems,
        time_myr=experiment.time_myr,
        hybrid_switch=experiment.hybrid_switch,
        seed=experiment.seed,
        n_jobs=experiment.n_jobs,
    )


def run_and_save(
    exp_dir: Path | str,
    cluster: Cluster,
    config: ModelConfig,
    *,
    num_systems: int,
    time_myr: float,
    hybrid_switch: bool = True,
    seed: int | None = None,
    n_jobs: int = -1,
) -> tuple[RunResult, Path]:
    seed_seq, rngs, metadata = _prepare_run(
        cluster,
        config,
        num_systems=num_systems,
        time_myr=time_myr,
        hybrid_switch=hybrid_switch,
        seed=seed,
        n_jobs=n_jobs,
    )
    run_dir = allocate_run_dir(exp_dir)
    metadata_path = run_dir / "metadata.json"
    running_meta = {**metadata, "status": "running"}
    write_json_atomic(metadata_path, running_meta)
    logger.info(
        "Evaluating %d systems (t = %s Myr) in %s", num_systems, time_myr, run_dir
    )
    try:
        result = _execute_prepared(
            cluster,
            config,
            num_systems=num_systems,
            time_myr=time_myr,
            hybrid_switch=hybrid_switch,
            n_jobs=n_jobs,
            seed_seq=seed_seq,
            rngs=rngs,
            metadata=metadata,
        )
        save_run(result, run_dir)
        return result, run_dir
    except Exception as exc:
        running_meta["status"] = "failed"
        running_meta["error"] = f"{type(exc).__name__}: {exc}"
        write_json_atomic(metadata_path, running_meta)
        raise


def run_experiment(
    experiment: ExperimentConfig, *, output_dir: Path | str | None = None
) -> tuple[RunResult, Path]:
    return run_and_save(
        experiment.output_dir if output_dir is None else output_dir,
        experiment.cluster,
        experiment.model,
        num_systems=experiment.num_systems,
        time_myr=experiment.time_myr,
        hybrid_switch=experiment.hybrid_switch,
        seed=experiment.seed,
        n_jobs=experiment.n_jobs,
    )
