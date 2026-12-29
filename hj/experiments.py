from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hj.clusters import Cluster
from hj.config import ExperimentConfig, ModelConfig, NumericalSettings
from hj.diagnostics import outcome_diagnostics
from hj.model import HJModel, _write_json_atomic
from hj.provenance import runtime_metadata
from hj.statistics import (
    outcome_intervals,
    paired_outcome_transitions,
    paired_replicate_comparison,
    replicate_intervals,
)

__all__ = ["run_paired_experiment", "run_paired_from_config"]


def _completed_seeds(
    model: HJModel,
    expected: dict[str, Any],
    allowed_seeds: set[int],
    source_hash: str,
) -> set[int]:
    completed: set[int] = set()
    for directory in sorted(model.exp_path.glob("run_*")):
        metadata_path = directory / "metadata.json"
        if not metadata_path.exists():
            raise ValueError(f"Missing metadata in {directory}")
        metadata = json.loads(metadata_path.read_text())
        seed = metadata["seed_entropy"]
        if seed not in allowed_seeds:
            raise ValueError(f"Unexpected replicate seed in {directory}")
        if metadata.get("source_sha256") != source_hash:
            raise ValueError(f"Source differs in {directory}")
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Configuration differs in {directory}")
        if metadata["status"] != "complete":
            if (directory / "results.parquet").exists():
                raise ValueError(f"Incomplete run has results in {directory}")
            continue
        if not (directory / "results.parquet").exists():
            raise ValueError(f"Completed run has no results in {directory}")
        if seed in completed:
            raise ValueError(f"Duplicate completed replicate seed in {model.exp_path}")
        completed.add(seed)
    return completed


def _summarize(
    output: Path,
    models: dict[str, HJModel],
    completed_pairs: set[int],
    r_max: float,
) -> pd.DataFrame | None:
    paired_ids = {str(seed) for seed in completed_pairs}
    frames: dict[str, pd.DataFrame] = {}
    initial_columns = [
        "replicate_id",
        "system_id",
        "e_init",
        "a_init",
        "m1",
        "m2",
        "lagrange",
    ]
    initial: pd.DataFrame | None = None
    for label, model in models.items():
        model.invalidate_cache()
        df = model.df
        df = df[df.replicate_id.isin(paired_ids)].sort_values(
            ["replicate_id", "system_id"]
        )
        if initial is None:
            initial = df[initial_columns].reset_index(drop=True)
        elif not initial.equals(df[initial_columns].reset_index(drop=True)):
            raise ValueError("Paired treatments have different initial populations")
        frames[label] = df[df.r <= r_max]
        if set(frames[label].replicate_id) != paired_ids:
            raise ValueError("Radius selection removed an entire replicate")
        outcome_intervals(frames[label].stop_code, method="exact").to_csv(
            output / f"{label}_outcomes.csv"
        )
        outcome_diagnostics(frames[label]).to_csv(output / f"{label}_diagnostics.csv")
        if len(paired_ids) >= 2:
            replicate_intervals(frames[label]).to_csv(
                output / f"{label}_replicates.csv"
            )
    paired_outcome_transitions(frames["treatment"], frames["baseline"]).to_csv(
        output / "transition_counts.csv"
    )
    negative = frames["baseline"][frames["baseline"].e < 0]
    keys = ["replicate_id", "system_id"]
    treatment_negative = frames["treatment"].merge(
        negative[keys], on=keys, validate="one_to_one"
    )
    paired_outcome_transitions(treatment_negative, negative).to_csv(
        output / "negative_e_transition_counts.csv"
    )
    if len(paired_ids) >= 2:
        comparison = paired_replicate_comparison(
            frames["treatment"], frames["baseline"]
        )
        comparison.to_csv(output / "paired_comparison.csv")
        return comparison
    return None


def run_paired_experiment(
    output: Path,
    *,
    cluster: Cluster,
    config: ModelConfig,
    num_replicates: int,
    num_systems: int,
    time_myr: float,
    seed: int = 42,
    treatment_numerics: NumericalSettings | None = None,
    baseline_numerics: NumericalSettings | None = None,
    baseline_hybrid: bool = False,
    r_max: float | None = None,
    n_jobs: int = 1,
    resume: bool = False,
) -> pd.DataFrame:
    if num_replicates < 2 or num_systems < 1:
        raise ValueError("Require at least two replicates and one system per replicate")
    effective_r_max = cluster.r_max if r_max is None else float(r_max)
    if (
        not np.isfinite(time_myr)
        or time_myr < 0
        or not np.isfinite(effective_r_max)
        or effective_r_max <= 0
    ):
        raise ValueError("Require finite time >= 0 and finite radius > 0")
    treatment_numerics = (
        replace(config.numerics, phase_at_pericentre=True)
        if treatment_numerics is None
        else treatment_numerics
    )
    baseline_numerics = (
        treatment_numerics if baseline_numerics is None else baseline_numerics
    )
    if treatment_numerics.phase_at_pericentre != baseline_numerics.phase_at_pericentre:
        raise ValueError("Paired treatments must use the same phase reference")
    if (
        treatment_numerics.encounter_xi != baseline_numerics.encounter_xi
        and not treatment_numerics.phase_at_pericentre
    ):
        raise ValueError("Cutoff comparisons must align phases at pericentre")

    treatment_config = replace(config, numerics=treatment_numerics)
    baseline_config = replace(config, numerics=baseline_numerics)

    provenance = runtime_metadata()
    configuration: dict[str, Any] = {
        "num_systems": num_systems,
        "time_myr": float(time_myr),
        "seed": seed,
        "cluster": cluster.to_dict(),
        "cluster_type": type(cluster).__name__,
        "imf": config.imf.to_dict(),
        "population": config.population.to_dict(),
        "planet": config.planet.to_dict(),
        "stopping": config.stopping.to_dict(),
        "r_max": effective_r_max,
        "treatment_numerics": treatment_numerics.to_dict(),
        "baseline_numerics": baseline_numerics.to_dict(),
        "baseline_hybrid": baseline_hybrid,
        "source_sha256": provenance["source_sha256"],
        "packages": provenance["packages"],
        "python": provenance["python"],
        "platform": provenance["platform"],
    }
    output = Path(output)
    manifest_path = output / "manifest.json"
    if output.exists():
        if not resume:
            raise FileExistsError(
                "Output exists; use resume with the same configuration"
            )
        manifest = json.loads(manifest_path.read_text())
        if manifest["configuration"] != configuration:
            raise ValueError(
                "Cannot resume with a different configuration, source or environment"
            )
        if num_replicates < manifest["num_replicates"]:
            raise ValueError("Cannot reduce the replicate count when resuming")
    else:
        output.mkdir(parents=True)
        manifest = {"configuration": configuration, "provenance": provenance}

    seeds = [
        int(child.generate_state(1, dtype=np.uint64)[0])
        for child in np.random.SeedSequence(seed).spawn(num_replicates)
    ]
    if len(set(seeds)) != len(seeds):
        raise RuntimeError("Replicate seeds collided")
    manifest.update(
        {
            "num_replicates": num_replicates,
            "replicate_seeds": seeds,
            "status": "running",
            "n_jobs": n_jobs,
        }
    )
    models = {label: HJModel(label, output) for label in ("baseline", "treatment")}
    modes = {"baseline": baseline_hybrid, "treatment": True}
    configs = {"baseline": baseline_config, "treatment": treatment_config}
    completed: dict[str, set[int]] = {}
    for label, model in models.items():
        expected = {
            "num_systems": num_systems,
            "time_myr": float(time_myr),
            "cluster": cluster.to_dict(),
            "cluster_type": type(cluster).__name__,
            "config": configs[label].to_dict(),
            "hybrid_switch": modes[label],
        }
        completed[label] = _completed_seeds(
            model, expected, set(seeds), provenance["source_sha256"]
        )
    _write_json_atomic(manifest_path, manifest)

    all_seeds = set(seeds)
    result: pd.DataFrame | None = None
    last_summarized: set[int] | None = None
    try:
        for index, replicate_seed in enumerate(seeds):
            for label, model in models.items():
                if replicate_seed in completed[label]:
                    continue
                model.run(
                    time_myr,
                    num_systems,
                    cluster,
                    configs[label],
                    hybrid_switch=modes[label],
                    seed=replicate_seed,
                    n_jobs=n_jobs,
                )
                completed[label].add(replicate_seed)
            paired = completed["baseline"] & completed["treatment"]
            manifest["completed_pairs"] = len(paired)
            _write_json_atomic(manifest_path, manifest)
            result = _summarize(output, models, paired, effective_r_max)
            last_summarized = set(paired)
            print(f"Completed pair {index + 1}/{num_replicates}", flush=True)
        if last_summarized != all_seeds or result is None:
            result = _summarize(output, models, all_seeds, effective_r_max)
        manifest["status"] = "complete"
        manifest.pop("error", None)
        _write_json_atomic(manifest_path, manifest)
        assert result is not None
        return result
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        _write_json_atomic(manifest_path, manifest)
        raise


def run_paired_from_config(
    experiment: ExperimentConfig,
    output: Path | str | None = None,
    *,
    num_replicates: int | None = None,
    num_systems: int | None = None,
    time_myr: float | None = None,
    seed: int | None = None,
    treatment_numerics: NumericalSettings | None = None,
    baseline_numerics: NumericalSettings | None = None,
    baseline_hybrid: bool | None = None,
    r_max: float | None = None,
    n_jobs: int | None = None,
    resume: bool = False,
) -> pd.DataFrame:
    paired = experiment.paired
    resolved_output = (
        Path(output)
        if output is not None
        else (
            paired.output if paired is not None and paired.output is not None else None
        )
    )
    if resolved_output is None:
        resolved_output = experiment.base_dir / f"{experiment.name}_paired"

    resolved_replicates = (
        num_replicates
        if num_replicates is not None
        else (paired.num_replicates if paired is not None else 8)
    )
    resolved_systems = (
        num_systems if num_systems is not None else experiment.num_systems
    )
    resolved_time = time_myr if time_myr is not None else experiment.time_myr
    resolved_seed = (
        seed
        if seed is not None
        else (experiment.seed if experiment.seed is not None else 42)
    )
    resolved_baseline_hybrid = (
        baseline_hybrid
        if baseline_hybrid is not None
        else (paired.baseline_hybrid if paired is not None else False)
    )
    resolved_r_max = (
        r_max
        if r_max is not None
        else (paired.r_max if paired is not None else experiment.cluster.r_max)
    )
    resolved_jobs = n_jobs if n_jobs is not None else experiment.n_jobs

    resolved_treatment = (
        treatment_numerics
        if treatment_numerics is not None
        else replace(experiment.numerics, phase_at_pericentre=True)
    )
    if baseline_numerics is not None:
        resolved_baseline = baseline_numerics
    elif paired is not None and paired.baseline_numerics is not None:
        resolved_baseline = replace(
            paired.baseline_numerics,
            phase_at_pericentre=resolved_treatment.phase_at_pericentre,
        )
    else:
        resolved_baseline = resolved_treatment

    return run_paired_experiment(
        resolved_output,
        cluster=experiment.build_cluster(),
        config=experiment.model,
        num_replicates=resolved_replicates,
        num_systems=resolved_systems,
        time_myr=resolved_time,
        seed=resolved_seed,
        treatment_numerics=resolved_treatment,
        baseline_numerics=resolved_baseline,
        baseline_hybrid=resolved_baseline_hybrid,
        r_max=resolved_r_max,
        n_jobs=resolved_jobs,
        resume=resume,
    )
