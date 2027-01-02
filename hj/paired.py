from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hj.cluster import Cluster
from hj.config import ExperimentConfig, ModelConfig, NumericalSettings, PairedConfig
from hj.io import load_runs, runtime_metadata, write_json_atomic
from hj.runner import run_and_save
from hj.stats import (
    outcome_diagnostics,
    outcome_intervals,
    paired_outcome_transitions,
    paired_replicate_comparison,
    replicate_intervals,
)

__all__ = ["run_paired_experiment", "run_paired_from_config"]


def _pick(*values: Any) -> Any:
    return next((v for v in values if v is not None), None)


def _completed_seeds(
    arm_dir: Path,
    expected: dict[str, Any],
    allowed_seeds: set[int],
    source_hash: str,
) -> set[int]:
    completed: set[int] = set()
    if not arm_dir.exists():
        return completed
    for directory in sorted(arm_dir.glob("run_*")):
        meta_path = directory / "metadata.json"
        if not meta_path.exists():
            raise ValueError(f"Missing metadata in {directory}")
        meta = json.loads(meta_path.read_text())
        seed = meta["seed_entropy"]
        if seed not in allowed_seeds:
            raise ValueError(f"Unexpected replicate seed in {directory}")
        if meta.get("source_sha256") != source_hash:
            raise ValueError(f"Source differs in {directory}")
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Configuration differs in {directory}")
        has_results = (directory / "results.parquet").exists()
        if meta["status"] != "complete":
            if has_results:
                raise ValueError(f"Incomplete run has results in {directory}")
            continue
        if not has_results:
            raise ValueError(f"Completed run has no results in {directory}")
        if seed in completed:
            raise ValueError(f"Duplicate completed replicate seed in {arm_dir}")
        completed.add(seed)
    return completed


def _summarize_paired(
    output: Path,
    arm_dirs: dict[str, Path],
    completed_pairs: set[int],
    r_max: float,
) -> pd.DataFrame | None:
    paired_ids = {str(s) for s in completed_pairs}
    init_cols = [
        "replicate_id",
        "system_id",
        "e_init",
        "a_init",
        "m1",
        "m2",
        "lagrange",
    ]
    frames: dict[str, pd.DataFrame] = {}
    initial: pd.DataFrame | None = None
    for label, arm_dir in arm_dirs.items():
        df = load_runs(arm_dir)
        df = df[df.replicate_id.isin(paired_ids)].sort_values(
            ["replicate_id", "system_id"]
        )
        cur_init = df[init_cols].reset_index(drop=True)
        if initial is None:
            initial = cur_init
        elif not initial.equals(cur_init):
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
    treatment_neg = frames["treatment"].merge(
        negative[keys], on=keys, validate="one_to_one"
    )
    paired_outcome_transitions(treatment_neg, negative).to_csv(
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
    output: Path | str,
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
        or time_myr < 0.0
        or not np.isfinite(effective_r_max)
        or effective_r_max <= 0.0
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

    provenance = runtime_metadata()
    configuration: dict[str, Any] = {
        "num_systems": num_systems,
        "time_myr": float(time_myr),
        "seed": seed,
        "cluster": cluster.to_dict(),
        "cluster_type": type(cluster).__name__,
        **{k: v for k, v in config.to_dict().items() if k != "numerics"},
        "r_max": effective_r_max,
        "treatment_numerics": treatment_numerics.to_dict(),
        "baseline_numerics": baseline_numerics.to_dict(),
        "baseline_hybrid": baseline_hybrid,
        **{
            k: provenance[k]
            for k in ("source_sha256", "packages", "python", "platform")
        },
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

    arm_dirs = {label: output / label for label in ("baseline", "treatment")}
    for arm_dir in arm_dirs.values():
        arm_dir.mkdir(parents=True, exist_ok=True)
    modes = {"baseline": baseline_hybrid, "treatment": True}
    configs = {
        "baseline": replace(config, numerics=baseline_numerics),
        "treatment": replace(config, numerics=treatment_numerics),
    }
    completed = {
        label: _completed_seeds(
            arm_dir,
            {
                "num_systems": num_systems,
                "time_myr": float(time_myr),
                "cluster": cluster.to_dict(),
                "cluster_type": type(cluster).__name__,
                "config": configs[label].to_dict(),
                "hybrid_switch": modes[label],
            },
            set(seeds),
            provenance["source_sha256"],
        )
        for label, arm_dir in arm_dirs.items()
    }
    write_json_atomic(manifest_path, manifest)

    all_seeds = set(seeds)
    result: pd.DataFrame | None = None
    last_summarized: set[int] | None = None
    try:
        for index, rep_seed in enumerate(seeds):
            for label, arm_dir in arm_dirs.items():
                if rep_seed not in completed[label]:
                    run_and_save(
                        arm_dir,
                        cluster,
                        configs[label],
                        num_systems=num_systems,
                        time_myr=time_myr,
                        hybrid_switch=modes[label],
                        seed=rep_seed,
                        n_jobs=n_jobs,
                    )
                    completed[label].add(rep_seed)
            paired = completed["baseline"] & completed["treatment"]
            manifest["completed_pairs"] = len(paired)
            write_json_atomic(manifest_path, manifest)
            result = _summarize_paired(output, arm_dirs, paired, effective_r_max)
            last_summarized = set(paired)
            print(f"Completed pair {index + 1}/{num_replicates}", flush=True)
        if last_summarized != all_seeds or result is None:
            result = _summarize_paired(output, arm_dirs, all_seeds, effective_r_max)
        manifest["status"] = "complete"
        manifest.pop("error", None)
        write_json_atomic(manifest_path, manifest)
        assert result is not None
        return result
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        write_json_atomic(manifest_path, manifest)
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
    paired = experiment.paired or PairedConfig()
    resolved_output = Path(
        _pick(output, paired.output, experiment.base_dir / f"{experiment.name}_paired")
    )
    resolved_treatment = (
        treatment_numerics
        if treatment_numerics is not None
        else replace(experiment.model.numerics, phase_at_pericentre=True)
    )
    resolved_baseline = (
        baseline_numerics
        if baseline_numerics is not None
        else (
            replace(
                paired.baseline_numerics,
                phase_at_pericentre=resolved_treatment.phase_at_pericentre,
            )
            if paired.baseline_numerics is not None
            else resolved_treatment
        )
    )
    return run_paired_experiment(
        resolved_output,
        cluster=experiment.cluster,
        config=experiment.model,
        num_replicates=_pick(num_replicates, paired.num_replicates),
        num_systems=_pick(num_systems, experiment.num_systems),
        time_myr=_pick(time_myr, experiment.time_myr),
        seed=_pick(seed, experiment.seed, 42),
        treatment_numerics=resolved_treatment,
        baseline_numerics=resolved_baseline,
        baseline_hybrid=_pick(baseline_hybrid, paired.baseline_hybrid),
        r_max=_pick(r_max, paired.r_max, experiment.cluster.r_max),
        n_jobs=_pick(n_jobs, experiment.n_jobs),
        resume=resume,
    )
