from __future__ import annotations

import json

import numpy as np
import pandas as pd

from hj import (
    ExperimentConfig,
    ModelConfig,
    load_run,
    load_runs,
    run_and_save,
    run_experiment,
    save_run,
    simulate,
    simulate_experiment,
)
from hj.io import allocate_run_dir
from tests.conftest import make_test_cluster, make_test_model_config


def test_allocate_run_dir_increments(tmp_path):
    exp_dir = tmp_path / "exp2"
    (exp_dir / "run_000").mkdir(parents=True)
    (exp_dir / "run_001").mkdir(parents=True)
    next_dir = allocate_run_dir(exp_dir)
    assert next_dir.name == "run_002"
    assert next_dir.exists()


def test_simulate_is_pure_and_save_load_roundtrips(tmp_path):
    cluster = make_test_cluster()
    cfg = make_test_model_config()
    result = simulate(
        cluster,
        cfg,
        num_systems=8,
        time_myr=0.0,
        hybrid_switch=False,
        seed=42,
        n_jobs=1,
    )
    assert list(tmp_path.iterdir()) == []
    assert len(result.df) == 8
    assert result.metadata["status"] == "complete"

    run_dir = allocate_run_dir(tmp_path / "saved")
    save_run(result, run_dir)
    loaded = load_run(run_dir)
    pd.testing.assert_frame_equal(result.df, loaded.df)
    assert loaded.metadata["seed_entropy"] == result.metadata["seed_entropy"]


def test_run_records_replayable_provenance_and_system_ids(tmp_path):
    cluster = make_test_cluster()
    cfg = make_test_model_config()
    first, run_dir = run_and_save(
        tmp_path / "first",
        cluster,
        cfg,
        num_systems=8,
        time_myr=0.0,
        hybrid_switch=False,
        seed=None,
        n_jobs=1,
    )
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["status"] == "complete"
    assert metadata["packages"]["rebound"]
    assert metadata["random_stream_scheme"] == "initial_encounter_phase_v1"
    assert ModelConfig.from_dict(metadata["config"]) == cfg
    assert metadata["cluster"] == cluster.to_dict()
    np.testing.assert_array_equal(first.df.system_id, np.arange(8))
    assert first.df.replicate_id.nunique() == 1

    replay = simulate(
        cluster,
        cfg,
        num_systems=8,
        time_myr=0.0,
        hybrid_switch=False,
        seed=metadata["seed_entropy"],
        n_jobs=1,
    )
    pd.testing.assert_frame_equal(first.df, replay.df)


def test_experiment_config_simulate_and_run_match(tmp_path):
    cfg = ExperimentConfig(
        name="toml",
        base_dir=tmp_path,
        time_myr=0.0,
        num_systems=8,
        seed=42,
        n_jobs=1,
        cluster=make_test_cluster(),
        model=make_test_model_config(),
    )
    path = tmp_path / "experiment.toml"
    path.write_text(cfg.to_toml())
    loaded_cfg = ExperimentConfig.from_toml(path)
    assert loaded_cfg == cfg

    in_mem = simulate_experiment(loaded_cfg)
    saved, run_dir = run_experiment(loaded_cfg)
    assert run_dir == tmp_path / "toml" / "run_000"
    pd.testing.assert_frame_equal(in_mem.df, saved.df)

    aggregated = load_runs(loaded_cfg.output_dir)
    assert list(aggregated["run_id"].unique()) == ["run_000"]
    pd.testing.assert_frame_equal(in_mem.df, aggregated.drop(columns=["run_id"]))
