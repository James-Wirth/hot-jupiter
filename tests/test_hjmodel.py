import json

import numpy as np
import pandas as pd
import pytest

from hj import ExperimentConfig, HJModel, ModelConfig, StopCode
from tests.conftest import (
    make_test_cluster,
    make_test_imf,
    make_test_model_config,
    make_test_plummer_config,
)


def test_caching_and_invalidation(tmp_path):
    base_dir = tmp_path / "data"
    exp_name = "exp1"
    run_dir = base_dir / exp_name / "run_000"
    run_dir.mkdir(parents=True)
    results_path = run_dir / "results.parquet"
    df_orig = pd.DataFrame([{"r": 1.0, "stop_code": StopCode.HJ.value}])
    df_orig.to_parquet(results_path, engine="pyarrow")

    model = HJModel(name=exp_name, base_dir=base_dir)
    df1 = model.df
    assert not df1.empty
    _ = model.results
    model.invalidate_cache()
    assert model._df is None and model._results_cached is None
    df2 = model.df
    pd.testing.assert_frame_equal(df1, df2)
    assert df2 is not df1


def test_allocate_new_run_dir_increments(tmp_path):
    base_dir = tmp_path / "data"
    model = HJModel(name="exp2", base_dir=base_dir)
    (model.exp_path / "run_000").mkdir(parents=True)
    (model.exp_path / "run_001").mkdir(parents=True)
    next_dir = model._allocate_new_run_dir()
    assert next_dir.name == "run_002"
    assert next_dir.exists()


def test_run_records_replayable_provenance_and_system_ids(tmp_path):
    cluster = make_test_cluster()
    cfg = make_test_model_config()
    first = HJModel("first", tmp_path)
    first.run(0.0, 8, cluster, cfg, hybrid_switch=False, seed=None, n_jobs=1)
    metadata = json.loads((tmp_path / "first/run_000/metadata.json").read_text())
    assert metadata["status"] == "complete"
    assert metadata["packages"]["rebound"]
    assert metadata["random_stream_scheme"] == "initial_encounter_phase_v1"
    assert ModelConfig.from_dict(metadata["config"]) == cfg
    assert metadata["cluster"] == cluster.to_dict()
    np.testing.assert_array_equal(first.df.system_id, np.arange(8))
    assert first.df.replicate_id.nunique() == 1
    second = HJModel("replay", tmp_path)
    second.run(
        0.0,
        8,
        cluster,
        cfg,
        hybrid_switch=False,
        seed=metadata["seed_entropy"],
        n_jobs=1,
    )
    pd.testing.assert_frame_equal(first.df, second.df)


def test_from_toml_runs_its_own_config(tmp_path):
    cfg = ExperimentConfig(
        name="toml",
        base_dir=tmp_path,
        time_myr=0.0,
        num_systems=8,
        seed=42,
        n_jobs=1,
        cluster=make_test_plummer_config(),
        imf=make_test_imf(),
    )
    path = tmp_path / "experiment.toml"
    path.write_text(cfg.to_toml())
    model = HJModel.from_toml(path)
    assert model.experiment == cfg
    assert model.exp_path == tmp_path / "toml"
    model.run_config()
    explicit = HJModel("explicit", tmp_path)
    explicit.run_config(cfg)
    pd.testing.assert_frame_equal(model.df, explicit.df)


def test_run_config_requires_a_config(tmp_path):
    with pytest.raises(ValueError, match="No experiment config"):
        HJModel("empty", tmp_path).run_config()
