import json

import numpy as np
import pytest

from hj import NumericalSettings, engine, evolve, run_and_save
from hj.sampling import sample_initial_conditions
from tests.conftest import make_test_cluster, make_test_model_config


@pytest.mark.parametrize(
    "field,value",
    [
        ("encounter_xi", 0),
        ("encounter_xi", 1),
        ("ias15_epsilon", np.nan),
        ("b_max", 0),
        ("slow_threshold", np.inf),
        ("phase_at_pericentre", "yes"),
        ("nbody_early_exit", "yes"),
    ],
)
def test_invalid_numerical_settings_are_rejected(field, value):
    with pytest.raises(ValueError):
        NumericalSettings(**{field: value})


def test_switching_threshold_changes_validity_without_changing_analytic_kick():
    args = (2.0, 60.0, 1.0, 1.0, 1.0, 0.3, 1.0, 0.5, 0.001, 0.5)
    r1 = engine.eval_encounter(*args, integrate=False, need_state=False)
    r2 = engine.eval_encounter(
        *args, tidal_threshold=1e12, integrate=False, need_state=False
    )
    assert r1["analytic_valid"]
    assert not r2["analytic_valid"]
    assert r1["analytic_delta_e"] == r2["analytic_delta_e"]


def test_exact_tidal_solver_conserves_angular_momentum_in_population():
    cfg = make_test_model_config()
    cluster = make_test_cluster()
    state = sample_initial_conditions(1, cluster, np.random.default_rng(1), cfg)
    state.e[:] = 0.98
    state.a[:] = 1.0
    state.m1[:] = 0.5
    state.m2[:] = 0.001
    state.lagrange[:] = 0.99
    evolve(
        state,
        cluster,
        100.0,
        np.random.default_rng(2),
        cfg,
        hybrid_switch=False,
        n_jobs=1,
    )
    ang_err = abs(state.a[0] * (1 - state.e[0] ** 2) / (1 - 0.98**2) - 1)
    assert ang_err < 1e-12


def test_population_metadata_records_custom_controls(tmp_path):
    numerics = NumericalSettings(encounter_xi=1e-6, ias15_epsilon=1e-8, b_max=100.0)
    _, run_dir = run_and_save(
        tmp_path / "custom",
        make_test_cluster(),
        make_test_model_config(numerics=numerics),
        num_systems=4,
        time_myr=0.0,
        seed=42,
        n_jobs=1,
    )
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert NumericalSettings.from_dict(metadata["config"]["numerics"]) == numerics
