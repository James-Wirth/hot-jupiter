import numpy as np
import pytest

from hj.runner import evolve
from hj.sampling import sample_initial_conditions
from hj.types import STOP_UNSET, StopCode
from tests.conftest import make_test_cluster, make_test_model_config


@pytest.mark.parametrize("remaining_time", [0.0, 0.01])
def test_tidal_evolution_stops_at_simulation_horizon(remaining_time):
    cluster = make_test_cluster()
    cfg = make_test_model_config()
    state = sample_initial_conditions(1, cluster, np.random.default_rng(1), cfg)
    state.e[:] = 0.98
    state.a[:] = 1.0
    state.m1[:] = 0.5
    state.m2[:] = 0.001
    state.lagrange[:] = 0.99
    state.t[:] = 10000.0 - remaining_time

    evolve(
        state,
        cluster,
        time_total=10000.0,
        rng=np.random.default_rng(2),
        config=cfg,
        hybrid_switch=False,
        n_jobs=1,
    )

    assert state.t[0] == 10000.0
    assert state.stop_time[0] == 10000.0
    assert state.stop_code[0] == StopCode.NM
    assert 0.97999 < state.e[0] <= 0.98
    assert 0.9999 < state.a[0] <= 1.0
    if remaining_time == 0.0:
        assert state.e[0] == 0.98
        assert state.a[0] == 1.0


def test_sample_initial_conditions_reproducible():
    cluster = make_test_cluster()
    cfg = make_test_model_config()
    seed = 12345
    s1 = sample_initial_conditions(16, cluster, np.random.default_rng(seed), cfg)
    s2 = sample_initial_conditions(16, cluster, np.random.default_rng(seed), cfg)
    for col in ("e_init", "a_init", "m1", "m2", "lagrange", "e", "a"):
        np.testing.assert_array_equal(getattr(s1, col), getattr(s2, col))
    assert np.array_equal(s1.e, s1.e_init)
    assert np.array_equal(s1.a, s1.a_init)
    assert (s1.stop_code == STOP_UNSET).all()


def test_evolve_terminates_all_systems():
    cluster = make_test_cluster()
    cfg = make_test_model_config()
    state = sample_initial_conditions(64, cluster, np.random.default_rng(1), cfg)
    evolve(
        state,
        cluster,
        time_total=200.0,
        rng=np.random.default_rng(2),
        config=cfg,
        hybrid_switch=False,
        n_jobs=1,
    )
    assert (state.stop_code != STOP_UNSET).all()
    assert set(state.stop_code.tolist()).issubset({sc.value for sc in StopCode})


def test_evolve_hybrid_mode_terminates():
    cluster = make_test_cluster()
    cfg = make_test_model_config()
    state = sample_initial_conditions(16, cluster, np.random.default_rng(3), cfg)
    evolve(
        state,
        cluster,
        time_total=200.0,
        rng=np.random.default_rng(4),
        config=cfg,
        hybrid_switch=True,
        n_jobs=1,
    )
    assert (state.stop_code != STOP_UNSET).all()
    assert set(state.stop_code.tolist()).issubset({sc.value for sc in StopCode})


def test_evolve_deterministic_under_same_seed():
    cluster = make_test_cluster()
    cfg = make_test_model_config()
    seed = 7

    s_a = sample_initial_conditions(64, cluster, np.random.default_rng(seed), cfg)
    evolve(
        s_a,
        cluster,
        time_total=200.0,
        rng=np.random.default_rng(seed + 1),
        config=cfg,
        hybrid_switch=False,
        n_jobs=1,
    )

    s_b = sample_initial_conditions(64, cluster, np.random.default_rng(seed), cfg)
    evolve(
        s_b,
        cluster,
        time_total=200.0,
        rng=np.random.default_rng(seed + 1),
        config=cfg,
        hybrid_switch=False,
        n_jobs=1,
    )

    for col in ("e", "a", "stop_code", "stop_time", "t"):
        np.testing.assert_array_equal(getattr(s_a, col), getattr(s_b, col))
