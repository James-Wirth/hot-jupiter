import numpy as np
import pytest

from hj import core, evolution
from hj.evolution import run_simulation, sample_initial_conditions
from hj.state import STOP_UNSET, StopCode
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

    run_simulation(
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


def test_empty_encounter_params_shapes_and_dtypes():
    n = 5

    encounter_params = evolution._empty_encounter_params(n)

    assert isinstance(encounter_params, core.EncounterParams)
    assert encounter_params.needs_nbody.shape == (n,)
    assert encounter_params.needs_nbody.dtype == np.bool_
    assert not encounter_params.needs_nbody.any()

    for field in ("v", "b", "lan", "inc", "aop", "m3"):
        arr = getattr(encounter_params, field)
        assert arr.shape == (n,)
        assert arr.dtype == np.float64


def test_sample_encounter_variates_preserves_rng_order():
    n = 4
    seed = 123

    rng_expected = np.random.default_rng(seed)
    expected_u_wt = rng_expected.random(n)
    expected_u_b = rng_expected.random(n)
    expected_u_lan = rng_expected.random(n)
    expected_u_aop = rng_expected.random(n)
    expected_u_inc = rng_expected.random(n)
    expected_u_m3 = rng_expected.random(n)
    expected_n_xyz = rng_expected.standard_normal((3, n))

    encounter_variates = evolution._sample_encounter_variates(
        n, np.random.default_rng(seed)
    )

    assert isinstance(encounter_variates, core.EncounterVariates)
    np.testing.assert_array_equal(encounter_variates.u_wt, expected_u_wt)
    np.testing.assert_array_equal(encounter_variates.u_b, expected_u_b)
    np.testing.assert_array_equal(encounter_variates.u_lan, expected_u_lan)
    np.testing.assert_array_equal(encounter_variates.u_aop, expected_u_aop)
    np.testing.assert_array_equal(encounter_variates.u_inc, expected_u_inc)
    np.testing.assert_array_equal(encounter_variates.u_m3, expected_u_m3)
    np.testing.assert_array_equal(encounter_variates.n_x, expected_n_xyz[0])
    np.testing.assert_array_equal(encounter_variates.n_y, expected_n_xyz[1])
    np.testing.assert_array_equal(encounter_variates.n_z, expected_n_xyz[2])


def test_run_simulation_terminates_all_systems():
    cluster = make_test_cluster()
    cfg = make_test_model_config()
    state = sample_initial_conditions(64, cluster, np.random.default_rng(1), cfg)
    run_simulation(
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


def test_run_simulation_hybrid_mode_terminates():
    cluster = make_test_cluster()
    cfg = make_test_model_config()
    state = sample_initial_conditions(16, cluster, np.random.default_rng(3), cfg)
    run_simulation(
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


def test_run_simulation_deterministic_under_same_seed():
    cluster = make_test_cluster()
    cfg = make_test_model_config()
    seed = 7

    s_a = sample_initial_conditions(64, cluster, np.random.default_rng(seed), cfg)
    run_simulation(
        s_a,
        cluster,
        time_total=200.0,
        rng=np.random.default_rng(seed + 1),
        config=cfg,
        hybrid_switch=False,
        n_jobs=1,
    )

    s_b = sample_initial_conditions(64, cluster, np.random.default_rng(seed), cfg)
    run_simulation(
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


def test_encounter_random_stream_is_independent_of_hybrid_branch(monkeypatch):
    original = evolution._sample_encounter_variates
    recorded = []

    def record(n, rng):
        variates = original(n, rng)
        recorded.append(np.concatenate(variates).copy())
        return variates

    monkeypatch.setattr(evolution, "_sample_encounter_variates", record)
    samples = []
    cfg = make_test_model_config()
    for hybrid in (False, True):
        recorded.clear()
        cluster = make_test_cluster()
        state = sample_initial_conditions(16, cluster, np.random.default_rng(3), cfg)
        run_simulation(
            state,
            cluster,
            200.0,
            np.random.default_rng(4),
            cfg,
            hybrid_switch=hybrid,
            n_jobs=1,
            phase_rng=np.random.default_rng(5),
        )
        samples.append(list(recorded))
    assert min(map(len, samples)) >= 2
    for left, right in zip(*samples, strict=False):
        np.testing.assert_array_equal(left, right)


def test_planetary_phase_is_indexed_by_system(monkeypatch):
    captured = []

    def record(*args, **kwargs):
        captured.append(args[-1])
        return 0.0, 0.0

    monkeypatch.setattr(core, "nbody_encounter_de", record)
    state = sample_initial_conditions(
        4, make_test_cluster(), np.random.default_rng(1), make_test_model_config()
    )
    params = evolution._empty_encounter_params(4)
    for values in params[1:]:
        values.fill(1.0)
    phases = np.array([0.1, 0.2, 0.3, 0.4])
    evolution._batch_nbody(None, np.array([1, 3]), state, params, phases)
    assert captured == [0.2, 0.4]
