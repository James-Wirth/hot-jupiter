from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from hj import ExperimentConfig, NumericalSettings, engine, evolve, run_and_save
from hj.sampling import sample_initial_conditions
from hj.types import STOP_UNSET, G, StopCode
from tests.conftest import make_test_cluster, make_test_model_config


def _hut_tidal_derivs(e, a, m1, m2, k_p, tau_p, r_p):
    mass_ratio = m2 / m1
    n2 = 1.0e12 * G * (1.0 + mass_ratio) * m1 / (a**3)
    e2 = e * e
    e4, e6, e8, e10 = e2**2, e2**3, e2**4, e2**5
    f_e = (
        1.0
        + (45.0 / 14.0) * e2
        + 8.0 * e4
        + (685.0 / 224.0) * e6
        + (255.0 / 448.0) * e8
        + (25.0 / 1792.0) * e10
    ) / (1.0 + 3.0 * e2 + (3.0 / 8.0) * e4)
    common = -21.0 * k_p * tau_p * n2 / mass_ratio * ((r_p / a) ** 5) * f_e
    ome2 = 1.0 - e2
    return [common * e / (ome2**6.5) / 2.0, common * a * e2 / (ome2**7.5)]


@pytest.mark.parametrize(
    ("e0", "a0", "dt"),
    [
        (0.5, 2.0, 100.0),
        (0.98, 2.0, 50.0),
        (0.995, 3.0, 200.0),
        (0.998, 5.0, 10.0),
        (0.05, 0.04, 500.0),
    ],
)
def test_exact_o1_tidal_solver_matches_dop853_and_conserves_angular_momentum(
    e0, a0, dt
):
    m1, m2 = 0.8, 1.0e-3
    k_p, tau_p, r_p, e_floor = 0.25, 2.1e-14, 4.7e-4, 1.0e-3
    table = engine.default_tidal_table()

    def rhs(_t, y):
        if y[0] <= e_floor:
            return [0.0, 0.0]
        return _hut_tidal_derivs(y[0], y[1], m1, m2, k_p, tau_p, r_p)

    def ev_floor(_t, y):
        return y[0] - e_floor

    ev_floor.terminal = True
    ev_floor.direction = -1

    sol = solve_ivp(
        rhs,
        (0.0, dt),
        [e0, a0],
        method="DOP853",
        rtol=1e-13,
        atol=1e-15,
        events=ev_floor,
    )
    assert sol.success
    e_ref, a_ref = float(sol.y[0, -1]), float(sol.y[1, -1])

    e_new, a_new = engine.apply_tidal_exact(
        e0, a0, m1, m2, dt, k_p, tau_p, r_p, e_floor, table
    )

    assert abs(e_new - e_ref) < 1e-11
    assert abs(a_new - a_ref) / a_ref < 1e-11

    alpha0 = a0 * (1.0 - e0 * e0)
    alpha1 = a_new * (1.0 - e_new * e_new)
    assert abs(alpha1 - alpha0) / alpha0 < 1e-13


def test_numerics_toml_overrides_and_roundtrip(tmp_path):
    default_num = NumericalSettings()
    assert default_num.nbody_early_exit is True
    assert default_num.ias15_epsilon == 1.0e-7

    toml_path = tmp_path / "custom.toml"
    toml_path.write_text(
        """
[experiment]
name = "custom_test"
time_myr = 50.0
num_systems = 8

[cluster]
N0 = 5.0e5
R0 = 1.5
A = 0.0
M_avg = 0.5
M0 = 2.5e5
M1 = 2.5e5
T_AGE = 1000.0

[imf]
m_min = 0.1
m_br = 0.5
m_max = 10.0
alpha1 = -1.3
alpha2 = -2.3

[numerics]
ias15_epsilon = 1.0e-8
phase_at_pericentre = false
"""
    )
    cfg = ExperimentConfig.from_toml(toml_path)
    assert cfg.model.numerics.ias15_epsilon == 1.0e-8
    assert cfg.model.numerics.phase_at_pericentre is False

    rt = tmp_path / "rt.toml"
    rt.write_text(cfg.to_toml())
    assert ExperimentConfig.from_toml(rt) == cfg

    with pytest.raises(ValueError, match="Unknown key"):
        NumericalSettings.from_dict({"preset": "wirth2025"})


@pytest.mark.parametrize("hybrid_switch", [False, True])
def test_c_engine_is_deterministic_and_thread_invariant(hybrid_switch):
    assert engine.is_available()
    cluster = make_test_cluster()
    cfg = replace(make_test_model_config(), numerics=NumericalSettings())

    s1 = sample_initial_conditions(32, cluster, np.random.default_rng(11), cfg)
    evolve(
        s1,
        cluster,
        time_total=150.0,
        rng=np.random.default_rng(22),
        config=cfg,
        hybrid_switch=hybrid_switch,
        n_jobs=1,
        phase_rng=np.random.default_rng(33),
    )

    s2 = sample_initial_conditions(32, cluster, np.random.default_rng(11), cfg)
    evolve(
        s2,
        cluster,
        time_total=150.0,
        rng=np.random.default_rng(22),
        config=cfg,
        hybrid_switch=hybrid_switch,
        n_jobs=4,
        phase_rng=np.random.default_rng(33),
    )

    assert (s1.stop_code != STOP_UNSET).all()
    assert set(s1.stop_code.tolist()).issubset({sc.value for sc in StopCode})
    for col in ("e", "a", "stop_code", "stop_time", "t"):
        np.testing.assert_array_equal(getattr(s1, col), getattr(s2, col))


def test_run_metadata_records_c_engine(tmp_path):
    cluster = make_test_cluster()
    cfg = replace(make_test_model_config(), numerics=NumericalSettings())
    _, run_dir = run_and_save(
        tmp_path / "meta_test",
        cluster,
        cfg,
        num_systems=8,
        time_myr=50.0,
        hybrid_switch=False,
        seed=42,
        n_jobs=1,
    )
    meta = json.loads((run_dir / "metadata.json").read_text())
    assert meta["engine"] == "c"
    assert meta["nbody_backend"] == "rebound_c"
