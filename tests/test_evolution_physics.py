from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hj import (
    EvolutionConfig,
    ExperimentConfig,
    NumericalSettings,
    StopCode,
    TabulatedCluster,
    engine,
    evolve,
    simulate,
    simulate_experiment,
)
from hj.sampling import sample_initial_conditions
from hj.types import STOP_UNSET
from tests.conftest import make_test_cluster, make_test_model_config


def test_47_tuc_toml_remains_runnable_with_default_evolution(tmp_path):
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "47_tuc.toml"
    cfg = ExperimentConfig.from_toml(cfg_path)
    assert cfg.model.evolution == EvolutionConfig()
    assert not cfg.model.evolution.has_extended_evolution

    rt_path = tmp_path / "47_tuc_rt.toml"
    rt_path.write_text(cfg.to_toml())
    assert ExperimentConfig.from_toml(rt_path) == cfg

    small_cfg = replace(cfg, num_systems=8, time_myr=10.0, n_jobs=1)
    res = simulate_experiment(small_cfg)
    assert len(res.df) == 8
    np.testing.assert_array_equal(res.df["lagrange_final"], res.df["lagrange"])


def test_evolution_config_validation_and_toml_roundtrip(tmp_path):
    with pytest.raises(ValueError):
        EvolutionConfig(ns_retention_fraction=1.5)
    with pytest.raises(ValueError):
        EvolutionConfig(bh_retention_fraction=-0.1)
    with pytest.raises(ValueError):
        EvolutionConfig(relaxation_time_myr=0.0)
    with pytest.raises(ValueError):
        EvolutionConfig(rgb_max_radius_au=-1.0)
    with pytest.raises(ValueError, match="Unknown key"):
        EvolutionConfig.from_dict({"bad_key": 1})

    toml_path = tmp_path / "evo.toml"
    toml_path.write_text(
        """
[experiment]
name = "ext_evo"
time_myr = 50.0
num_systems = 4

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

[evolution]
evolving_perturber_imf = true
ns_retention_fraction = 0.05
bh_retention_fraction = 0.2
radial_diffusion = true
relaxation_time_myr = 2500.0
mass_segregation_strength = 0.8
host_stellar_evolution = true
rgb_max_radius_au = 0.75
"""
    )
    cfg = ExperimentConfig.from_toml(toml_path)
    ev = cfg.model.evolution
    assert ev.evolving_perturber_imf is True
    assert ev.radial_diffusion is True
    assert ev.host_stellar_evolution is True
    assert ev.relaxation_time_myr == 2500.0
    assert ev.rgb_max_radius_au == 0.75
    assert ev.has_extended_evolution

    rt = tmp_path / "rt.toml"
    rt.write_text(cfg.to_toml())
    assert ExperimentConfig.from_toml(rt) == cfg


def test_evolving_perturber_imf_ms_turnoff_and_ifmr():
    # Massive 50 M_sun star: MS at 1 Myr -> 17.5 M_sun BH at 10 Myr
    m_ms, kind_ms = engine.evolve_perturber_mass(50.0, 1.0)
    assert kind_ms == 0
    assert m_ms == pytest.approx(50.0)

    m_bh, kind_bh = engine.evolve_perturber_mass(50.0, 10.0)
    assert kind_bh == 3
    assert m_bh == pytest.approx(17.5)

    # 12 M_sun star -> 1.4 M_sun NS at 100 Myr
    m_ns, kind_ns = engine.evolve_perturber_mass(12.0, 100.0)
    assert kind_ns == 2
    assert m_ns == pytest.approx(1.4)

    # 2.0 M_sun star -> Kalirai et al. (2008) WD at 12 Gyr; 0.8 M_sun remains MS
    m_wd, kind_wd = engine.evolve_perturber_mass(2.0, 12000.0)
    assert kind_wd == 1
    assert m_wd == pytest.approx(0.109 * 2.0 + 0.394)

    m_low, kind_low = engine.evolve_perturber_mass(0.8, 12000.0)
    assert kind_low == 0
    assert m_low == pytest.approx(0.8)


def test_radial_diffusion_and_mass_segregation_separate_heavy_and_light_hosts():
    cluster = make_test_cluster(N0=2.0e5, R0=2.0, M_avg=0.5)
    cfg = replace(
        make_test_model_config(),
        evolution=EvolutionConfig(
            radial_diffusion=True,
            relaxation_time_myr=1000.0,
            mass_segregation_strength=1.5,
        ),
    )

    n = 128
    state = sample_initial_conditions(n, cluster, np.random.default_rng(7), cfg)
    state.lagrange[:] = 0.5
    state.lagrange_final[:] = 0.5
    state.m1[: n // 2] = 1.5  # heavy hosts sink toward core
    state.m1[n // 2 :] = 0.15  # light hosts drift outward
    state.m1_final[:] = state.m1
    state.a[:] = 1.0
    state.e[:] = 0.2

    evolve(
        state,
        cluster,
        time_total=2500.0,
        rng=np.random.default_rng(8),
        config=cfg,
        hybrid_switch=False,
        n_jobs=1,
    )

    # Initial lagrange stays immutable while lagrange_final diffuses with mass segregation
    np.testing.assert_array_equal(state.lagrange, 0.5)
    heavy_mean = float(np.mean(state.lagrange_final[: n // 2]))
    light_mean = float(np.mean(state.lagrange_final[n // 2 :]))
    assert heavy_mean < 0.45
    assert light_mean > 0.55
    assert heavy_mean < light_mean


def test_host_stellar_evolution_engulfs_close_planet_and_expands_wide_orbit():
    cluster = make_test_cluster(N0=1.0e5, R0=5.0)
    cfg = replace(
        make_test_model_config(),
        evolution=EvolutionConfig(
            host_stellar_evolution=True,
            rgb_max_radius_au=0.5,
        ),
    )

    state = sample_initial_conditions(2, cluster, np.random.default_rng(1), cfg)
    state.m1[:] = 2.0  # t_MS ~ 1771 Myr, t_GB ~ 212 Myr -> WD ~ 0.612 M_sun by 2500 Myr
    state.m1_final[:] = 2.0
    state.e[:] = 0.05
    state.a[0] = 0.30  # q = 0.285 au < R_RGB (~0.71 au) -> engulfed (TD)
    state.a[1] = 3.00  # q = 2.85 au > R_RGB -> survives & expands adiabatically
    state.lagrange[:] = 0.99  # outer halo -> negligible flybys
    state.lagrange_final[:] = 0.99

    evolve(
        state,
        cluster,
        time_total=2500.0,
        rng=np.random.default_rng(2),
        config=cfg,
        hybrid_switch=False,
        n_jobs=1,
    )

    m_wd_expected = 0.109 * 2.0 + 0.394
    assert state.stop_code[0] == StopCode.TD
    assert state.stop_code[1] == StopCode.NM
    assert state.m1_final[1] == pytest.approx(m_wd_expected, rel=1e-9)
    assert state.a[1] == pytest.approx(3.00 * (2.0 / m_wd_expected), rel=1e-2)


def test_tabulated_cluster_and_full_evolution_thread_invariance():
    plummer = make_test_cluster(N0=5.0e5, R0=1.5)
    lag_grid = np.linspace(1e-4, 0.98, 64)
    t_grid = np.linspace(0.0, 200.0, 16)
    lag_m, t_m = np.meshgrid(lag_grid, t_grid, indexing="ij")
    r_m = np.asarray(plummer.radius(lag_m, t_m), dtype=np.float64)
    env = plummer.local_environment(r_m, t_m)
    tab = TabulatedCluster(
        lag_grid,
        t_grid,
        r_m,
        np.asarray(env.n_tot, dtype=np.float64),
        np.asarray(env.sigma_v, dtype=np.float64),
        m_avg=plummer.M_avg,
        r_max=plummer.r_max,
    )

    cfg = replace(
        make_test_model_config(),
        numerics=NumericalSettings(),
        evolution=EvolutionConfig(
            evolving_perturber_imf=True,
            radial_diffusion=True,
            host_stellar_evolution=True,
        ),
    )

    r1 = simulate(
        tab,
        cfg,
        num_systems=24,
        time_myr=100.0,
        hybrid_switch=True,
        seed=42,
        n_jobs=1,
    )
    r4 = simulate(
        tab,
        cfg,
        num_systems=24,
        time_myr=100.0,
        hybrid_switch=True,
        seed=42,
        n_jobs=4,
    )
    assert (r1.df["stop_code"] != STOP_UNSET).all()
    for col in (
        "e",
        "a",
        "r_p",
        "m1_final",
        "lagrange_final",
        "r",
        "stop_code",
        "stop_time",
    ):
        np.testing.assert_array_equal(r1.df[col].to_numpy(), r4.df[col].to_numpy())
