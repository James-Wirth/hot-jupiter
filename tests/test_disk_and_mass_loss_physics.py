from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from hj import (
    EFF,
    ArchitectureConfig,
    ExperimentConfig,
    PlanetConfig,
    engine,
    evolve,
    simulate,
)
from hj.sampling import sample_initial_conditions
from hj.types import STOP_UNSET
from tests.conftest import make_test_cluster, make_test_model_config


def test_disk_and_mass_loss_config_validation_and_toml_roundtrip(tmp_path):
    with pytest.raises(ValueError):
        ArchitectureConfig(disk_lifetime_myr=0.0)
    with pytest.raises(ValueError):
        ArchitectureConfig(disk_tau_e_myr=-0.1)
    with pytest.raises(ValueError):
        ArchitectureConfig(disk_tau_a_myr=-1.0)
    with pytest.raises(ValueError):
        ArchitectureConfig(xuv_efficiency=1.5)
    with pytest.raises(ValueError):
        ArchitectureConfig(rlof_factor=0.9)
    with pytest.raises(ValueError):
        ArchitectureConfig(core_mass_msun=0.0)

    toml_path = tmp_path / "ymc_disk_ml.toml"
    toml_path.write_text(
        """
[experiment]
name = "ymc_disk_ml"
time_myr = 50.0
num_systems = 8
hybrid_switch = false
seed = 19
n_jobs = 1

[cluster]
type = "eff"
M0 = 5.0e4
a0 = 0.5
a1 = 1.5
gamma = 2.6
M_avg = 0.5
t_exp = 5.0
T_AGE = 50.0

[imf]
m_min = 0.1
m_br = 0.5
m_max = 20.0
alpha1 = -1.3
alpha2 = -2.3

[architecture]
gas_disk_damping = true
disk_lifetime_myr = 6.0
disk_tau_e_myr = 0.2
disk_tau_a_myr = 4.0
disk_inner_edge_au = 0.04
planetary_mass_loss = true
xuv_efficiency = 0.15
xuv_sat_time_myr = 100.0
rlof_factor = 2.0
rlof_timescale_myr = 15.0
core_mass_msun = 3.0e-5
"""
    )
    cfg = ExperimentConfig.from_toml(toml_path)
    ar = cfg.model.architecture
    assert ar.gas_disk_damping is True
    assert ar.planetary_mass_loss is True
    assert ar.disk_lifetime_myr == 6.0
    assert ar.xuv_efficiency == 0.15
    assert ar.has_extended_architecture

    rt = tmp_path / "rt.toml"
    rt.write_text(cfg.to_toml())
    assert ExperimentConfig.from_toml(rt) == cfg


def test_gas_disk_exact_damping_migration_inner_edge_and_dispersal_cutoff():
    e0, a0 = 0.5, 5.0
    t_disk, tau_e, tau_a, a_in = 5.0, 0.5, 2.0, 0.05

    # Active disk step [0, 2] Myr
    e1, a1 = engine.apply_gas_disk(
        e0,
        a0,
        0.0,
        2.0,
        t_disk=t_disk,
        tau_e_myr=tau_e,
        tau_a_myr=tau_a,
        a_inner_au=a_in,
    )
    assert e1 == pytest.approx(e0 * math.exp(-2.0 / tau_e), rel=1e-12)
    assert a1 == pytest.approx(a0 * math.exp(-2.0 / tau_a), rel=1e-12)

    # Step straddling disk dispersal [3, 12] Myr only damps for 2 Myr
    e2, a2 = engine.apply_gas_disk(
        e0,
        a0,
        3.0,
        12.0,
        t_disk=t_disk,
        tau_e_myr=tau_e,
        tau_a_myr=tau_a,
        a_inner_au=a_in,
    )
    assert e2 == pytest.approx(e1, rel=1e-12)
    assert a2 == pytest.approx(a1, rel=1e-12)

    # Post-dispersal [5, 20] Myr: no effect
    e3, a3 = engine.apply_gas_disk(
        e0,
        a0,
        5.0,
        20.0,
        t_disk=t_disk,
        tau_e_myr=tau_e,
        tau_a_myr=tau_a,
        a_inner_au=a_in,
    )
    assert e3 == pytest.approx(e0)
    assert a3 == pytest.approx(a0)

    # Migration halts at inner cavity edge a_in
    _, a_edge = engine.apply_gas_disk(
        0.1, 0.08, 0.0, 5.0, t_disk=5.0, tau_e_myr=0.5, tau_a_myr=0.5, a_inner_au=a_in
    )
    assert a_edge == pytest.approx(a_in)


def test_xuv_photoevaporation_saturated_and_decaying_fluence_and_core_floor():
    pl = PlanetConfig()
    m1 = 1.0
    m2_0 = 1.5e-4  # ~0.15 M_J Saturn/sub-Saturn
    r_p0 = pl.radius
    a_close = 0.02
    t_sat = 100.0
    eps = 0.1
    m_core = 3.0e-5

    # Exact analytic check across saturated + decaying phase [0, 500] Myr (RLOF disabled)
    m2_out, rp_out = engine.apply_planetary_mass_loss(
        m2_0,
        r_p0,
        m1,
        a_close,
        0.0,
        0.0,
        500.0,
        xuv_efficiency=eps,
        xuv_sat_time_myr=t_sat,
        rlof_factor=1.0,
        core_mass_msun=m_core,
    )
    dt_eff = t_sat + (t_sat / 0.23) * (1.0 - (500.0 / t_sat) ** (-0.23))
    a_xuv = 1.7120e-3 * eps * (r_p0**3) / (a_close**2)
    m2_exact = math.sqrt(max(m_core**2, m2_0**2 - 2.0 * a_xuv * dt_eff))
    assert m2_out == pytest.approx(m2_exact, rel=1e-9)
    assert m2_out < m2_0
    assert rp_out < r_p0

    # Wide orbit (5 au): negligible XUV mass loss
    m2_wide, _ = engine.apply_planetary_mass_loss(
        m2_0, r_p0, m1, 5.0, 0.0, 0.0, 500.0, rlof_factor=1.0, core_mass_msun=m_core
    )
    assert m2_wide == pytest.approx(m2_0, rel=1e-5)

    # Extreme irradiation strips completely down to bare core m_core and radius 0.25 * r_p0
    m2_bare, rp_bare = engine.apply_planetary_mass_loss(
        m2_0,
        r_p0,
        1.5,
        0.015,
        0.0,
        0.0,
        5000.0,
        xuv_efficiency=0.5,
        rlof_factor=1.0,
        core_mass_msun=m_core,
    )
    assert m2_bare == pytest.approx(m_core, rel=1e-12)
    assert rp_bare == pytest.approx(0.25 * r_p0, rel=1e-12)


def test_partial_roche_lobe_overflow_strips_grazing_planet_into_hot_neptune():
    pl = PlanetConfig()
    m1, m2_0, r_p0 = 1.0, 1.0e-3, pl.radius
    r_td = pl.eta * r_p0 * ((m1 / m2_0) ** (1.0 / 3.0))
    m_core = 3.0e-5

    # Grazing pericentre q = 1.25 * R_td (inside rlof_factor = 2.0): strips envelope cleanly
    q_graze = 1.25 * r_td
    m2_stripped, rp_stripped = engine.apply_planetary_mass_loss(
        m2_0,
        r_p0,
        m1,
        q_graze,
        0.0,
        0.0,
        50.0,
        xuv_efficiency=0.0,
        rlof_factor=2.0,
        rlof_timescale_myr=10.0,
        core_mass_msun=m_core,
    )
    assert m_core <= m2_stripped < 0.2 * m2_0
    assert rp_stripped < r_p0

    # Outside RLOF zone (q = 2.5 * R_td): zero RLOF stripping
    m2_safe, _ = engine.apply_planetary_mass_loss(
        m2_0,
        r_p0,
        m1,
        2.5 * r_td,
        0.0,
        0.0,
        50.0,
        xuv_efficiency=0.0,
        rlof_factor=2.0,
        rlof_timescale_myr=10.0,
        core_mass_msun=m_core,
    )
    assert m2_safe == pytest.approx(m2_0)


def test_gas_disk_damps_eccentricity_in_full_simulation_and_is_thread_invariant():
    ymc = EFF(M0=5.0e4, a0=0.5, a1=1.5, gamma=2.6, M_avg=0.5, t_exp=5.0, T_AGE=50.0)
    cfg = replace(
        make_test_model_config(),
        architecture=ArchitectureConfig(
            sample_planet_mass=True,
            mass_radius_relation=True,
            gas_disk_damping=True,
            disk_lifetime_myr=5.0,
            disk_tau_e_myr=0.5,
            disk_tau_a_myr=5.0,
            planetary_mass_loss=True,
            xuv_efficiency=0.15,
            rlof_factor=2.0,
        ),
    )

    r1 = simulate(
        ymc, cfg, num_systems=24, time_myr=20.0, hybrid_switch=True, seed=42, n_jobs=1
    )
    r4 = simulate(
        ymc, cfg, num_systems=24, time_myr=20.0, hybrid_switch=True, seed=42, n_jobs=4
    )
    assert (r1.df["stop_code"] != STOP_UNSET).all()
    assert (r1.df["m2_final"] <= r1.df["m2"] + 1e-15).all()
    for col in ("e", "a", "r_p", "m2_final", "stop_code", "stop_time"):
        np.testing.assert_array_equal(r1.df[col].to_numpy(), r4.df[col].to_numpy())

    # Verify early gas disk actually damps e and migrates a in an isolated halo system
    cluster = make_test_cluster(N0=1.0e5, R0=5.0, M_avg=0.5)
    state = sample_initial_conditions(4, cluster, np.random.default_rng(7), cfg)
    state.lagrange[:] = 0.99
    state.lagrange_final[:] = 0.99
    state.a[:] = 5.0
    state.e[:] = 0.5
    evolve(
        state,
        cluster,
        time_total=5.0,
        rng=np.random.default_rng(8),
        config=cfg,
        hybrid_switch=False,
        n_jobs=1,
    )
    assert np.all(state.e < 0.01)
    assert np.all(state.a < 2.5)
