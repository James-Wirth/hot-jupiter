from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from hj import (
    EvolutionConfig,
    ExperimentConfig,
    IMFConfig,
    King,
    engine,
    evolve,
    simulate,
)
from hj.sampling import sample_initial_conditions
from hj.types import STOP_UNSET
from tests.conftest import make_test_cluster, make_test_model_config


def test_segregated_and_cluster_tide_config_validation_and_toml_roundtrip(tmp_path):
    with pytest.raises(ValueError):
        EvolutionConfig(cluster_tide_gamma=0.0)
    with pytest.raises(ValueError):
        EvolutionConfig(cluster_tide_gamma=1.5)

    toml_path = tmp_path / "seg_tide.toml"
    toml_path.write_text(
        """
[experiment]
name = "seg_tide"
time_myr = 50.0
num_systems = 8
hybrid_switch = false
seed = 11
n_jobs = 1

[cluster]
type = "king"
W0 = 9.0
r_c = 0.4
M0 = 1.0e6
M_avg = 0.5

[imf]
m_min = 0.08
m_br = 0.8
m_max = 50.0
alpha1 = -0.4
alpha2 = -2.8

[evolution]
segregated_perturber_imf = true
mass_segregation_strength = 1.0
ns_retention_fraction = 0.1
bh_retention_fraction = 0.25
cluster_tide_secular = true
cluster_tide_gamma = 0.4
"""
    )
    cfg = ExperimentConfig.from_toml(toml_path)
    ev = cfg.model.evolution
    assert ev.segregated_perturber_imf is True
    assert ev.cluster_tide_secular is True
    assert ev.cluster_tide_gamma == 0.4
    assert ev.has_extended_evolution

    rt = tmp_path / "rt.toml"
    rt.write_text(cfg.to_toml())
    assert ExperimentConfig.from_toml(rt) == cfg


def test_segregated_perturber_imf_concentrates_remnants_in_core_and_low_mass_in_halo():
    imf = IMFConfig(m_min=0.08, m_br=0.8, m_max=50.0, alpha1=-0.4, alpha2=-2.8)
    params = engine.imf_kernel_params(imf)
    rng = np.random.default_rng(42)
    n = 4000
    u_comp = rng.random(n)
    u_mass = rng.random(n)

    core_draws = [
        engine.sample_segregated_m3(
            float(uc),
            float(um),
            0.005,
            12000.0,
            params,
            m_avg=0.5,
            beta_seg=1.0,
            ns_ret=0.1,
            bh_ret=0.25,
        )
        for uc, um in zip(u_comp, u_mass, strict=True)
    ]
    halo_draws = [
        engine.sample_segregated_m3(
            float(uc),
            float(um),
            0.95,
            12000.0,
            params,
            m_avg=0.5,
            beta_seg=1.0,
            ns_ret=0.1,
            bh_ret=0.25,
        )
        for uc, um in zip(u_comp, u_mass, strict=True)
    ]

    core_m = np.array([m for m, _ in core_draws])
    core_k = np.array([k for _, k in core_draws])
    halo_m = np.array([m for m, _ in halo_draws])
    halo_k = np.array([k for _, k in halo_draws])

    # Core is enriched in heavy remnants (WDs, NSs, BHs); halo is dominated by low-mass MS
    assert float(core_m.mean()) > float(halo_m.mean()) * 1.4
    assert float(np.mean(core_k >= 1)) > float(np.mean(halo_k >= 1)) * 1.5
    assert float(np.mean(core_k >= 2)) > float(np.mean(halo_k >= 2))
    assert float(np.mean(halo_k == 0)) > 0.75


def test_segregated_perturber_imf_is_radially_uniform_at_beta_zero():
    imf = IMFConfig(m_min=0.1, m_br=0.5, m_max=30.0, alpha1=-1.3, alpha2=-2.3)
    params = engine.imf_kernel_params(imf)
    for uc in (0.05, 0.35, 0.75, 0.99):
        m_core, k_core = engine.sample_segregated_m3(
            uc, 0.5, 0.01, 5000.0, params, m_avg=0.5, beta_seg=0.0
        )
        m_halo, k_halo = engine.sample_segregated_m3(
            uc, 0.5, 0.99, 5000.0, params, m_avg=0.5, beta_seg=0.0
        )
        assert k_core == k_halo
        assert m_core == pytest.approx(m_halo, rel=1e-12)


def test_cluster_tide_secular_matches_hamilton_rafikov_emax_and_gr_quenching():
    e0 = 0.1
    a_wide = 30.0
    m1 = 1.0
    n_tot = 0.1  # 1e5 stars / pc^3
    m_avg = 0.5

    # Below HR19 bifurcation threshold (gamma <= 0.2): no excitation
    e_sub = engine.apply_cluster_tide_secular(
        e0, a_wide, m1, n_tot, m_avg, 0.1, 0.2, 500.0
    )
    assert e_sub == pytest.approx(e0)

    # Above threshold (gamma = 0.5 and Keplerian limit gamma = 1.0): matches exact e_max
    for gamma_t, cos_i in ((0.5, 0.2), (1.0, 0.3)):
        e_max_exact = math.sqrt(
            1.0 - (10.0 * gamma_t / (1.0 + 5.0 * gamma_t)) * (1.0 - e0 * e0) * cos_i**2
        )
        e_long = engine.apply_cluster_tide_secular(
            e0, a_wide, m1, n_tot, m_avg, cos_i, gamma_t, 5000.0
        )
        assert e_long == pytest.approx(e_max_exact, rel=1e-4)

    # Low inclination (cos^2 i > (1 + 5*gamma) / (10*gamma)): no excitation
    e_low_inc = engine.apply_cluster_tide_secular(
        e0, a_wide, m1, n_tot, m_avg, 0.95, 0.5, 5000.0
    )
    assert e_low_inc == pytest.approx(e0)

    # 1PN GR quenches close orbits (a = 0.1 au) while wide orbits (30 au) are excited
    e_close = engine.apply_cluster_tide_secular(
        e0, 0.1, m1, n_tot, m_avg, 0.1, 0.5, 5000.0
    )
    assert e_close == pytest.approx(e0)


def test_cluster_tide_secular_ceases_after_cluster_escape():
    cluster = make_test_cluster(N0=1.0e6, R0=1.0, M_avg=0.5)
    cfg_escaped = replace(
        make_test_model_config(),
        evolution=EvolutionConfig(
            cluster_tide_secular=True,
            cluster_tide_gamma=0.6,
            cluster_escape=True,
            cluster_dissolution_myr=0.001,
        ),
    )
    state = sample_initial_conditions(
        16, cluster, np.random.default_rng(1), cfg_escaped
    )
    state.a[:] = 25.0
    state.e[:] = 0.1
    state.lagrange[:] = 0.05
    state.lagrange_final[:] = 0.05
    evolve(
        state,
        cluster,
        time_total=500.0,
        rng=np.random.default_rng(2),
        config=cfg_escaped,
        hybrid_switch=False,
        n_jobs=1,
    )
    assert np.all(state.escaped == 1)
    # After escaping at 0.001 Myr, neither flybys nor cluster tides excite e in the field
    assert np.allclose(state.e, 0.1, atol=1e-2)


def test_full_king_segregated_and_cluster_tide_simulation_thread_invariant():
    king = King(W0=9.0, r_c=0.4, M0=1.0e6, M_avg=0.5)
    cfg = replace(
        make_test_model_config(),
        evolution=EvolutionConfig(
            segregated_perturber_imf=True,
            radial_diffusion=True,
            relaxation_time_myr=1000.0,
            mass_segregation_strength=0.8,
            cluster_tide_secular=True,
            cluster_tide_gamma=0.4,
        ),
    )
    r1 = simulate(
        king, cfg, num_systems=24, time_myr=50.0, hybrid_switch=True, seed=42, n_jobs=1
    )
    r4 = simulate(
        king, cfg, num_systems=24, time_myr=50.0, hybrid_switch=True, seed=42, n_jobs=4
    )
    assert (r1.df["stop_code"] != STOP_UNSET).all()
    for col in ("e", "a", "lagrange_final", "stop_code", "stop_time"):
        np.testing.assert_array_equal(r1.df[col].to_numpy(), r4.df[col].to_numpy())
