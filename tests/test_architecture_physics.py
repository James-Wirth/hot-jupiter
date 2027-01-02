from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hj import (
    ArchitectureConfig,
    ExperimentConfig,
    NumericalSettings,
    PlanetConfig,
    StopCode,
    engine,
    evolve,
    simulate_experiment,
)
from hj.sampling import sample_initial_conditions
from hj.types import STOP_UNSET
from tests.conftest import make_test_cluster, make_test_model_config


def test_47_tuc_toml_remains_runnable_with_default_architecture(tmp_path):
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "47_tuc.toml"
    cfg = ExperimentConfig.from_toml(cfg_path)
    assert cfg.model.architecture == ArchitectureConfig()
    assert not cfg.model.architecture.has_extended_architecture

    rt_path = tmp_path / "47_tuc_rt.toml"
    rt_path.write_text(cfg.to_toml())
    assert ExperimentConfig.from_toml(rt_path) == cfg

    small_cfg = replace(cfg, num_systems=8, time_myr=10.0, n_jobs=1)
    res = simulate_experiment(small_cfg)
    assert len(res.df) == 8
    np.testing.assert_array_equal(res.df["companion_survived"], 0)
    np.testing.assert_array_equal(res.df["n_scatterings"], 0)


def test_architecture_config_validation_and_toml_roundtrip(tmp_path):
    with pytest.raises(ValueError):
        ArchitectureConfig(mass_min_msun=1e-2, mass_max_msun=1e-3)
    with pytest.raises(ValueError):
        ArchitectureConfig(companion_fraction=1.5)
    with pytest.raises(ValueError):
        ArchitectureConfig(companion_a_ratio_min=0.9)
    with pytest.raises(ValueError):
        ArchitectureConfig(companion_a_ratio_min=5.0, companion_a_ratio_max=3.0)
    with pytest.raises(ValueError):
        ArchitectureConfig(scattering_orbits=0)
    with pytest.raises(ValueError, match="Unknown key"):
        ArchitectureConfig.from_dict({"unknown": 1})

    toml_path = tmp_path / "arch.toml"
    toml_path.write_text(
        """
[experiment]
name = "ext_arch"
time_myr = 30.0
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

[architecture]
sample_planet_mass = true
mass_radius_relation = true
photoevaporation = true
companion_fraction = 0.5
scattering_orbits = 150
enable_zlk = true
"""
    )
    cfg = ExperimentConfig.from_toml(toml_path)
    ar = cfg.model.architecture
    assert ar.sample_planet_mass is True
    assert ar.mass_radius_relation is True
    assert ar.photoevaporation is True
    assert ar.companion_fraction == 0.5
    assert ar.scattering_orbits == 150
    assert ar.has_extended_architecture

    rt = tmp_path / "rt.toml"
    rt.write_text(cfg.to_toml())
    assert ExperimentConfig.from_toml(rt) == cfg


def test_planet_mass_radius_distribution_and_photoevaporation_truncation():
    cluster = make_test_cluster(N0=5.0e5, R0=2.0)
    pl = PlanetConfig()
    arch = ArchitectureConfig(
        sample_planet_mass=True,
        mass_min_msun=3.0e-4,
        mass_max_msun=1.0e-2,
        mass_radius_relation=True,
        radius_mass_exp=-0.04,
        photoevaporation=True,
        evap_r_ref_pc=1.0,
        evap_a_trunc_ref_au=8.0,
        evap_trunc_power=0.5,
    )
    cfg = replace(make_test_model_config(), planet=pl, architecture=arch)
    state = sample_initial_conditions(512, cluster, np.random.default_rng(7), cfg)

    # Mass bounds & mass-radius scaling
    assert state.m2.min() >= arch.mass_min_msun
    assert state.m2.max() <= arch.mass_max_msun
    assert np.std(state.m2) > 0.0
    expected_rp = pl.radius * (state.m2 / pl.mass) ** arch.radius_mass_exp
    np.testing.assert_allclose(state.r_p, expected_rp, rtol=1e-12)

    # Photoevaporation: inner-core planets have smaller mean a_init than outer-halo planets
    r0 = np.asarray(cluster.radius(state.lagrange, 0.0), dtype=np.float64)
    inner = r0 < 1.0
    outer = r0 > 3.0
    assert np.any(inner) and np.any(outer)
    assert float(np.mean(state.a_init[inner])) < float(np.mean(state.a_init[outer]))


def test_zlk_secular_excitation_and_gr_quenching():
    # 1) Below critical Kozai angle (20 deg): no eccentricity growth
    e_low_i = engine.apply_zlk_secular(
        e=0.1,
        a=1.0,
        m1=1.0,
        a_c=10.0,
        e_c=0.1,
        m_c=1.0e-3,
        inc_mut=math.radians(20.0),
        dt_myr=10.0,
    )
    assert e_low_i == pytest.approx(0.1)

    # 2) Above critical angle (75 deg) with wide inner orbit: excites toward e_max
    inc_hi = math.radians(75.0)
    e_max = math.sqrt(1.0 - (5.0 / 3.0) * math.cos(inc_hi) ** 2)
    e_hi = engine.apply_zlk_secular(
        e=0.1,
        a=1.0,
        m1=1.0,
        a_c=5.0,
        e_c=0.1,
        m_c=5.0e-3,
        inc_mut=inc_hi,
        dt_myr=50.0,
    )
    assert e_hi > 0.85
    assert e_hi <= e_max + 1e-12

    # 3) Very tight inner orbit (a = 0.03 au) with distant companion: GR quenches ZLK
    e_gr_quenched = engine.apply_zlk_secular(
        e=0.1,
        a=0.03,
        m1=1.0,
        a_c=10.0,
        e_c=0.1,
        m_c=1.0e-3,
        inc_mut=inc_hi,
        dt_myr=50.0,
    )
    assert e_gr_quenched == pytest.approx(0.1)


def test_two_planet_flyby_and_scattering_thread_invariance():
    cluster = make_test_cluster(N0=8.0e5, R0=1.5)
    cfg = replace(
        make_test_model_config(),
        numerics=NumericalSettings(),
        architecture=ArchitectureConfig(
            sample_planet_mass=True,
            mass_radius_relation=True,
            photoevaporation=True,
            companion_fraction=1.0,
            companion_a_ratio_min=2.0,
            companion_a_ratio_max=4.0,
            scattering_orbits=80,
            enable_zlk=True,
        ),
    )

    s1 = sample_initial_conditions(24, cluster, np.random.default_rng(11), cfg)
    s1.lagrange[:] = np.linspace(0.02, 0.35, 24)
    s1.lagrange_final[:] = s1.lagrange
    evolve(
        s1,
        cluster,
        time_total=40.0,
        rng=np.random.default_rng(22),
        config=cfg,
        hybrid_switch=True,
        n_jobs=1,
        phase_rng=np.random.default_rng(33),
    )

    s2 = sample_initial_conditions(24, cluster, np.random.default_rng(11), cfg)
    s2.lagrange[:] = np.linspace(0.02, 0.35, 24)
    s2.lagrange_final[:] = s2.lagrange
    evolve(
        s2,
        cluster,
        time_total=40.0,
        rng=np.random.default_rng(22),
        config=cfg,
        hybrid_switch=True,
        n_jobs=4,
        phase_rng=np.random.default_rng(33),
    )

    assert (s1.stop_code != STOP_UNSET).all()
    assert set(s1.stop_code.tolist()).issubset({sc.value for sc in StopCode})
    assert np.all(s1.n_scatterings >= 0)
    # Bit-for-bit thread invariance across all fields including companion state
    for col in (
        "e",
        "a",
        "r_p",
        "comp_a",
        "comp_e",
        "comp_inc",
        "comp_active",
        "n_scatterings",
        "stop_code",
        "stop_time",
        "t",
    ):
        np.testing.assert_array_equal(getattr(s1, col), getattr(s2, col))
