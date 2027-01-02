from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from hj import (
    EncounterConfig,
    EvolutionConfig,
    ExperimentConfig,
    King,
    PlanetConfig,
    StopCode,
    StoppingConfig,
    TidalConfig,
    engine,
    evolve,
    simulate,
)
from hj.sampling import sample_initial_conditions
from hj.types import DAYS_PER_YEAR, STOP_UNSET, G
from tests.conftest import make_test_cluster, make_test_model_config

_R_SUN_AU = 0.004650467260962157


def _reference_coupled_spin_rhs(
    _t: float,
    y: np.ndarray,
    m1: float,
    m2: float,
    pl: PlanetConfig,
    td: TidalConfig,
) -> list[float]:
    e, a, om, psi = float(y[0]), float(y[1]), float(y[2]), float(y[3])
    m12 = m1 + m2
    n_yr = math.sqrt(G * m12 / a**3)
    n_myr = 1.0e6 * n_yr
    e2 = e * e
    ome2 = 1.0 - e2
    r_star = _R_SUN_AU * (m1**td.stellar_radius_exp)
    q_prime = td.hot_star_q_prime if m1 >= td.kraft_mass_msun else td.stellar_q_prime

    da_p = 0.0
    de_p = 0.0
    if pl.k_p > 0.0 and pl.tau_p > 0.0 and e > 1e-12:
        e4, e6, e8, e10 = e2**2, e2**3, e2**4, e2**5
        f_e = (
            1.0
            + (45.0 / 14.0) * e2
            + 8.0 * e4
            + (685.0 / 224.0) * e6
            + (255.0 / 448.0) * e8
            + (25.0 / 1792.0) * e10
        ) / (1.0 + 3.0 * e2 + (3.0 / 8.0) * e4)
        common = (
            -21.0
            * pl.k_p
            * pl.tau_p
            * (n_myr**2)
            / (m2 / m1)
            * (pl.radius / a) ** 5
            * f_e
        )
        de_p = 0.5 * common * e / (ome2**6.5)
        da_p = common * a * e2 / (ome2**7.5)

    pref = -4.5 * (1.0 / q_prime) * (m2 / m1) * (r_star / a) ** 5 * n_myr
    e4, e6, e8 = e2**2, e2**3, e2**4
    f1 = 1.0 + 15.5 * e2 + 31.875 * e4 + 11.5625 * e6 + 0.390625 * e8
    f2 = 1.0 + 7.5 * e2 + 5.625 * e4 + 0.3125 * e6
    f3 = 1.0 + 3.75 * e2 + 1.875 * e4 + 0.078125 * e6
    f4 = 1.0 + 1.5 * e2 + 0.125 * e4
    f5 = 1.0 + 3.0 * e2 + 0.375 * e4
    om_r = om / n_yr
    c, s = math.cos(psi), math.sin(psi)

    da_star = pref * a * (f1 / (ome2**7.5) - (f2 / (ome2**6.0)) * om_r * c)
    de_star = (
        4.5
        * pref
        * e
        * (f3 / (ome2**6.5) - (11.0 / 18.0) * (f4 / (ome2**5.0)) * om_r * c)
    )

    I_star = td.stellar_gyration * m1 * r_star * r_star
    L_orb = (m1 * m2 / m12) * math.sqrt(G * m12 * a * ome2)
    K_tide = -0.5 * pref
    alpha_mb = 0.0 if m1 >= td.kraft_mass_msun else td.magnetic_braking_alpha
    dom = (
        K_tide
        * (L_orb / I_star)
        * ((f2 / (ome2**6.0)) * c - 0.5 * (f5 / (ome2**4.5)) * om_r * (1.0 + c * c))
        - alpha_mb * om**3
    )
    S_star = I_star * om
    dpsi = (
        -K_tide
        * (L_orb / S_star)
        * s
        * ((f2 / (ome2**6.0)) - 0.5 * (f5 / (ome2**4.5)) * om_r * (c - S_star / L_orb))
    )
    return [de_p + de_star, da_p + da_star, dom, dpsi]


def test_escape_and_spin_config_validation_and_toml_roundtrip(tmp_path):
    with pytest.raises(ValueError):
        EvolutionConfig(escape_lagrange=1.0)
    with pytest.raises(ValueError):
        EvolutionConfig(evaporation_time_myr=-10.0)
    with pytest.raises(ValueError):
        TidalConfig(initial_spin_period_days=0.0)
    with pytest.raises(ValueError):
        TidalConfig(magnetic_braking_alpha=-1.0)
    with pytest.raises(ValueError):
        TidalConfig(kraft_mass_msun=0.0)

    toml_path = tmp_path / "escape_spin.toml"
    toml_path.write_text(
        """
[experiment]
name = "escape_spin"
time_myr = 50.0
num_systems = 8
hybrid_switch = false
seed = 7
n_jobs = 1

[cluster]
type = "king"
W0 = 7.0
r_c = 0.6
M0 = 5.0e5
M_avg = 0.5

[imf]
m_min = 0.1
m_br = 0.5
m_max = 10.0
alpha1 = -1.3
alpha2 = -2.3

[tides]
stellar_tides = true
coupled_stellar_spin = true
initial_spin_period_days = 4.0
magnetic_braking_alpha = 1.36e-8
kraft_mass_msun = 1.3
hot_star_q_prime = 1.0e8
stellar_gyration = 0.07

[encounters]
track_obliquity = true

[evolution]
radial_diffusion = true
cluster_escape = true
evaporation_time_myr = 200.0
cluster_dissolution_myr = 500.0
escape_lagrange = 0.92
"""
    )
    cfg = ExperimentConfig.from_toml(toml_path)
    assert cfg.model.evolution.cluster_escape is True
    assert cfg.model.evolution.evaporation_time_myr == 200.0
    assert cfg.model.tides.coupled_stellar_spin is True
    assert cfg.model.tides.initial_spin_period_days == 4.0

    rt = tmp_path / "rt.toml"
    rt.write_text(cfg.to_toml())
    assert ExperimentConfig.from_toml(rt) == cfg


def test_cluster_dissolution_stops_flybys_and_continues_internal_tides_in_field():
    cluster = make_test_cluster(N0=1.0e6, R0=1.0, M_avg=0.5)
    cfg = replace(
        make_test_model_config(),
        evolution=EvolutionConfig(
            cluster_escape=True,
            cluster_dissolution_myr=10.0,
        ),
    )

    # Start a high-e proto-HJ in the outer halo that circularizes into a field HJ after dissolution
    state = sample_initial_conditions(8, cluster, np.random.default_rng(1), cfg)
    state.m1[:] = 1.0
    state.m1_final[:] = 1.0
    state.a[:] = 1.0
    state.e[:] = 0.975  # q = 0.025 au -> circularizes to ~0.05 au HJ in ~100 Myr
    state.lagrange[:] = 0.9
    state.lagrange_final[:] = 0.9

    evolve(
        state,
        cluster,
        time_total=3000.0,
        rng=np.random.default_rng(2),
        config=cfg,
        hybrid_switch=False,
        n_jobs=1,
    )

    assert np.all(state.escaped == 1)
    assert np.allclose(state.escape_time, 10.0, atol=1e-9)
    # Systems continued internal tidal circularization in the field after escape
    assert np.all(state.stop_code == StopCode.HJ)
    assert np.all(state.stop_time > 10.0)


def test_exponential_evaporation_and_diffusive_escape():
    cluster = make_test_cluster(N0=2.0e5, R0=3.0, M_avg=0.5)
    cfg_evap = replace(
        make_test_model_config(),
        evolution=EvolutionConfig(
            cluster_escape=True,
            evaporation_time_myr=100.0,
        ),
    )
    res = simulate(
        cluster,
        cfg_evap,
        num_systems=200,
        time_myr=100.0,
        hybrid_switch=False,
        seed=42,
        n_jobs=1,
    )
    frac_esc = float(res.df["escaped"].mean())
    # Expected 1 - exp(-1) ~ 0.632
    assert 0.52 < frac_esc < 0.74
    esc_rows = res.df[res.df["escaped"] == 1]
    ret_rows = res.df[res.df["escaped"] == 0]
    assert np.all(np.isfinite(esc_rows["escape_time"]))
    assert np.all((esc_rows["escape_time"] >= 0.0) & (esc_rows["escape_time"] <= 100.0))
    assert np.all(np.isnan(ret_rows["escape_time"]))

    # Diffusive escape past escape_lagrange
    cfg_diff = replace(
        make_test_model_config(),
        evolution=EvolutionConfig(
            radial_diffusion=True,
            relaxation_time_myr=200.0,
            mass_segregation_strength=1.0,
            cluster_escape=True,
            escape_lagrange=0.85,
        ),
    )
    state = sample_initial_conditions(64, cluster, np.random.default_rng(3), cfg_diff)
    state.m1[:] = 0.2  # light stars segregate outward and cross escape_lagrange
    state.m1_final[:] = 0.2
    state.lagrange[:] = 0.75
    state.lagrange_final[:] = 0.75
    evolve(
        state,
        cluster,
        time_total=400.0,
        rng=np.random.default_rng(4),
        config=cfg_diff,
        hybrid_switch=False,
        n_jobs=1,
    )
    assert int(np.count_nonzero(state.escaped == 1)) > 15


def test_skumanich_magnetic_braking_and_kraft_break():
    pl = PlanetConfig()
    st = StoppingConfig()
    td = TidalConfig(coupled_stellar_spin=True, stellar_tides=True)
    omega0 = 2.0 * math.pi * DAYS_PER_YEAR / 5.0  # 5-day initial period
    dt = 4500.0  # Myr

    # Cool 1.0 M_sun star with wide planet (negligible tides): exact Skumanich spin-down
    res_cool = engine.apply_tidal_extended(
        0.0,
        5.0,
        1.0,
        pl.mass,
        dt,
        omega_star=omega0,
        obliquity=0.0,
        planet=pl,
        stopping=st,
        tides=td,
    )
    omega_exact = 1.0 / math.sqrt(omega0**-2 + 2.0 * td.magnetic_braking_alpha * dt)
    assert res_cool["omega_star"] == pytest.approx(omega_exact, rel=1e-6)

    # Hot 1.5 M_sun star above Kraft break (1.3 M_sun): no magnetic braking
    res_hot = engine.apply_tidal_extended(
        0.0,
        5.0,
        1.5,
        pl.mass,
        dt,
        omega_star=omega0,
        obliquity=0.0,
        planet=pl,
        stopping=st,
        tides=td,
    )
    assert res_hot["omega_star"] == pytest.approx(omega0, rel=1e-6)


def test_coupled_spin_conserves_total_angular_momentum_and_drives_outward_vs_inward_migration():
    pl = PlanetConfig()
    st = StoppingConfig()
    td_no_mb = TidalConfig(
        coupled_stellar_spin=True,
        stellar_tides=True,
        magnetic_braking_alpha=0.0,
        stellar_q_prime=1.0e5,
    )
    m1, m2 = 1.0, pl.mass
    a0 = 0.03  # P_orb ~ 1.9 d
    psi0 = math.radians(60.0)
    om0 = 2.0 * math.pi * DAYS_PER_YEAR / 10.0  # slow rotator (10 d > 1.9 d)

    def total_L_sq(a: float, om: float, psi: float) -> float:
        r_star = _R_SUN_AU * (m1**td_no_mb.stellar_radius_exp)
        I_star = td_no_mb.stellar_gyration * m1 * r_star**2
        L_orb = (m1 * m2 / (m1 + m2)) * math.sqrt(G * (m1 + m2) * a)
        S_star = I_star * om
        return L_orb**2 + S_star**2 + 2.0 * L_orb * S_star * math.cos(psi)

    res = engine.apply_tidal_extended(
        0.0,
        a0,
        m1,
        m2,
        10.0,
        omega_star=om0,
        obliquity=psi0,
        planet=pl,
        stopping=st,
        tides=td_no_mb,
    )
    assert not res["hit_td"]
    assert res["a"] < a0  # inward inspiral for slow rotator
    assert res["obliquity"] < psi0  # tidal realignment toward 0
    assert total_L_sq(res["a"], res["omega_star"], res["obliquity"]) == pytest.approx(
        total_L_sq(a0, om0, psi0), rel=1e-7
    )

    # Young fast rotator (P_rot = 1.0 d < P_orb ~ 3.0 d at a = 0.041 au): outward migration!
    a_fast = 0.041
    om_fast = 2.0 * math.pi * DAYS_PER_YEAR / 1.0
    res_out = engine.apply_tidal_extended(
        0.0,
        a_fast,
        m1,
        m2,
        50.0,
        omega_star=om_fast,
        obliquity=0.0,
        planet=pl,
        stopping=st,
        tides=td_no_mb,
    )
    assert res_out["a"] > a_fast
    assert res_out["omega_star"] < om_fast  # star loses spin angular momentum to orbit


def test_kraft_break_obliquity_realignment_and_eccentric_dop853_match():
    pl = PlanetConfig()
    st = StoppingConfig()
    td = TidalConfig(
        coupled_stellar_spin=True,
        stellar_tides=True,
        stellar_q_prime=1.0e6,
        hot_star_q_prime=1.0e8,
    )
    psi0 = math.radians(80.0)
    om0 = 2.0 * math.pi * DAYS_PER_YEAR / 15.0
    a0 = 0.035

    res_cool = engine.apply_tidal_extended(
        0.0,
        a0,
        1.0,
        pl.mass,
        1000.0,
        omega_star=om0,
        obliquity=psi0,
        planet=pl,
        stopping=st,
        tides=td,
    )
    res_hot = engine.apply_tidal_extended(
        0.0,
        a0,
        1.5,
        pl.mass,
        1000.0,
        omega_star=om0,
        obliquity=psi0,
        planet=pl,
        stopping=st,
        tides=td,
    )
    # Cool convective star realigns strongly; hot radiative star preserves high obliquity
    assert res_cool["obliquity"] < 0.7 * psi0
    assert res_hot["obliquity"] > 0.95 * psi0

    # Eccentric + inclined DOP853 cross-check
    e0, a_ecc, dt = 0.35, 0.05, 50.0
    c_res = engine.apply_tidal_extended(
        e0,
        a_ecc,
        1.0,
        pl.mass,
        dt,
        omega_star=om0,
        obliquity=psi0,
        planet=pl,
        stopping=st,
        tides=td,
    )
    sol = solve_ivp(
        _reference_coupled_spin_rhs,
        (0.0, dt),
        [e0, a_ecc, om0, psi0],
        args=(1.0, pl.mass, pl, td),
        method="DOP853",
        rtol=1e-11,
        atol=1e-14,
    )
    assert sol.success
    assert c_res["e"] == pytest.approx(sol.y[0, -1], rel=1e-4)
    assert c_res["a"] == pytest.approx(sol.y[1, -1], rel=1e-4)
    assert c_res["omega_star"] == pytest.approx(sol.y[2, -1], rel=1e-4)
    assert c_res["obliquity"] == pytest.approx(sol.y[3, -1], rel=1e-4)


def test_full_king_escape_and_coupled_spin_simulation_thread_invariant():
    king = King(W0=8.0, r_c=0.5, M0=8.0e5, M_avg=0.5)
    cfg = replace(
        make_test_model_config(),
        tides=TidalConfig(stellar_tides=True, coupled_stellar_spin=True),
        encounters=EncounterConfig(track_obliquity=True),
        evolution=EvolutionConfig(
            radial_diffusion=True,
            relaxation_time_myr=500.0,
            cluster_escape=True,
            evaporation_time_myr=200.0,
        ),
    )

    r1 = simulate(
        king, cfg, num_systems=24, time_myr=100.0, hybrid_switch=True, seed=42, n_jobs=1
    )
    r4 = simulate(
        king, cfg, num_systems=24, time_myr=100.0, hybrid_switch=True, seed=42, n_jobs=4
    )
    assert (r1.df["stop_code"] != STOP_UNSET).all()
    assert (r1.df["omega_star"] > 0.0).all()
    for col in (
        "e",
        "a",
        "obliquity",
        "omega_star",
        "escaped",
        "stop_code",
        "stop_time",
    ):
        np.testing.assert_array_equal(r1.df[col].to_numpy(), r4.df[col].to_numpy())
